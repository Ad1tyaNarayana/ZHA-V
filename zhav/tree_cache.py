"""Growable, low-precision tree cache for inference (prefill build + incremental decode).

Stores each level's ``k_mean`` / ``v_mean`` in ``tree_dtype`` (bf16 by default, matching
Zyphra's BF16 compressed-key storage) inside capacity-doubling buffers, so decode appends are
amortized O(1) instead of re-concatenating every level at every chunk boundary.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from zhav.tree import TreeLevel, _aggregate_level0, _aggregate_parent_level


class _LevelBuffer:
    def __init__(self, kv: int, r: int, d: int, rv: int, dtype: torch.dtype, device, capacity: int):
        capacity = max(1, capacity)
        self.k = torch.empty((kv, capacity, r, d), dtype=dtype, device=device)
        self.v = torch.empty((kv, capacity, rv, d), dtype=dtype, device=device) if rv > 0 else None
        self.b = torch.empty((kv, capacity, r), dtype=torch.float32, device=device)
        self.n = 0

    @property
    def capacity(self) -> int:
        return self.k.shape[1]

    def _grow(self, need: int) -> None:
        new_cap = max(need, 2 * self.capacity)
        k = torch.empty((self.k.shape[0], new_cap) + tuple(self.k.shape[2:]), dtype=self.k.dtype, device=self.k.device)
        k[:, : self.n] = self.k[:, : self.n]
        self.k = k
        if self.v is not None:
            v = torch.empty((self.v.shape[0], new_cap) + tuple(self.v.shape[2:]), dtype=self.v.dtype, device=self.v.device)
            v[:, : self.n] = self.v[:, : self.n]
            self.v = v
        b = torch.empty((self.b.shape[0], new_cap, self.b.shape[2]), dtype=self.b.dtype, device=self.b.device)
        b[:, : self.n] = self.b[:, : self.n]
        self.b = b

    def append(self, lvl: TreeLevel) -> None:
        m = lvl.k_mean.shape[1]
        if m == 0:
            return
        if self.n + m > self.capacity:
            self._grow(self.n + m)
        self.k[:, self.n : self.n + m] = lvl.k_mean.to(self.k.dtype)
        if self.v is not None and lvl.v_mean is not None:
            v_new = lvl.v_mean
            if self.v.shape[2] == 1 and v_new.shape[2] > 1:
                v_new = v_new.mean(dim=2, keepdim=True)
            self.v[:, self.n : self.n + m] = v_new.to(self.v.dtype)
        self.b[:, self.n : self.n + m] = lvl.bias.float()
        self.n += m

    def view(self) -> TreeLevel:
        return TreeLevel(
            k_mean=self.k[:, : self.n],
            v_mean=None if self.v is None else self.v[:, : self.n],
            bias=self.b[:, : self.n],
        )


class TreeCache:
    """Per-layer inference tree with bf16 storage and amortized O(1) appends.

    ``v_summary``: ``"per_ref"`` stores one value summary per reference query (exact ZHA-V,
    memory R/C x the V cache at the leaf level); ``"mean_ref"`` stores a single
    reference-averaged value summary per node (R x smaller; for 256K on one GPU).
    """

    def __init__(
        self,
        refs: Tensor,
        chunk: int = 4,
        scale: float = 1.0,
        rotary_dim: int = 64,
        theta: float = 1e7,
        max_levels: int = 6,
        with_values: bool = True,
        tree_dtype: torch.dtype = torch.bfloat16,
        build_chunk_nodes: int = 8192,
        expected_tokens: Optional[int] = None,
        v_summary: str = "per_ref",
    ):
        if v_summary not in ("per_ref", "mean_ref"):
            raise ValueError(f"unknown v_summary {v_summary}")
        self.refs = refs.float()
        self.chunk = chunk
        self.scale = scale
        self.rotary_dim = rotary_dim
        self.theta = theta
        self.max_levels = max_levels
        self.with_values = with_values
        self.tree_dtype = tree_dtype
        self.build_chunk_nodes = build_chunk_nodes
        self.expected_tokens = expected_tokens
        self.v_summary = v_summary
        self.buffers: list[_LevelBuffer] = []
        self.length = 0  # number of tokens covered by `extend`

    def _ensure_level(self, idx: int, kv: int, d: int, device) -> _LevelBuffer:
        while len(self.buffers) <= idx:
            lvl_i = len(self.buffers)
            cap = 64
            if self.expected_tokens:
                cap = max(64, self.expected_tokens // (self.chunk ** (lvl_i + 1)) + 1)
            r = self.refs.shape[1]
            rv = 0 if not self.with_values else (r if self.v_summary == "per_ref" else 1)
            self.buffers.append(_LevelBuffer(kv, r, d, rv, self.tree_dtype, device, cap))
        return self.buffers[idx]

    def levels(self) -> list[TreeLevel]:
        return [b.view() for b in self.buffers if b.n > 0]

    def reset(self) -> None:
        self.buffers = []
        self.length = 0

    def extend(self, keys: Tensor, values: Optional[Tensor]) -> list[TreeLevel]:
        """Add all newly completed nodes for the key prefix ``keys[:, :T]``.

        Args:
            keys: ``[KV, T, D]`` full cache (only new tokens are read).
            values: ``[KV, T, D]`` or ``None``.
        """
        kv, t_len, d = keys.shape
        if t_len < self.length:
            raise ValueError("TreeCache cannot shrink; call reset() for a new sequence")
        vals = values if self.with_values else None
        target0 = (t_len - 1) // self.chunk
        buf0 = self._ensure_level(0, kv, d, keys.device)
        start = buf0.n
        while start < target0:
            stop = min(target0, start + self.build_chunk_nodes)
            buf0.append(
                _aggregate_level0(keys, vals, self.refs, start, stop, self.chunk, self.scale, self.rotary_dim, self.theta)
            )
            start = stop

        width = self.chunk
        lvl_idx = 1
        while lvl_idx < self.max_levels:
            child = self.buffers[lvl_idx - 1]
            target = child.n // self.chunk
            if target == 0:
                break
            width *= self.chunk
            buf = self._ensure_level(lvl_idx, kv, d, keys.device)
            start = buf.n
            child_view = child.view()
            while start < target:
                stop = min(target, start + self.build_chunk_nodes)
                buf.append(
                    _aggregate_parent_level(
                        child_view, self.refs, start, stop, width, self.chunk, self.scale, self.rotary_dim, self.theta
                    )
                )
                start = stop
            lvl_idx += 1

        self.length = t_len
        return self.levels()

    def nbytes(self) -> int:
        total = 0
        for b in self.buffers:
            total += b.k.numel() * b.k.element_size() + b.b.numel() * b.b.element_size()
            if b.v is not None:
                total += b.v.numel() * b.v.element_size()
        return total
