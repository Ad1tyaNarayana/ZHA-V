"""Hierarchical key-value summary tree construction and O(1)-amortized incremental updates.

Implements ZHA-V tree summaries: each node stores a reference-query-weighted key
centroid ``k_mean``, an optional value centroid ``v_mean`` pooled with the exact same
weights, and an entropy/log-mass correction ``bias`` that preserves approximate
log-partition mass across tree depths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass
class TreeLevel:
    """One level of the hierarchical ZHA / ZHA-V summary tree."""

    k_mean: Tensor
    v_mean: Optional[Tensor]
    bias: Tensor


def rotate(refs: Tensor, positions: Tensor, rotary_dim: int = 64, theta: float = 1e7) -> Tensor:
    """Apply partial RoPE rotation to reference queries at target chunk end positions.

    Args:
        refs: Reference queries of shape ``[KV, R, D]``.
        positions: 1-D integer tensor of positions of shape ``[N]``.
        rotary_dim: Number of leading dimensions rotated by RoPE.
        theta: RoPE base frequency.

    Returns:
        Rotated reference queries of shape ``[KV, N, R, D]`` in ``float32``.
    """
    refs_f = refs.float()
    if rotary_dim <= 0:
        return refs_f[:, None, :, :].expand(-1, positions.shape[0], -1, -1)

    inv_freq = theta ** (
        -torch.arange(0, rotary_dim, 2, device=refs.device, dtype=torch.float32) / rotary_dim
    )
    freqs = positions.float()[:, None] * inv_freq[None, :]
    cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1)[None, :, None, :]
    sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1)[None, :, None, :]

    x = refs_f[:, None, :, :rotary_dim]
    x1, x2 = x.chunk(2, dim=-1)
    rotated = x * cos + torch.cat((-x2, x1), dim=-1) * sin
    if rotary_dim == refs_f.shape[-1]:
        return rotated
    tail = refs_f[:, None, :, rotary_dim:].expand(-1, positions.shape[0], -1, -1)
    return torch.cat((rotated, tail), dim=-1)


def _aggregate_level0(
    keys: Tensor,
    values: Optional[Tensor],
    refs: Tensor,
    start_block: int,
    end_block: int,
    chunk: int,
    scale: float,
    rotary_dim: int,
    theta: float,
) -> TreeLevel:
    """Build leaf-level summaries for blocks in ``[start_block, end_block)``."""
    kv, _, d = keys.shape
    count = end_block - start_block
    positions = torch.arange(start_block, end_block, device=keys.device) * chunk + chunk
    ref = rotate(refs, positions, rotary_dim=rotary_dim, theta=theta)

    k_slice = keys[:, 1 + start_block * chunk : 1 + end_block * chunk].float()
    k_blocks = k_slice.reshape(kv, count, chunk, d)
    logits = torch.einsum("knrd,kncd->knrc", ref, k_blocks) * scale
    p = logits.softmax(dim=-1)
    k_mean = torch.einsum("knrc,kncd->knrd", p, k_blocks)
    bias = -(p * p.clamp_min(1e-30).log()).sum(dim=-1)

    v_mean: Optional[Tensor] = None
    if values is not None:
        v_slice = values[:, 1 + start_block * chunk : 1 + end_block * chunk].float()
        v_blocks = v_slice.reshape(kv, count, chunk, d)
        v_mean = torch.einsum("knrc,kncd->knrd", p, v_blocks)

    return TreeLevel(k_mean=k_mean, v_mean=v_mean, bias=bias)


def _aggregate_parent_level(
    child: TreeLevel,
    refs: Tensor,
    start_parent: int,
    end_parent: int,
    width: int,
    chunk: int,
    scale: float,
    rotary_dim: int,
    theta: float,
) -> TreeLevel:
    """Build internal-level summaries for parent nodes in ``[start_parent, end_parent)``."""
    kv, _, r, d = child.k_mean.shape
    count = end_parent - start_parent
    c_start = start_parent * chunk
    c_end = end_parent * chunk

    child_k = (
        child.k_mean[:, c_start:c_end]
        .reshape(kv, count, chunk, r, d)
        .permute(0, 1, 3, 2, 4)
    )
    child_b = (
        child.bias[:, c_start:c_end]
        .reshape(kv, count, chunk, r)
        .permute(0, 1, 3, 2)
    )
    positions = torch.arange(start_parent, end_parent, device=child.k_mean.device) * width + width
    ref = rotate(refs, positions, rotary_dim=rotary_dim, theta=theta)
    logits = (child_k * ref[:, :, :, None, :]).sum(dim=-1) * scale + child_b
    p = logits.softmax(dim=-1)
    k_mean = (p[..., None] * child_k).sum(dim=-2)
    bias = -(p * p.clamp_min(1e-30).log()).sum(dim=-1) + (p * child_b).sum(dim=-1)

    v_mean: Optional[Tensor] = None
    if child.v_mean is not None:
        rv = child.v_mean.shape[2]  # R (per-reference summaries) or 1 (reference-averaged)
        child_v = (
            child.v_mean[:, c_start:c_end]
            .reshape(kv, count, chunk, rv, d)
            .permute(0, 1, 3, 2, 4)
        )
        v_mean = (p[..., None] * child_v).sum(dim=-2)

    return TreeLevel(k_mean=k_mean, v_mean=v_mean, bias=bias)


def build_tree(
    keys: Tensor,
    values: Optional[Tensor],
    refs: Tensor,
    chunk: int = 4,
    scale: float = 1.0,
    rotary_dim: int = 64,
    theta: float = 1e7,
    max_levels: int = 6,
) -> list[TreeLevel]:
    """Build a full bottom-up ZHA / ZHA-V tree from cached keys (and optional values).

    Token ``0`` is excluded as the attention sink. Completed chunks cover tokens
    ``1 : 1 + N * chunk``. Values are pooled with the exact same reference-query
    softmax weights as keys, and are never RoPE-rotated.
    """
    _, t_len, _ = keys.shape
    n = (t_len - 1) // chunk
    if n <= 0 or max_levels <= 0:
        return []

    levels = [_aggregate_level0(keys, values, refs, 0, n, chunk, scale, rotary_dim, theta)]
    width = chunk
    while n >= chunk and len(levels) < max_levels:
        parents = n // chunk
        width *= chunk
        levels.append(
            _aggregate_parent_level(
                levels[-1], refs, 0, parents, width, chunk, scale, rotary_dim, theta
            )
        )
        n = parents
    return levels


def update_tree(
    levels: list[TreeLevel],
    keys: Tensor,
    values: Optional[Tensor],
    refs: Tensor,
    chunk: int = 4,
    scale: float = 1.0,
    rotary_dim: int = 64,
    theta: float = 1e7,
    max_levels: int = 6,
) -> list[TreeLevel]:
    """Incrementally append newly completed nodes without recomputing old nodes.

    Args:
        levels: Previously built ``list[TreeLevel]`` for prefix keys.
        keys: Full key tensor ``[KV, T, D]`` including newly appended tokens.
        values: Full value tensor ``[KV, T, D]`` or ``None``.
        refs: Reference queries ``[KV, R, D]``.
    """
    _, t_len, _ = keys.shape
    target = (t_len - 1) // chunk
    if target <= 0 or max_levels <= 0:
        return []

    old_n = levels[0].k_mean.shape[1] if levels else 0
    if target < old_n:
        raise ValueError(f"Tree cannot shrink: target={target} < old={old_n}")
    if target == old_n:
        return levels

    result = list(levels)
    delta0 = _aggregate_level0(keys, values, refs, old_n, target, chunk, scale, rotary_dim, theta)
    if result:
        prev0 = result[0]
        v_cat = (
            torch.cat((prev0.v_mean, delta0.v_mean), dim=1)
            if (prev0.v_mean is not None and delta0.v_mean is not None)
            else None
        )
        result[0] = TreeLevel(
            k_mean=torch.cat((prev0.k_mean, delta0.k_mean), dim=1),
            v_mean=v_cat,
            bias=torch.cat((prev0.bias, delta0.bias), dim=1),
        )
    else:
        result.append(delta0)

    level_idx = 1
    width = chunk
    while level_idx < max_levels and result[level_idx - 1].k_mean.shape[1] >= chunk:
        width *= chunk
        child = result[level_idx - 1]
        count = child.k_mean.shape[1] // chunk
        prev_count = result[level_idx].k_mean.shape[1] if level_idx < len(result) else 0
        if count > prev_count:
            delta = _aggregate_parent_level(
                child, refs, prev_count, count, width, chunk, scale, rotary_dim, theta
            )
            if level_idx < len(result):
                prev_lvl = result[level_idx]
                v_cat = (
                    torch.cat((prev_lvl.v_mean, delta.v_mean), dim=1)
                    if (prev_lvl.v_mean is not None and delta.v_mean is not None)
                    else None
                )
                result[level_idx] = TreeLevel(
                    k_mean=torch.cat((prev_lvl.k_mean, delta.k_mean), dim=1),
                    v_mean=v_cat,
                    bias=torch.cat((prev_lvl.bias, delta.bias), dim=1),
                )
            else:
                result.append(delta)
        level_idx += 1

    return result
