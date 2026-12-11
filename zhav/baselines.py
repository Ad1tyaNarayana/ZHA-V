"""Same-backbone, training-free sparse attention baselines (exact masked execution).

* :class:`SinkLocalHook` - StreamingLLM-style sinks + recent window.
* :class:`FlatBlockIndexerHook` - Quest/QSA-style flat top-K over mean-pooled key blocks
  (one level, O(T/B) scoring per query). With ``block_size=4, top_blocks=512`` it attends
  2,048 selected tokens, the same budget as MSA top-16 x 128 in Zyphra's comparison.

Both share the audit/counter interface of :class:`zhav.model_hook.ZhaVModelHook`.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor

from zhav.masked_engine import masked_flat_attention, masked_sink_local_attention
from zhav.model_hook import AuditHookBase, _simple_causal_ends


class SinkLocalHook(AuditHookBase):
    def __init__(self, sink_tokens: int = 4, window: int = 2048, tile: int = 64, model_type: Optional[str] = None):
        if sink_tokens < 1 or window < 1:
            raise ValueError("sink_tokens and window must be >= 1")
        self.sink_tokens = sink_tokens
        self.window = window
        super().__init__(model_type=model_type, tile=tile, max_levels=0)

    def forward(self, module, query, key, value, mask, scaling, dropout=0.0, **kwargs):
        if module.training or dropout:
            raise ValueError("SinkLocalHook supports inference only")
        bsz, h, q_len, _ = query.shape
        k_len = key.shape[-2]
        ends = _simple_causal_ends(mask, bsz, q_len, k_len, query.device)
        if ends is None:
            return self._fallback(module, query, key, value, mask, scaling, dropout, kwargs, "non-causal mask or batch>1")
        k_f, v_f = key[0].float(), value[0].float()
        phase = "decode" if q_len == 1 else "prefill"
        parts = []
        for begin in range(0, q_len, self.tile):
            stop = min(q_len, begin + self.tile)
            o, st = masked_sink_local_attention(
                query[0, :, begin:stop], k_f, v_f, ends[begin:stop], self.sink_tokens, self.window, scaling
            )
            self._record(phase, st, k_len, stop - begin, h)
            parts.append(o)
        self.routed_calls += 1
        return torch.cat(parts, dim=1).to(query.dtype).unsqueeze(0).transpose(1, 2).contiguous(), None


class FlatBlockIndexerHook(AuditHookBase):
    def __init__(
        self,
        block_size: int = 4,
        top_blocks: int = 512,
        window: int = 0,
        tile: int = 64,
        model_type: Optional[str] = None,
    ):
        self.block_size = block_size
        self.top_blocks = top_blocks
        self.window = window
        self._blocks: dict[int, dict[str, Any]] = {}
        super().__init__(model_type=model_type, tile=tile, max_levels=0)

    def reset(self) -> None:
        self._blocks = {}

    def _block_means(self, lid: int, keys: Tensor, q_len: int) -> Tensor:
        """Mean-pooled complete blocks over tokens ``1..``; incremental by length tracking."""
        kv, k_len, d = keys.shape
        target = max(0, (k_len - 1) // self.block_size)
        st = self._blocks.get(lid)
        if st is None or st["length"] != k_len - q_len:
            st = {"means": torch.empty((kv, max(64, target), d), device=keys.device, dtype=torch.float32), "n": 0, "length": 0}
            self._blocks[lid] = st
        n = st["n"]
        if target > n:
            if target > st["means"].shape[1]:
                grown = torch.empty((kv, max(target, 2 * st["means"].shape[1]), d), device=keys.device, dtype=torch.float32)
                grown[:, :n] = st["means"][:, :n]
                st["means"] = grown
            blk = keys[:, 1 + n * self.block_size : 1 + target * self.block_size].float()
            st["means"][:, n:target] = blk.reshape(kv, target - n, self.block_size, d).mean(dim=2)
            st["n"] = target
        st["length"] = k_len
        return st["means"][:, : st["n"]]

    def forward(self, module, query, key, value, mask, scaling, dropout=0.0, **kwargs):
        if module.training or dropout:
            raise ValueError("FlatBlockIndexerHook supports inference only")
        bsz, h, q_len, _ = query.shape
        k_len = key.shape[-2]
        lid = int(module.layer_idx)
        ends = _simple_causal_ends(mask, bsz, q_len, k_len, query.device)
        if ends is None:
            return self._fallback(module, query, key, value, mask, scaling, dropout, kwargs, "non-causal mask or batch>1")
        means = self._block_means(lid, key[0], q_len)
        k_f, v_f = key[0].float(), value[0].float()
        phase = "decode" if q_len == 1 else "prefill"
        parts = []
        for begin in range(0, q_len, self.tile):
            stop = min(q_len, begin + self.tile)
            o, st = masked_flat_attention(
                query[0, :, begin:stop],
                k_f,
                v_f,
                means,
                ends[begin:stop],
                block_size=self.block_size,
                top_blocks=self.top_blocks,
                scale=scaling,
                window=self.window,
            )
            self._record(phase, st, k_len, stop - begin, h)
            parts.append(o)
        self.routed_calls += 1
        return torch.cat(parts, dim=1).to(query.dtype).unsqueeze(0).transpose(1, 2).contiguous(), None
