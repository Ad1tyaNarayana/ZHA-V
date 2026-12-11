"""HuggingFace attention hooks for ZHA / ZHA-V with phase-split, sync-light audit counters.

The hook replaces the ``sdpa`` entry of the HF attention registry. For every full-attention
layer call it:

1. checks the mask is plain causal (else records a dense fallback),
2. extends a per-layer :class:`~zhav.tree_cache.TreeCache` (bf16, amortized O(1) appends;
   sequence continuation is detected by length, never by comparing key tensors),
3. runs the exact masked engine (default, used for all accuracy numbers) or, for decode
   speed experiments, the gather/Triton sparse path,
4. accumulates counters on the GPU (prefill vs decode, per tree level); call
   :meth:`summary` once per prompt to read them.
"""

from __future__ import annotations

import contextlib
from typing import Any, Optional

import torch
from torch import Tensor

from zhav.masked_engine import MaskedStats, masked_zha_attention
from zhav.tree_cache import TreeCache


def detect_full_attention_layers(model: Any) -> list[int]:
    """Zero-based indices of full-attention layers in Qwen3.5/3.6/4 hybrid models."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None)
    layer_types = getattr(cfg, "layer_types", None) or getattr(text_cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)):
        full = [i for i, t in enumerate(layer_types) if "full" in str(t).lower() or "sparse" in str(t).lower()]
        if full:
            return full

    layers = None
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        layers = model.model.language_model.layers
    elif hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        layers = model.language_model.layers
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "layers"):
        layers = model.layers
    if layers is not None:
        detected = [i for i, layer in enumerate(layers) if hasattr(layer, "self_attn")]
        if detected:
            return detected

    num_layers = int(getattr(cfg, "num_hidden_layers", 0) or getattr(text_cfg, "num_hidden_layers", 0))
    return list(range(num_layers))


def text_config(model: Any) -> Any:
    cfg = model.config
    return getattr(cfg, "text_config", None) or cfg


def rope_params(model: Any) -> tuple[int, float]:
    """Resolve ``(rotary_dim, rope_theta)`` across flat, multimodal, and transformers>=5 configs."""
    tcfg = text_config(model)
    cfg = getattr(model, "config", None)
    head_dim = int(getattr(tcfg, "head_dim", 0) or getattr(cfg, "head_dim", 0) or 128)
    rope = getattr(tcfg, "rope_parameters", None) or getattr(cfg, "rope_parameters", None) or {}
    rope_sc = getattr(tcfg, "rope_scaling", None) or getattr(cfg, "rope_scaling", None) or {}

    theta_val = (
        rope.get("rope_theta")
        or rope_sc.get("rope_theta")
        or getattr(tcfg, "rope_theta", None)
        or getattr(cfg, "rope_theta", None)
        or 1e7
    )
    theta = float(theta_val)

    prf = (
        rope.get("partial_rotary_factor")
        or rope_sc.get("partial_rotary_factor")
        or getattr(tcfg, "partial_rotary_factor", None)
        or getattr(cfg, "partial_rotary_factor", None)
    )
    if prf is not None:
        return int(round(head_dim * float(prf))), theta

    # Fallback: inspect rotary_emb.inv_freq on the language model module if available.
    candidates = [
        getattr(getattr(getattr(model, "model", None), "language_model", None), "rotary_emb", None),
        getattr(getattr(model, "language_model", None), "rotary_emb", None),
        getattr(getattr(model, "model", None), "rotary_emb", None),
        getattr(model, "rotary_emb", None),
    ]
    for emb in candidates:
        inv_freq = getattr(emb, "inv_freq", None)
        if isinstance(inv_freq, Tensor) and inv_freq.numel() > 0:
            return int(inv_freq.shape[-1] * 2), theta
    return head_dim, theta


def _simple_causal_ends(mask: Optional[Tensor], bsz: int, q_len: int, k_len: int, device: torch.device) -> Optional[Tensor]:
    """Exclusive causal ends ``[Q]`` if ``mask`` is plain causal (or None), else ``None``."""
    if bsz != 1:
        return None
    ends = torch.arange(k_len - q_len + 1, k_len + 1, device=device)
    if k_len - q_len + 1 < 1:
        return None
    if mask is None:
        return ends
    if (
        mask.ndim != 4
        or mask.shape[0] != 1
        or mask.shape[1] != 1
        or mask.shape[-2] not in (1, q_len)
        or mask.shape[-1] < k_len
    ):
        return None
    rows = mask[0, 0, :, :k_len]
    if rows.shape[0] == 1:
        rows = rows.expand(q_len, -1)
    allowed = torch.arange(k_len, device=device)[None, :] < ends[:, None]
    if mask.dtype == torch.bool:
        if not bool(torch.equal(rows, allowed)):
            return None
    elif not bool(torch.all(torch.where(allowed, rows == 0, rows < -1e4))):
        return None
    return ends


def _get_attention_registry(model_type: Optional[str] = None):
    """Resolve the HF ``ALL_ATTENTION_FUNCTIONS`` registry across Transformers versions."""
    modules = []
    if model_type and model_type.startswith("qwen3_5_moe"):
        modules.append("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    if model_type and model_type.startswith("qwen3_5") and not model_type.startswith("qwen3_5_moe"):
        modules.append("transformers.models.qwen3_5.modeling_qwen3_5")
    modules.append("transformers.modeling_utils")
    import importlib

    for name in modules:
        try:
            mod = importlib.import_module(name)
            reg = getattr(mod, "ALL_ATTENTION_FUNCTIONS", None)
            if reg is not None:
                return reg
        except ImportError:
            continue
    raise ImportError("Could not locate HF ALL_ATTENTION_FUNCTIONS")


def _build_quantization_config(quantization: str):
    """Build a HuggingFace BitsAndBytesConfig for ``4bit`` or ``8bit`` (else ``None``)."""
    mode = quantization.lower().strip()
    if mode in ("auto", "none", ""):
        return None
    if mode not in ("4bit", "8bit"):
        raise ValueError(f"Unsupported quantization mode: {quantization!r} (expected auto|none|8bit|4bit)")
    from transformers import BitsAndBytesConfig

    if mode == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    return BitsAndBytesConfig(load_in_8bit=True)


def load_qwen_model_and_tokenizer(
    model_id: str,
    torch_dtype: Any = "auto",
    low_cpu_mem_usage: bool = True,
    quantization: str = "auto",
):
    """Load a Qwen3.5 / 3.6 / 4 checkpoint (BF16, official FP8, or bitsandbytes 4bit/8bit).

    ``torch_dtype="auto"`` keeps the checkpoint's native precision (official ``-FP8``
    checkpoints load their fine-grained FP8 weights on sm>=8.9; BF16 checkpoints load in BF16).
    Pass ``quantization="8bit"`` or ``"4bit"`` to fit non-FP8 35B checkpoints on sm_80 A100 GPUs.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    qcfg = _build_quantization_config(quantization)
    kwargs = {
        "torch_dtype": torch.bfloat16 if qcfg is not None and torch_dtype == "auto" else torch_dtype,
        "device_map": "auto",
        "low_cpu_mem_usage": low_cpu_mem_usage,
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
    }
    if qcfg is not None:
        kwargs["quantization_config"] = qcfg
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tokenizer


class AuditHookBase:
    """Shared install/fallback logic and GPU-resident, phase-split counters."""

    def __init__(self, model_type: Optional[str] = None, tile: int = 64, max_levels: int = 0):
        self.model_type = model_type
        self.tile = tile
        self.n_levels = max_levels
        self._dense_fallback_fn = None
        self.dense_fallbacks: list[dict[str, Any]] = []
        self.routed_calls = 0
        self._ctr: dict[str, Any] = {}
        self._trace: list[Tensor] = []
        self.peak_tree_bytes = 0
        self.reset_counters()

    # ---- state -------------------------------------------------------------------------
    def reset(self) -> None:
        """Clear per-sequence state (trees, block caches). Call before every prompt."""

    def reset_counters(self) -> None:
        self.reset()
        self.dense_fallbacks = []
        self.routed_calls = 0
        self._ctr = {}
        self._trace = []
        self.peak_tree_bytes = 0

    def assert_zero_fallbacks(self) -> None:
        if self.dense_fallbacks:
            raise AssertionError(
                f"Expected 0 dense fallbacks, got {len(self.dense_fallbacks)}: {self.dense_fallbacks[:3]}"
            )

    # ---- counters ----------------------------------------------------------------------
    def _add(self, key: str, value: Tensor) -> None:
        if key in self._ctr:
            self._ctr[key] = self._ctr[key] + value
        else:
            self._ctr[key] = value.clone()

    def _record(self, phase: str, stats: MaskedStats, k_len: int, q_len: int, h: int) -> None:
        self._add(f"{phase}_exact", stats.exact_keys)
        self._add(f"{phase}_available", stats.available)
        self._add(f"{phase}_residual", stats.residual_nodes)
        self._add(f"{phase}_head_queries", torch.tensor(h * q_len, device=stats.exact_keys.device))
        for li, (c, s) in enumerate(zip(stats.level_candidates, stats.level_selected)):
            self._add(f"{phase}_cand_L{li}", c)
            self._add(f"{phase}_sel_L{li}", s)
        if phase == "decode":
            row = [torch.tensor(k_len, device=stats.exact_keys.device), stats.exact_keys, stats.residual_nodes]
            for li in range(self.n_levels):
                row.append(stats.level_candidates[li] if li < len(stats.level_candidates) else stats.exact_keys * 0)
                row.append(stats.level_selected[li] if li < len(stats.level_selected) else stats.exact_keys * 0)
            self._trace.append(torch.stack([x.to(torch.long) for x in row]))

    def summary(self) -> dict[str, Any]:
        """Read all counters (single host transfer)."""
        keys = sorted(self._ctr)
        vals = torch.stack([self._ctr[k].to(torch.float64).reshape(()) for k in keys]).cpu().tolist() if keys else []
        c = dict(zip(keys, vals))
        out: dict[str, Any] = {"routed_calls": self.routed_calls, "dense_fallbacks": len(self.dense_fallbacks)}
        for phase in ("prefill", "decode"):
            ex = c.get(f"{phase}_exact", 0.0)
            av = c.get(f"{phase}_available", 0.0)
            res = c.get(f"{phase}_residual", 0.0)
            hq = c.get(f"{phase}_head_queries", 0.0)
            out[f"{phase}_exact_keys"] = ex
            out[f"{phase}_available_keys"] = av
            out[f"{phase}_key_share"] = ex / av if av else None
            out[f"{phase}_residual_nodes"] = res
            out[f"{phase}_total_vec_share"] = (ex + res) / av if av else None
            out[f"{phase}_head_queries"] = hq
            out[f"{phase}_mean_candidates_per_level"] = [
                c.get(f"{phase}_cand_L{i}", 0.0) / hq if hq else None for i in range(self.n_levels)
            ]
            out[f"{phase}_mean_selected_per_level"] = [
                c.get(f"{phase}_sel_L{i}", 0.0) / hq if hq else None for i in range(self.n_levels)
            ]
        tot_av = out["prefill_available_keys"] + out["decode_available_keys"]
        out["key_share"] = (out["prefill_exact_keys"] + out["decode_exact_keys"]) / tot_av if tot_av else None
        out["peak_tree_bytes"] = self.peak_tree_bytes
        return out

    def decode_trace(self) -> list[list[int]]:
        """Per decode call: [k_len, exact_keys, residual_nodes, cand_L0, sel_L0, ...] (summed over heads)."""
        if not self._trace:
            return []
        return torch.stack(self._trace).cpu().tolist()

    # ---- install -----------------------------------------------------------------------
    def _fallback(self, module, query, key, value, mask, scaling, dropout, kwargs, reason: str):
        self.dense_fallbacks.append({"layer": int(getattr(module, "layer_idx", -1)), "Q": query.shape[-2], "K": key.shape[-2], "reason": reason})
        self.reset()
        return self._dense_fallback_fn(module, query, key, value, mask, scaling=scaling, dropout=dropout, **kwargs)

    @contextlib.contextmanager
    def installed(self):
        """Install as the active HF ``sdpa`` attention backend for the duration of the block."""
        iface = _get_attention_registry(self.model_type)
        old_local = iface._local_mapping.get("sdpa")
        self._dense_fallback_fn = old_local if old_local is not None else iface["sdpa"]
        self.reset()
        iface._local_mapping["sdpa"] = self.forward
        try:
            yield self
        finally:
            if old_local is None:
                iface._local_mapping.pop("sdpa", None)
            else:
                iface._local_mapping["sdpa"] = old_local
            self.reset()

    def forward(self, module, query, key, value, mask, scaling, dropout=0.0, **kwargs):  # pragma: no cover
        raise NotImplementedError


class ZhaVModelHook(AuditHookBase):
    """ZHA (``emit_residuals=False``) or ZHA-V (``True``) attention for HF models.

    Faithful-to-Zyphra defaults: ``window=0`` (sink + current chunk), uncapped per-head
    top-p, same ``p`` at every level, ZHA in both prefill and decode.
    """

    def __init__(
        self,
        refs: dict[int, Tensor] | Tensor,
        p: float = 0.95,
        chunk: int = 4,
        rotary_dim: int = 64,
        theta: float = 1e7,
        max_levels: int = 6,
        window: int = 0,
        tile: int = 256,
        emit_residuals: bool = True,
        residual_gate: float | Tensor | dict[int, float | Tensor] = 1.0,
        residual_max_level: Optional[int] = None,
        adaptive_gate_beta: float = 0.0,
        head_p: Optional[dict[int, Tensor]] = None,
        v_summary: str = "per_ref",
        tree_dtype: torch.dtype = torch.bfloat16,
        engine: str = "masked",
        use_triton: bool = True,
        use_gqa_kernel: bool = False,
        gqa_pooled_selection: bool = False,
        model_type: Optional[str] = None,
        expected_tokens: Optional[int] = None,
    ):
        if engine not in ("masked", "sparse"):
            raise ValueError("engine must be 'masked' (accuracy) or 'sparse' (decode speed)")
        self.refs = refs
        self.p = p
        self.chunk = chunk
        self.rotary_dim = rotary_dim
        self.theta = theta
        self.max_levels = max_levels
        self.window = window
        self.emit_residuals = emit_residuals
        self.residual_gate = residual_gate
        self.residual_max_level = residual_max_level
        self.adaptive_gate_beta = adaptive_gate_beta
        self.head_p = head_p or {}
        self.v_summary = v_summary
        self.tree_dtype = tree_dtype
        self.engine = engine
        self.use_triton = use_triton
        self.use_gqa_kernel = use_gqa_kernel
        self.gqa_pooled_selection = gqa_pooled_selection
        self.expected_tokens = expected_tokens
        self.states: dict[int, TreeCache] = {}
        super().__init__(model_type=model_type, tile=tile, max_levels=max_levels)

    def reset(self) -> None:
        self.states = {}

    def _refs(self, lid: int, device) -> Tensor:
        return self.refs[lid].to(device=device)

    def _gate(self, lid: int, device) -> float | Tensor:
        g = self.residual_gate.get(lid, 1.0) if isinstance(self.residual_gate, dict) else self.residual_gate
        return g.to(device=device) if isinstance(g, Tensor) else float(g)

    def forward(self, module, query, key, value, mask, scaling, dropout=0.0, **kwargs):
        if module.training or dropout:
            raise ValueError("ZhaVModelHook supports inference only")
        bsz, h, q_len, d = query.shape
        k_len = key.shape[-2]
        lid = int(module.layer_idx)
        ends = _simple_causal_ends(mask, bsz, q_len, k_len, query.device)
        if ends is None:
            return self._fallback(module, query, key, value, mask, scaling, dropout, kwargs, "non-causal mask or batch>1")

        cache = self.states.get(lid)
        if cache is None or cache.length != k_len - q_len:
            cache = TreeCache(
                self._refs(lid, query.device),
                chunk=self.chunk,
                scale=scaling,
                rotary_dim=self.rotary_dim,
                theta=self.theta,
                max_levels=self.max_levels,
                with_values=self.emit_residuals,
                tree_dtype=self.tree_dtype,
                expected_tokens=self.expected_tokens,
                v_summary=self.v_summary,
            )
            self.states[lid] = cache
        levels = cache.extend(key[0], value[0] if self.emit_residuals else None)
        self.peak_tree_bytes = max(self.peak_tree_bytes, sum(c.nbytes() for c in self.states.values()))

        gate = self._gate(lid, query.device) if self.emit_residuals else 0.0
        hp = self.head_p.get(lid)
        if hp is not None:
            hp = hp.to(query.device)
        phase = "decode" if q_len == 1 else "prefill"

        if self.engine == "sparse" and q_len == 1:
            out = self._sparse_decode(query, key, value, levels, ends, scaling, gate, hp, module.num_key_value_groups, h)
        else:
            k_in = key[0] if key.is_cuda and key.dtype == torch.bfloat16 else key[0].float()
            v_in = value[0] if value.is_cuda and value.dtype == torch.bfloat16 else value[0].float()
            parts = []
            for begin in range(0, q_len, self.tile):
                stop = min(q_len, begin + self.tile)
                o, stats = masked_zha_attention(
                    query[0, :, begin:stop],
                    k_in,
                    v_in,
                    levels,
                    ends[begin:stop],
                    chunk=self.chunk,
                    scale=scaling,
                    p=self.p,
                    head_p=hp,
                    window=self.window,
                    emit_residuals=self.emit_residuals,
                    residual_gate=gate,
                    residual_max_level=self.residual_max_level,
                    adaptive_gate_beta=self.adaptive_gate_beta,
                )
                self._record(phase, stats, k_len, stop - begin, h)
                parts.append(o)
            out = torch.cat(parts, dim=1)
        self.routed_calls += 1
        return out.to(query.dtype).unsqueeze(0).transpose(1, 2).contiguous(), None

    def _sparse_decode(self, query, key, value, levels, ends, scaling, gate, hp, groups, h):
        """Gather/Triton decode path (speed experiments; same semantics, fp32 scoring)."""
        from zhav.attention import zha_v_attention_pytorch
        from zhav.routing import select_blocks_and_residuals
        from zhav.triton_kernels import (
            HAS_TRITON,
            block_sparse_zhav_attention_triton,
            gqa_block_sparse_zhav_attention_triton,
        )

        q = query[0]
        routing = select_blocks_and_residuals(
            q,
            levels,
            ends,
            chunk=self.chunk,
            p=self.p,
            groups=groups,
            scale=scaling,
            window=self.window,
            gqa_pooled_selection=self.gqa_pooled_selection,
            emit_residuals=self.emit_residuals,
            residual_max_level=self.residual_max_level,
            head_p=hp,
            use_triton_scorer=self.use_triton and q.is_cuda,
        )
        stats = MaskedStats(
            exact_keys=routing.leaf_key_count,
            available=routing.available_key_count,
            residual_nodes=routing.residual_node_count,
            level_candidates=routing.level_candidates,
            level_selected=routing.level_selected,
        )
        self._record("decode", stats, key.shape[-2], 1, h)
        g = gate if self.emit_residuals else 0.0
        if self.use_triton and HAS_TRITON and q.is_cuda:
            if self.use_gqa_kernel:
                return gqa_block_sparse_zhav_attention_triton(
                    q, key[0], value[0], routing, self.chunk, scaling,
                    residual_gate=g, adaptive_gate_beta=self.adaptive_gate_beta,
                )
            return block_sparse_zhav_attention_triton(
                q, key[0], value[0], routing, self.chunk, scaling,
                residual_gate=g, adaptive_gate_beta=self.adaptive_gate_beta,
            )
        return zha_v_attention_pytorch(
            q, key[0], value[0], routing, self.chunk, scaling,
            residual_gate=g, adaptive_gate_beta=self.adaptive_gate_beta,
        )
