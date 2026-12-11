"""ZHA-V: Value-Residual Hierarchical Attention (faithful ZHA reimplementation + extensions)."""

from zhav.tree import TreeLevel, rotate, build_tree, update_tree
from zhav.tree_cache import TreeCache
from zhav.routing import (
    RoutingOutput,
    gqa_union_blocks,
    local_start,
    score_candidates_pytorch,
    select_blocks_and_residuals,
)
from zhav.attention import zha_v_attention_pytorch
from zhav.masked_engine import (
    MaskedStats,
    masked_flat_attention,
    masked_sink_local_attention,
    masked_zha_attention,
)
from zhav.losses import (
    multilevel_kl_loss,
    zhav_output_distill_loss,
    calibrate_per_head_p,
)
from zhav.model_hook import (
    AuditHookBase,
    ZhaVModelHook,
    detect_full_attention_layers,
    load_qwen_model_and_tokenizer,
)
from zhav.baselines import SinkLocalHook, FlatBlockIndexerHook
from zhav.roofline import (
    RooflineHardware,
    fit_power_law_scaling,
    model_dense_decode,
    model_flat_qsa_decode,
    model_zhav_decode,
)

__all__ = [
    "TreeLevel",
    "rotate",
    "build_tree",
    "update_tree",
    "TreeCache",
    "RoutingOutput",
    "gqa_union_blocks",
    "local_start",
    "score_candidates_pytorch",
    "select_blocks_and_residuals",
    "zha_v_attention_pytorch",
    "MaskedStats",
    "masked_flat_attention",
    "masked_sink_local_attention",
    "masked_zha_attention",
    "multilevel_kl_loss",
    "zhav_output_distill_loss",
    "calibrate_per_head_p",
    "AuditHookBase",
    "ZhaVModelHook",
    "detect_full_attention_layers",
    "load_qwen_model_and_tokenizer",
    "SinkLocalHook",
    "FlatBlockIndexerHook",
    "RooflineHardware",
    "fit_power_law_scaling",
    "model_dense_decode",
    "model_flat_qsa_decode",
    "model_zhav_decode",
]
