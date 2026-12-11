"""Prompt construction and generation settings that follow Zyphra's evaluation protocol.

Zyphra (arXiv:2610.42112, Table IV):
* RULER-13: greedy, thinking disabled, official per-task generation caps (30-128 tokens).
* LongBench v2: native thinking, T=1.0, top-p 0.95, top-k 20, presence penalty 1.5,
  32,768 reasoning + 4,096 answer tokens, prompts capped at 225,280 tokens keeping the first
  and last halves.
* AIME 2026: thinking, T=1.0, top-p 0.95, top-k 20, presence penalty 1.5, avg@16.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import torch

THINK_END = "</think>"
# Qwen's recommended budget-forcing suffix when the reasoning budget is exhausted.
BUDGET_FORCE = (
    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
    + THINK_END
    + "\n\n"
)

RULER_CAPS = {
    "niah": 128,
    "vt": 30,
    "cwe": 120,
    "fwe": 50,
    "qa": 32,
}

LONGBENCH_V2_TEMPLATE = (
    "Please read the following text and answer the question below.\n\n<text>\n{context}\n</text>\n\n"
    "What is the correct answer to this question: {question}\nChoices:\n(A) {A}\n(B) {B}\n(C) {C}\n(D) {D}\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)


def ruler_cap(task: str) -> int:
    base = task.split("_")[0] if task.startswith(("niah", "qa")) else task
    return RULER_CAPS.get(base, 128)


@dataclass
class GenConfig:
    max_new_tokens: int
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    presence_penalty: float = 0.0
    thinking: bool = False
    reasoning_budget: Optional[int] = None  # if set with thinking: budget-forced two-stage decode


GREEDY_NO_THINK = dict(do_sample=False, thinking=False)
ZYPHRA_THINKING = dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5, thinking=True)


def build_prompt(tokenizer, user_text: str, *, fmt: str, thinking: bool, assistant_prefix: str = "") -> str:
    """Render a single-turn prompt.

    ``fmt="raw"``: base-model style ``user_text + assistant_prefix`` (v1 / Qwen3.5-4B-Base).
    ``fmt="chat"``: the model's chat template with ``enable_thinking`` set, followed by the
    assistant prefix (e.g. RULER's official answer prefix) as a prefilled assistant turn.
    """
    if fmt == "raw":
        return user_text + assistant_prefix
    msgs = [{"role": "user", "content": user_text}]
    try:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + assistant_prefix.lstrip()


def render_messages(tokenizer, messages: list[dict], *, thinking: bool) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def strip_thinking(text: str) -> str:
    """Remove any reasoning segment so graders only see the final answer."""
    if THINK_END in text:
        text = text.split(THINK_END)[-1]
    return re.sub(r"<think>.*", "", text, flags=re.S).strip() if "<think>" in text else text.strip()


def truncate_middle(ids: list[int], cap: int) -> list[int]:
    """Keep the first and last halves when a prompt exceeds ``cap`` tokens (Zyphra/LongBench v2)."""
    if len(ids) <= cap:
        return ids
    head = cap // 2
    return ids[:head] + ids[len(ids) - (cap - head) :]


class PresencePenalty:
    """OpenAI-style presence penalty: subtract ``penalty`` from logits of already-generated tokens."""

    def __init__(self, penalty: float, prompt_len: int):
        self.penalty = penalty
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen = input_ids[:, self.prompt_len :]
        if gen.numel() == 0 or self.penalty == 0.0:
            return scores
        seen = torch.zeros_like(scores, dtype=torch.bool)
        seen.scatter_(1, gen, True)
        return scores - self.penalty * seen.to(scores.dtype)


def generate(model, tokenizer, input_ids: torch.Tensor, cfg: GenConfig, *, prefill_chunk: int = 0) -> tuple[str, int]:
    """Generate with Zyphra-style settings; returns (decoded completion, generated token count).

    With ``thinking`` and ``reasoning_budget``: decode up to the budget; if the model has not
    closed its reasoning, append Qwen's budget-forcing suffix and decode ``max_new_tokens``
    more answer tokens. When ``prefill_chunk > 0``, ``ids[:, :-1]`` is prefilled in chunks
    so quadratic indexers (e.g. native QSA) bound peak prefill activation memory.
    """
    def _run(ids: torch.Tensor, max_new: int) -> torch.Tensor:
        kwargs = dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new,
            do_sample=cfg.do_sample,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
        if cfg.presence_penalty:
            from transformers import LogitsProcessorList

            kwargs["logits_processor"] = LogitsProcessorList([PresencePenalty(cfg.presence_penalty, input_ids.shape[1])])
        if cfg.do_sample:
            kwargs.update(temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k or None)
        with torch.inference_mode():
            if prefill_chunk > 0 and ids.shape[1] > prefill_chunk + 1:
                past_kv = None
                n_pre = ids.shape[1] - 1
                for s in range(0, n_pre, prefill_chunk):
                    e = min(n_pre, s + prefill_chunk)
                    try:
                        out = model(input_ids=ids[:, s:e], past_key_values=past_kv, use_cache=True, logits_to_keep=1)
                    except TypeError:
                        out = model(input_ids=ids[:, s:e], past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    del out
                kwargs["past_key_values"] = past_kv
            return model.generate(**kwargs)

    if cfg.thinking and cfg.reasoning_budget:
        out = _run(input_ids, cfg.reasoning_budget)
        text = tokenizer.decode(out[0, input_ids.shape[1] :], skip_special_tokens=False)
        finished = out[0, -1].item() == tokenizer.eos_token_id
        if THINK_END not in text and not finished:
            forced = tokenizer(BUDGET_FORCE, add_special_tokens=False, return_tensors="pt").input_ids.to(out.device)
            out = _run(torch.cat((out, forced), dim=1), cfg.max_new_tokens)
        elif THINK_END in text and not finished:
            out = _run(out, cfg.max_new_tokens)
    else:
        out = _run(input_ids, cfg.max_new_tokens)
    completion = tokenizer.decode(out[0, input_ids.shape[1] :], skip_special_tokens=True)
    return completion, int(out.shape[1] - input_ids.shape[1])
