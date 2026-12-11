"""Official deterministic grading functions for RULER-13, NoLiMa, MRCR, LongBench v2, and AIME."""

from __future__ import annotations

import re
from difflib import SequenceMatcher


def grade_ruler(pred: str, expected: list[str], task: str) -> tuple[float, bool]:
    """Official RULER-13 scoring: match-any for QA tasks, match-all fraction otherwise."""
    pred_low = pred.lower()
    if task.startswith("qa"):
        hit = any(str(ans).lower() in pred_low for ans in expected)
        return (1.0 if hit else 0.0), hit
    hits = sum(1 for item in expected if str(item).lower() in pred_low)
    frac = hits / max(1, len(expected))
    return frac, hits == len(expected)


def grade_nolima(pred: str, expected: list[str]) -> tuple[float, bool]:
    """Case-insensitive word-boundary entity match for NoLiMa non-literal retrieval."""
    pred_low = pred.lower()
    for ans in expected:
        token = str(ans).strip().lower()
        if not token:
            continue
        if re.search(r"\b" + re.escape(token) + r"\b", pred_low):
            return 1.0, True
    return 0.0, False


def grade_mrcr(response: str, answer: str, random_string_to_prepend: str) -> float:
    """Official OpenAI MRCR SequenceMatcher grader with mandatory hash-prefix check."""
    if not response.startswith(random_string_to_prepend):
        return 0.0
    resp_body = response.removeprefix(random_string_to_prepend)
    ans_body = answer.removeprefix(random_string_to_prepend)
    return float(SequenceMatcher(None, resp_body, ans_body).ratio())


def grade_longbench_v2(pred: str, gold_letter: str, cot: bool = False) -> tuple[float, bool]:
    """Extract the A/B/C/D choice using the official LongBench v2 patterns, then fallbacks.

    Official (THUDM/LongBench ``extract_answer``): ``The correct answer is (X)`` then
    ``The correct answer is X``. Fallbacks: ``\\boxed{X}``, ``answer is/: X``, last standalone letter.
    """
    gold = gold_letter.strip().upper()
    text = pred.replace("*", "").strip()

    for pat in (
        r"The correct answer is \(([A-D])\)",
        r"The correct answer is ([A-D])",
        r"\\boxed\{\s*\(?([A-D])\)?\s*\}",
        r"(?i:correct\s+answer|final\s+answer|answer)\s*(?i:is|:)\s*\(?([A-D])\)?(?![A-Za-z])",
    ):
        matches = re.findall(pat, text)
        if matches:
            hit = matches[-1].upper() == gold
            return (1.0 if hit else 0.0), hit

    matches = re.findall(r"\b([ABCD])\b", text.upper())
    hit = bool(matches) and matches[-1] == gold
    return (1.0 if hit else 0.0), hit


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i]
            depth -= 1
    return None


def grade_aime(pred: str, gold: int | str) -> tuple[float, bool]:
    """Extract integer AIME answer (000..999) from \\boxed{...} or final number."""
    gold_int = int(str(gold).strip())
    boxed = _extract_last_boxed(pred)
    candidate_str = boxed if boxed is not None else pred
    nums = re.findall(r"-?\d+", candidate_str.replace(",", ""))
    if not nums:
        return 0.0, False
    try:
        pred_int = int(nums[-1])
    except ValueError:
        return 0.0, False
    hit = pred_int == gold_int
    return (1.0 if hit else 0.0), hit
