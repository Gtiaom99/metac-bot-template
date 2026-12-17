"""Deterministic parsers for the final-answer lines the forecasting prompts ask for.

Free models (OpenRouter free router) often (a) ramble and never write the final
answer, (b) confuse the LLM parser (percentile 10 instead of 0.1, wrong JSON shape),
or (c) make two parser samples disagree by rounding. Parsing the requested lines with
regexes avoids all three and saves LLM requests (free tier: 50/day).

Every function returns None when the text does not contain a clean answer, so the
caller can fall back to a follow-up prompt or the LLM parser.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

PERCENTILES = [10, 20, 40, 60, 80, 90]

_NUM = r"[-+]?(?:\d{1,3}(?:[,\u202f ]\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+"
_SUFFIX = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "mn": 1e6,
           "b": 1e9, "bn": 1e9, "billion": 1e9, "t": 1e12, "trillion": 1e12}


def _clean(text: str) -> str:
    # Drop markdown emphasis/backticks so "**Probability:** 35%" parses.
    return re.sub(r"[*_`]", "", text or "")


def _to_float(raw: str) -> float:
    return float(re.sub(r"[,\u202f ]", "", raw))


def parse_binary(text: str) -> float | None:
    """Last 'Probability: ZZ%' in the text, as a decimal in [0, 1]."""
    hits = re.findall(r"probability\s*[:=]\s*(" + _NUM + r")\s*(%?)", _clean(text), re.I)
    if not hits:
        return None
    raw, pct = hits[-1]
    value = _to_float(raw)
    if pct or value > 1:
        value /= 100
    if not 0 <= value <= 1:
        return None
    return value


def _last_percentile_block(text: str, value_pattern: str) -> dict[int, str] | None:
    """Values of the LAST complete set of 'Percentile NN: value' lines."""
    pat = re.compile(
        r"(?:percentile|p)\s*(\d{1,2})(?:st|nd|rd|th)?\s*(?:percentile)?\s*[:=\-–]\s*(" + value_pattern + r")",
        re.I,
    )
    found: list[tuple[int, str]] = [(int(m.group(1)), m.group(2)) for m in pat.finditer(_clean(text))]
    # Walk backwards and collect the most recent value of each required percentile,
    # stopping when a percentile repeats (that is an earlier draft).
    block: dict[int, str] = {}
    for p, v in reversed(found):
        if p not in PERCENTILES:
            continue
        if p in block:
            break
        block[p] = v
    if set(block) != set(PERCENTILES):
        return None
    return block


def parse_numeric_percentiles(text: str) -> list[tuple[float, float]] | None:
    """[(0.1, v10), ..., (0.9, v90)], non-decreasing values (ties are fixed by forecasting_tools), or None."""
    value_pattern = r"(?:" + _NUM + r")(?:\s*(?:k|m|mn|b|bn|t|thousand|million|billion|trillion)\b)?"
    block = _last_percentile_block(text, value_pattern)
    if block is None:
        return None
    out = []
    for p in PERCENTILES:
        raw = block[p].strip()
        m = re.match(r"(" + _NUM + r")\s*([a-z]*)", raw, re.I)
        if not m:
            return None
        value = _to_float(m.group(1))
        suffix = m.group(2).lower()
        if suffix:
            if suffix not in _SUFFIX:
                return None
            value *= _SUFFIX[suffix]
        out.append((p / 100, value))
    values = [v for _, v in out]
    if any(b < a for a, b in zip(values, values[1:])):
        return None
    return out


def parse_date_percentiles(text: str) -> list[tuple[float, datetime]] | None:
    """[(0.1, d10), ..., (0.9, d90)] as UTC datetimes in chronological order, or None."""
    value_pattern = r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?"
    block = _last_percentile_block(text, value_pattern)
    if block is None:
        return None
    out = []
    for p in PERCENTILES:
        raw = block[p].replace(" ", "T").rstrip("Z")
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
        out.append((p / 100, dt.replace(tzinfo=timezone.utc)))
    dates = [d for _, d in out]
    if any(b < a for a, b in zip(dates, dates[1:])):
        return None
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w%.\s-]", " ", s.lower())).strip()


def parse_multiple_choice(text: str, options: list[str]) -> dict[str, float] | None:
    """{option: probability} for every option, renormalised to sum to 1, or None.

    Uses the last line that names each option and ends in a number. Requires every
    option to be found and the raw numbers to sum to roughly 100% (or 1).
    """
    lines = [_clean(l).strip() for l in (text or "").splitlines() if l.strip()]
    # Longest names first so "Other" does not steal "Other party".
    order = sorted(options, key=len, reverse=True)
    found: dict[str, float] = {}
    for line in reversed(lines):
        m = re.search(r"[:=\-–]\s*(" + _NUM + r")\s*(%?)\s*\.?\s*$", line)
        if not m:
            continue
        label = _norm(line[: m.start()])
        # Bullets are dropped; prefixes like "Option A:" are tolerated by the
        # endswith() match below (up to 12 extra characters).
        label = re.sub(r"^[-•]\s*", "", label).strip()
        for opt in order:
            if opt in found:
                continue
            if label == _norm(opt) or label.endswith(_norm(opt)) and len(label) - len(_norm(opt)) <= 12:
                value = _to_float(m.group(1))
                found[opt] = value / 100 if m.group(2) else value
                break
        if len(found) == len(options):
            break
    if len(found) != len(options):
        return None
    total = sum(found.values())
    if total > 1.5:  # numbers were percentages written without '%'
        found = {k: v / 100 for k, v in found.items()}
        total = sum(found.values())
    if not 0.9 <= total <= 1.1 or any(v < 0 for v in found.values()):
        return None
    return {opt: found[opt] / total for opt in options}


FINAL_ANSWER_REMINDER = (
    "Your analysis above did not end with the final answer in the required format. "
    "Do not repeat the analysis. Reply with ONLY the final answer, exactly in this format:\n"
)


def follow_up_prompt(original_prompt: str, reasoning: str, answer_format: str) -> str:
    """Short prompt asking for only the final answer, keeping the tail of the reasoning."""
    tail = (reasoning or "")[-6000:]
    return (
        f"{original_prompt}\n\n--- Your analysis so far (may be cut off) ---\n{tail}\n---\n\n"
        f"{FINAL_ANSWER_REMINDER}{answer_format}"
    )


def range_fix_prompt(original_prompt: str, reasoning: str, answer_format: str, lower: str, upper: str) -> str:
    """Ask again when every percentile fell outside the question's range (usually a units mix-up)."""
    tail = (reasoning or "")[-4000:]
    return (
        f"{original_prompt}\n\n--- Your previous answer ---\n{tail}\n---\n\n"
        f"Your percentiles are all outside the range this question allows: from {lower} to {upper}. "
        "You probably misread what is being measured or its units. Re-read the question title and "
        "resolution criteria, then give corrected percentiles inside that range unless you are very sure "
        "the outcome lies outside it. Reply with ONLY the final answer in this exact format:\n"
        f"{answer_format}"
    )
