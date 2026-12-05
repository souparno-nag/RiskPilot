"""The Reviewer: disagree / commit / affirm (Design §12.3).

A second LLM call over the **same DATA block** the writer saw
(`commentary.writer_data`) plus the draft, shown flat as section name →
text (``portfolio_summary`` and one per holding), so the reviewer's
``revised_sections`` keys are exactly those names.

**Validation** (`parse_verdict`). The verdict must be one of the three.
``disagree`` needs a non-empty ``revised_sections`` whose keys are all
section names of the draft and whose values are non-empty strings;
``commit`` needs a non-empty ``added_observation``. Fields a verdict
doesn't use are dropped. A malformed reply is retried once, with its
problems appended to the prompt. A second malformed reply is recorded as
``affirm`` with ``inconclusive=True``: the draft renders unchanged and the
guardrail carries the weight. An adapter failure is not retried here (the
adapter already retried): `review_draft` returns ``None`` with the reason in
``errors``, and the draft renders unchanged.

**Final text** (`final_sections`): ``disagree`` swaps each revised section
into the draft and keeps the rest; ``commit`` adds the observation as its own
``added_observation`` section after the draft's; ``affirm`` (and no review
at all) keeps the draft. The guardrail checks this final text, not the
draft: reviewer text is LLM output like any other.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from riskpilot.agents.commentary import LLM, prompt_values
from riskpilot.models import CommentaryDraft, ReviewVerdict

__all__ = [
    "ADDED_OBSERVATION",
    "MAX_ATTEMPTS",
    "PROMPT_PATH",
    "STAGE",
    "VERDICTS",
    "draft_sections",
    "final_sections",
    "parse_verdict",
    "render_prompt",
    "review_draft",
]

STAGE = "reviewer"  # the LLM adapter's per-stage label (§12.1)
VERDICTS = ("disagree", "commit", "affirm")
MAX_ATTEMPTS = 2  # one retry on a malformed reply
ADDED_OBSERVATION = "added_observation"  # the final-text section a commit adds
PORTFOLIO_SECTION = "portfolio_summary"
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "reviewer.txt"
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def draft_sections(draft: CommentaryDraft) -> dict[str, str]:
    """The draft as ``{"portfolio_summary": ..., "<TICKER>": ...}``."""
    return {PORTFOLIO_SECTION: draft.portfolio_summary, **draft.per_asset}


def final_sections(draft: CommentaryDraft, review: ReviewVerdict | None) -> dict[str, str]:
    """The text that renders, and that the guardrail checks (§12.3)."""
    sections = draft_sections(draft)
    if review is None:
        return sections
    if review.verdict == "disagree" and review.revised_sections:
        return {k: review.revised_sections.get(k, text) for k, text in sections.items()}
    if review.verdict == "commit" and review.added_observation:
        return {**sections, ADDED_OBSERVATION: review.added_observation}
    return sections


def render_prompt(data: dict, draft: CommentaryDraft, *, problems: Sequence[str] = ()) -> str:
    """The reviewer prompt from ``prompts/reviewer.txt``: one pass over the
    ``{name}`` placeholders, so JSON braces stay literal."""
    sections = draft_sections(draft)
    values = {
        **prompt_values(data),
        "draft": json.dumps(sections, indent=2, ensure_ascii=False),
        "sections": ", ".join(sections),
    }
    template = PROMPT_PATH.read_text(encoding="utf-8")
    prompt = _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)
    if problems:
        prompt += (
            "\nYOUR PREVIOUS REPLY WAS REJECTED:\n"
            + "\n".join(f"- {p}" for p in problems)
            + "\nReturn the complete JSON again, fixing these problems.\n"
        )
    return prompt


def _text(x: Any) -> str | None:
    return x.strip() if isinstance(x, str) and x.strip() else None


def parse_verdict(
    parsed: Any, sections: Sequence[str], model: str
) -> tuple[ReviewVerdict | None, list[str]]:
    """(verdict, problems): a valid `ReviewVerdict`, or ``None`` with what
    was wrong with the reply."""
    if not isinstance(parsed, dict):
        return None, ["the reply was not a JSON object"]
    verdict = str(parsed.get("verdict") or "").strip().lower()
    if verdict not in VERDICTS:
        return None, [f'"verdict" must be one of disagree, commit, affirm (got {parsed.get("verdict")!r})']
    reasoning = _text(parsed.get("reasoning")) or ""
    revised = observation = None
    problems = []
    if verdict == "disagree":
        raw = parsed.get("revised_sections")
        if not isinstance(raw, dict) or not raw:
            problems.append('"disagree" needs a non-empty "revised_sections" object')
        else:
            unknown = [str(k) for k in raw if k not in sections]
            if unknown:
                problems.append(
                    f'"revised_sections" keys must be section names from DRAFT ({", ".join(sections)});'
                    f" got {', '.join(unknown)}"
                )
            empty = [str(k) for k, v in raw.items() if k in sections and _text(v) is None]
            if empty:
                problems.append(f'"revised_sections" needs non-empty text for {", ".join(empty)}')
            revised = {k: _text(v) for k, v in raw.items()}
    elif verdict == "commit":
        observation = _text(parsed.get("added_observation"))
        if observation is None:
            problems.append('"commit" needs a non-empty "added_observation"')
    if problems:
        return None, problems
    return (
        ReviewVerdict(
            verdict=verdict,
            reasoning=reasoning,
            revised_sections=revised,
            added_observation=observation,
            inconclusive=False,
            model=model,
        ),
        [],
    )


def review_draft(
    llm: LLM,
    data: dict,
    draft: CommentaryDraft,
    *,
    errors: list[str] | None = None,
) -> ReviewVerdict | None:
    """Review ``draft``: a `ReviewVerdict` (``affirm`` + ``inconclusive``
    after two malformed replies), or ``None`` if the LLM call failed."""
    errors = errors if errors is not None else []
    sections = list(draft_sections(draft))
    problems: list[str] = []
    model = ""
    for _ in range(MAX_ATTEMPTS):
        response = llm.call(render_prompt(data, draft, problems=problems), stage=STAGE, errors=errors)
        if response is None:
            return None  # the adapter retried and reported it
        model = response.model
        verdict, problems = parse_verdict(response.parsed, sections, model)
        if verdict is not None:
            return verdict
    errors.append(f"reviewer: malformed reply twice, recorded as affirm (inconclusive): {'; '.join(problems)}")
    return ReviewVerdict(
        verdict="affirm",
        reasoning="Review inconclusive: " + "; ".join(problems),
        revised_sections=None,
        added_observation=None,
        inconclusive=True,
        model=model,
    )

