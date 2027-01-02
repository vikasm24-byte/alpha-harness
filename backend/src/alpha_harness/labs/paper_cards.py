"""Research cards that write themselves: from the papers BRAIN attaches to datasets, and from
the Alphas of a task that worked.

``build`` reads each dataset's ``research_papers`` (BRAIN's own list, whatever shape it has),
asks a model for one or two trading ideas per paper, and adds them to ``research_cards.jsonl``
as cards for that dataset. ``learn`` looks at the best Alphas a task has found on one dataset
and adds a card describing what they share. Both only ever add cards; the scores the cards
earn decide which ones the Power Pool Lab keeps showing (see ``research_cards``).

A model reads the paper's title and whatever summary BRAIN gives, plus what it already knows
of the paper. It does not download the paper, and a card says so when the idea comes from the
title alone.
"""

import asyncio
import json
import re
from typing import TYPE_CHECKING, Any

import structlog
from sqlalchemy import select

from ..db.models import Trial, TrialState
from ..llm.keys import LLMError
from . import research_cards

if TYPE_CHECKING:
    from pathlib import Path

    from ..llm.service import LLMService

log = structlog.get_logger(__name__)

PAPER_SOURCE = "wq_research_paper"
LEARNED_SOURCE = "learned_from_results"
MAX_PAPERS = 40
WINNER_SHARPE = 1.0
MIN_WINNERS = 3
LEARN_EVERY = 10
LEARN_WINDOW = 800

CARD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "core_idea": {"type": "string"},
                    "signal_recipe": {"type": "string"},
                    "from_title_only": {"type": "boolean"},
                },
                "required": ["core_idea", "signal_recipe", "from_title_only"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["cards"],
    "additionalProperties": False,
}

PAPER_SYSTEM = """\
You turn an academic or practitioner paper into trading ideas for WorldQuant BRAIN Alphas.

Each idea is a card with two short parts:
- core_idea: one sentence, the economic mechanism (who mispriced what, and why).
- signal_recipe: one or two sentences saying how to build it from data fields with BRAIN Fast \
Expression operators (ts_rank, ts_zscore, ts_delta, ts_corr, group_rank, trade_when, ...). \
Name the kind of field (for example "analyst estimate revisions"), not a field id.

Rules:
- Use only what the title and summary say and what you reliably know of the paper. If you do \
not recognise the paper, build the idea from the title and the dataset description and set \
from_title_only to true.
- Write the direction a reader can check: say what is bought and what is sold.
- One or two cards per paper. No cards at all when the paper has no tradable idea here.
- Answer only with JSON: {"cards": [{"core_idea": "...", "signal_recipe": "...", \
"from_title_only": false}]}.
"""

LEARN_SYSTEM = """\
You read the best-performing Alphas found on one dataset and say what they have in common.

Write one card with two short parts:
- core_idea: one sentence, the economic mechanism the winners share.
- signal_recipe: one or two sentences saying how to build more Alphas like them, in BRAIN \
Fast Expression terms, including the direction (what is bought) and the shape that worked \
(smoothing, ranking, grouping, conditions).

Write only what the Alphas show. If they share nothing useful, return no cards. Answer only \
with JSON: {"cards": [{"core_idea": "...", "signal_recipe": "...", "from_title_only": false}]}.
"""

_TITLE = ("title", "name", "paperTitle", "paper_title", "headline")
_LINK = ("url", "link", "href", "paperUrl", "paper_url", "ssrn")
_TEXT = ("abstract", "summary", "description", "desc", "text", "note")


def _pick(raw: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        v = raw.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def normalize(item: Any) -> dict[str, str] | None:
    """One paper as ``{title, url, summary}`` whatever BRAIN gave: a string or an object."""
    if isinstance(item, str):
        text = item.strip()
        if not text:
            return None
        if text.startswith(("http://", "https://")):
            return {"title": "", "url": text, "summary": ""}
        return {"title": text, "url": "", "summary": ""}
    if isinstance(item, dict):
        raw: dict[str, Any] = item  # pyright: ignore[reportUnknownVariableType]
        paper = {
            "title": _pick(raw, _TITLE),
            "url": _pick(raw, _LINK),
            "summary": _pick(raw, _TEXT),
        }
        return paper if paper["title"] or paper["url"] else None
    return None


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")[:48] or "paper"


async def collect(endpoints: Any, region: str, delay: int, universe: str) -> list[dict[str, Any]]:
    """Every dataset of one market that carries papers, with its papers normalized."""
    datasets = await endpoints.list_data_sets_all(
        instrumentType="EQUITY", region=region, delay=delay, universe=universe
    )
    found: list[dict[str, Any]] = []
    for d in datasets:
        papers: list[dict[str, str]] = []
        for item in d.research_papers or []:
            paper = normalize(item)
            if paper is not None and paper not in papers:
                papers.append(paper)
        if papers:
            found.append(
                {
                    "dataset_id": d.id,
                    "dataset_name": d.name or d.id,
                    "description": (d.description or "")[:600],
                    "papers": papers,
                }
            )
    return found


def _load_seen(path: Path) -> set[str]:
    try:
        return {str(i) for i in json.loads(path.read_text(encoding="utf-8"))}
    except OSError, ValueError, TypeError:
        return set()


def _save_seen(path: Path, seen: set[str]) -> None:
    try:
        path.write_text(json.dumps(sorted(seen)), encoding="utf-8")
    except OSError:
        log.warning("paper_cards.seen_not_saved", path=str(path))


def _read(text: str) -> list[dict[str, Any]]:
    try:
        body = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return []
        try:
            body = json.loads(text[start : end + 1])
        except ValueError:
            return []
    cards = body.get("cards") if isinstance(body, dict) else None
    return [c for c in (cards or []) if isinstance(c, dict)]


def _clean(raw: dict[str, Any]) -> tuple[str, str] | None:
    idea = str(raw.get("core_idea") or "").strip()
    recipe = str(raw.get("signal_recipe") or "").strip()
    if len(idea) < 15 or len(recipe) < 15:
        return None
    return idea[:400], recipe[:600]


async def build(
    llm: LLMService,
    endpoints: Any,
    *,
    region: str,
    delay: int,
    universe: str,
    model_refs: list[str],
    max_papers: int = MAX_PAPERS,
) -> dict[str, Any]:
    """Add a card or two per paper to the cards file. Returns what was read and added.

    ``model_refs`` are tried in order; one that its key cannot use is skipped for the rest of
    the run, and the build only stops when none is left.
    """
    datasets = await collect(endpoints, region, delay, universe)
    papers_total = sum(len(d["papers"]) for d in datasets)
    path = research_cards.cards_path()
    added: list[str] = []
    tokens = 0
    read = 0
    outcomes = {"no_idea": 0, "too_short": 0, "unreadable": 0, "empty_answer": 0}
    samples: list[dict[str, str]] = []
    error = ""
    failed: dict[str, str] = {}
    seen_path = path.with_name("research_papers_read.json")
    seen = _load_seen(seen_path)
    async with research_cards.lock():
        cards = await asyncio.to_thread(research_cards.load_cards, path)
        known = {str(c.get("id")) for c in cards}
        for d in datasets:
            if error:
                break
            for paper in d["papers"]:
                if read >= max_papers or error:
                    break
                paper_id = f"{slug(d['dataset_id'])}__{slug(paper['title'] or paper['url'])}"
                if paper_id in seen or any(i.startswith(paper_id) for i in known):
                    continue
                user = (
                    f"Dataset: {d['dataset_name']} ({d['dataset_id']})\n"
                    f"Dataset description: {d['description']}\n\n"
                    f"Paper title: {paper['title'] or '(none given)'}\n"
                    f"Paper link: {paper['url'] or '(none given)'}\n"
                    f"Paper summary: {paper['summary'] or '(none given)'}"
                )
                answer = None
                for ref in model_refs:
                    if ref in failed:
                        continue
                    try:
                        answer = await llm.generate(
                            system=PAPER_SYSTEM,
                            user=user,
                            model_ref=ref,
                            response_schema=CARD_SCHEMA,
                            temperature=0.3,
                        )
                        break
                    except LLMError as exc:
                        failed[ref] = f"{type(exc).__name__}: {str(exc)[:300]}"
                        log.warning("paper_cards.llm_failed", model=ref, error=failed[ref])
                if answer is None:
                    error = "; ".join(f"{r}: {e}" for r, e in failed.items()) or "no model to ask"
                    break
                read += 1
                tokens += answer.total_tokens
                parsed = _read(answer.text)
                if not answer.text.strip():
                    outcomes["empty_answer"] += 1
                elif not parsed:
                    outcomes["no_idea" if '"cards"' in answer.text else "unreadable"] += 1
                if not parsed and len(samples) < 4:
                    samples.append(
                        {
                            "paper": paper["title"] or paper["url"],
                            "answer": answer.text[:300],
                            "model": answer.model,
                        }
                    )
                if answer.text.strip() and ('"cards"' in answer.text or parsed):
                    seen.add(paper_id)
                for n, raw in enumerate(parsed, start=1):
                    clean = _clean(raw)
                    if clean is None:
                        outcomes["too_short"] += 1
                        continue
                    card_id = f"{paper_id}__{n}"
                    cards.append(
                        {
                            "id": card_id,
                            "source": PAPER_SOURCE,
                            "core_idea": clean[0],
                            "signal_recipe": clean[1],
                            "datasets": [d["dataset_id"]],
                            "paper": paper["title"] or paper["url"],
                            "url": paper["url"],
                            "from_title_only": bool(raw.get("from_title_only")),
                        }
                    )
                    known.add(card_id)
                    added.append(card_id)
        if added:
            await asyncio.to_thread(research_cards.save_cards, path, cards)
        _save_seen(seen_path, seen)
    return {
        "datasets": len(datasets),
        "papers": papers_total,
        "read": read,
        "added": added,
        "tokens": tokens,
        "outcomes": outcomes,
        "samples": samples,
        "error": error,
        "failed_models": failed,
    }


async def learn(
    db: Any,
    llm: LLMService,
    study_id: int,
    model_ref: str | None,
    current_round: int,
) -> list[str]:
    """Add a card for each dataset whose best Alphas in this task share something.

    Runs every few batches. A dataset is learned again only when its best Alpha changed.
    Never raises: losing a card costs nothing.
    """
    path = research_cards.cards_path()
    if current_round <= 0 or current_round % LEARN_EVERY != 0 or not path.exists():
        return []
    try:
        async with db.session() as session:
            rows = (
                await session.scalars(
                    select(Trial)
                    .where(Trial.study_id == study_id, Trial.state == TrialState.COMPLETE)
                    .order_by(Trial.number.desc())
                    .limit(LEARN_WINDOW)
                )
            ).all()
        best: dict[tuple[str, str], float] = {}
        for t in rows:
            dataset = str((t.params or {}).get("dataset") or "")
            if not (dataset and t.expression and t.values):
                continue
            sharpe = t.values[0]
            if isinstance(sharpe, int | float) and sharpe >= WINNER_SHARPE:
                key = (dataset, t.expression)
                best[key] = max(best.get(key, float("-inf")), float(sharpe))
        by_dataset: dict[str, list[tuple[str, float]]] = {}
        for (dataset, expression), sharpe in best.items():
            by_dataset.setdefault(dataset, []).append((expression, sharpe))
        added: list[str] = []
        async with research_cards.lock():
            cards = await asyncio.to_thread(research_cards.load_cards, path)
            known = {str(c.get("id")) for c in cards}
            for dataset, winners in by_dataset.items():
                if len(winners) < MIN_WINNERS:
                    continue
                winners.sort(key=lambda w: -w[1])
                top = winners[:12]
                card_id = f"learned__{slug(dataset)}__{slug(top[0][0])[:24]}"
                if card_id in known:
                    continue
                user = f"Dataset: {dataset}\nBest Alphas (Sharpe, expression):\n" + "\n".join(
                    f"{s:.2f}  {e}" for e, s in top
                )
                answer = await llm.generate(
                    system=LEARN_SYSTEM,
                    user=user,
                    model_ref=model_ref,
                    response_schema=CARD_SCHEMA,
                    temperature=0.3,
                )
                for raw in _read(answer.text)[:1]:
                    clean = _clean(raw)
                    if clean is not None:
                        cards.append(
                            {
                                "id": card_id,
                                "source": LEARNED_SOURCE,
                                "core_idea": clean[0],
                                "signal_recipe": clean[1],
                                "datasets": [dataset],
                            }
                        )
                        known.add(card_id)
                        added.append(card_id)
            if added:
                await asyncio.to_thread(research_cards.save_cards, path, cards)
        return added
    except Exception:
        log.exception("paper_cards.learn_failed", study_id=study_id)
        return []
