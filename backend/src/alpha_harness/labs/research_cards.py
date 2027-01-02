"""Research cards: paper ideas and forum tips offered to the Power Pool Lab.

The file ``research_cards.jsonl`` in the data folder holds one JSON card per line. A card with
``source`` set to ``wq_forum_thread`` is a tip; every other card is a research idea. Each call
that writes Alphas for a dataset is shown one idea card, plus the tips that match the dataset's
fields. Which card is shown comes from how well Alphas written under it did before: unused cards
first, then the best by an upper-confidence bound. When no file exists the lab is unchanged.

Each batch is tagged with its card id, and once every simulation of the batch has finished the
mean Sharpe is credited to the card, once, by marking the batch's trials as credited.
"""

import asyncio
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from sqlalchemy import select

from ..config import DATA_DIR
from ..db.models import Trial, TrialState

if TYPE_CHECKING:
    from collections.abc import Iterable

log = structlog.get_logger(__name__)

CARDS_FILE = "research_cards.jsonl"
CREDIT_WINDOW = 600
SCORE_FLOOR, SCORE_CEILING, SCORE_SCALE = -1.0, 3.0, 2.0
REVERSED_BELOW = -1.0
REVERSED_AFTER = 2
RETIRE_AFTER = 8

_lock = asyncio.Lock()


def lock() -> asyncio.Lock:
    """The lock every reader and writer of the cards file takes."""
    return _lock


def cards_path() -> Path:
    return DATA_DIR / CARDS_FILE


def _norm(items: Iterable[Any] | str | None) -> set[str]:
    if isinstance(items, str):
        items = [items]
    return {x.strip().lower() for x in (items or []) if isinstance(x, str) and x.strip()}


def load_cards(path: Path | None = None) -> list[dict[str, Any]]:
    """The cards in the file. A line that is not a JSON object is skipped, not fatal."""
    target = path or cards_path()
    if not target.exists():
        return []
    cards: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8-sig") as f:
        for number, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                card = json.loads(text)
            except json.JSONDecodeError:
                log.warning("research_cards.bad_line", line=number)
                continue
            if isinstance(card, dict) and card.get("id"):
                cards.append(card)
            else:
                log.warning("research_cards.skipped", line=number)
    return cards


def save_cards(path: Path, cards: list[dict[str, Any]]) -> None:
    """Write the file whole through a temporary file, so a crash cannot leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for card in cards:
                f.write(json.dumps(card, ensure_ascii=False) + "\n")
        Path(name).replace(path)
    except Exception:
        Path(name).unlink(missing_ok=True)
        raise


def _apply_cooldown(
    pool: list[dict[str, Any]], current_round: int, cooldown_rounds: int
) -> list[dict[str, Any]]:
    if cooldown_rounds <= 0 or not pool:
        return pool
    ready = [
        c
        for c in pool
        if c.get("last_used_round") is None
        or (current_round - int(c["last_used_round"])) >= cooldown_rounds
    ]
    return ready or pool  # a small deck relaxes the cooldown rather than offering nothing


def retire_failures(cards: list[dict[str, Any]]) -> list[str]:
    """Stop offering a card that has had its chance and whose best runs still lose money.

    Judged on the same score the picker sees (each expression's best run), after
    ``RETIRE_AFTER`` batches. The card stays in the file with ``retired`` set, so deleting that
    key brings it back.
    """
    gone: list[str] = []
    for card in cards:
        if card.get("retired") or card.get("source") == "wq_forum_thread":
            continue
        raw = card.get("avg_score")
        if raw is not None and int(card.get("times_used", 0)) >= RETIRE_AFTER and float(raw) < 0:
            card["retired"] = True
            gone.append(str(card.get("id")))
    return gone


def is_reversed(card: dict[str, Any]) -> bool:
    """Whether Alphas written from this idea score strongly negative again and again.

    That means the idea is real but works the other way round in this market: negate it.
    """
    raw = card.get("avg_score", card.get("avg_fitness"))
    uses = int(card.get("times_used", 0))
    return raw is not None and uses >= REVERSED_AFTER and float(raw) <= REVERSED_BELOW


def _ucb_pick(
    pool: list[dict[str, Any]],
    targets: set[str],
    rng: random.Random,
    exploration_c: float = 0.8,
    exact_field_bonus: float = 0.20,
) -> dict[str, Any]:
    """An unused card at random, else the highest upper-confidence score."""
    unseen = [c for c in pool if int(c.get("times_used", 0)) == 0]
    if unseen:
        exact = [c for c in unseen if targets & _norm(c.get("fields"))]
        return rng.choice(exact or unseen)

    total = max(2, sum(int(c.get("times_used", 0)) for c in pool))
    best, best_score = pool[0], float("-inf")
    for c in pool:
        uses = max(1, int(c.get("times_used", 0)))
        raw = c.get("avg_score", c.get("avg_fitness"))
        if raw is None:
            raw = c.get("best_score", c.get("best_fitness"))
        if raw is not None and is_reversed(c):
            raw = -float(raw)
        exploit = (
            0.0 if raw is None else max(SCORE_FLOOR, min(float(raw), SCORE_CEILING)) / SCORE_SCALE
        )
        explore = exploration_c * math.sqrt((2.0 * math.log(total)) / uses)
        bonus = exact_field_bonus if targets & _norm(c.get("fields")) else 0.0
        score = exploit + explore + bonus + rng.uniform(0.0, 1e-6)
        if score > best_score:
            best, best_score = c, score
    return best


def _collect_tips(
    exact: list[dict[str, Any]], same_dataset: list[dict[str, Any]], max_tips: int
) -> list[str]:
    """Tips without repeats, those for the exact field before those for the dataset."""
    tips: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        clean = text.strip()
        if clean and clean.lower() not in seen and len(tips) < max_tips:
            seen.add(clean.lower())
            tips.append(clean)

    for bucket in (exact, same_dataset):
        for card in bucket:
            written = card.get("chat_tips") or []
            for tip in written:
                if isinstance(tip, str):
                    add(tip)
            if card.get("source") == "wq_forum_thread" and not written:
                idea = card.get("core_idea")
                if isinstance(idea, str):
                    add(idea)
            if len(tips) >= max_tips:
                return tips
    return tips


def select_research_context(
    cards: list[dict[str, Any]],
    target_fields: Iterable[str] | str,
    target_dataset: str,
    *,
    current_round: int = 0,
    cross_dataset_prob: float = 0.25,
    exploration_c: float = 0.8,
    cooldown_rounds: int = 2,
    max_tips: int = 5,
    seed: int | None = None,
) -> dict[str, Any]:
    """One idea card (from this dataset, or an analogy from another) and the matching tips."""
    rng = random.Random(seed)
    targets = _norm(target_fields)
    dataset = target_dataset.strip().lower()

    def on_target(c: dict[str, Any]) -> bool:
        return bool(targets & _norm(c.get("fields")))

    def on_dataset(c: dict[str, Any]) -> bool:
        return not on_target(c) and dataset in _norm(c.get("datasets"))

    tips = _collect_tips(
        [c for c in cards if on_target(c)],
        [c for c in cards if on_dataset(c)],
        max_tips,
    )
    ideas = [c for c in cards if c.get("source") != "wq_forum_thread" and not c.get("retired")]
    if not ideas:
        return {"card": None, "mode": "none", "forum_tips": tips}

    local = [c for c in ideas if on_target(c)] + [c for c in ideas if on_dataset(c)]
    cross = [c for c in ideas if not on_target(c) and dataset not in _norm(c.get("datasets"))]
    if cross and rng.random() < cross_dataset_prob:
        pool, mode = _apply_cooldown(cross, current_round, cooldown_rounds), "cross_dataset"
    elif local:
        pool, mode = _apply_cooldown(local, current_round, cooldown_rounds), "local"
    else:
        pool = _apply_cooldown(cross, current_round, cooldown_rounds)
        mode = "cross_dataset_fallback"
    card = _ucb_pick(pool, targets, rng, exploration_c)
    return {"card": card, "mode": mode, "forum_tips": tips}


def record_card_outcome(
    cards: list[dict[str, Any]], card_id: str, score: float, current_round: int
) -> bool:
    """Add one batch's score to a card. Call it once per batch, not once per Alpha."""
    for card in cards:
        if card.get("id") != card_id:
            continue
        uses = int(card.get("times_used", 0))
        prior = card.get("avg_score", card.get("avg_fitness"))
        average = (
            score if uses == 0 or prior is None else (float(prior) * uses + score) / (uses + 1)
        )
        best = card.get("best_score", card.get("best_fitness"))
        card["times_used"] = uses + 1
        card["avg_score"] = round(average, 4)
        card["best_score"] = round(score if best is None else max(float(best), score), 4)
        card["last_used_round"] = current_round
        return True
    return False


def format_for_strategist(selection: dict[str, Any], label: str) -> str:
    """The prompt block: the chosen card and the tips, about 150 to 250 tokens."""
    card = selection.get("card")
    tips = selection.get("forum_tips") or []
    if not card and not tips:
        return ""
    lines = [f"RESEARCH CARD FOR {label}"]
    if card:
        cross = "cross" in str(selection.get("mode", ""))
        origin = "ANALOGY FROM ANOTHER DATASET" if cross else "RESEARCH IDEA FOR THIS DATASET"
        lines.append(f"[{origin}] {card.get('id')}")
        lines.append(f"Core idea: {card.get('core_idea', '')}")
        lines.append(f"Signal recipe: {card.get('signal_recipe', '')}")
        if cross:
            lines.append(
                "Transfer only the economic mechanism to this dataset's fields; "
                "do not copy field names from the card."
            )
        if is_reversed(card):
            lines.append(
                f"REVERSED HERE: Alphas written from this idea averaged Sharpe "
                f"{float(card.get('avg_score', 0)):.1f} in this market, so it works the other "
                "way round. Write the opposite direction: negate the signal, for example "
                "-1 * (...) or swap the two sides of a difference, so the stocks the idea "
                "would buy are sold."
            )
        lines.append(
            "Write several of the Alphas as different ways of expressing this idea, "
            "and keep the rest free."
        )
    if tips:
        lines.append("Tips for these fields:")
        lines.extend(f"- {tip}" for tip in tips)
    return "\n".join(lines)


async def offer(
    db: Any,
    study_id: int,
    dataset: str,
    field_ids: list[str],
    current_round: int,
    pending_message: str,
) -> tuple[str, str | None, bool]:
    """Credit finished batches, then pick the card for the next call.

    Returns the prompt block, the chosen card id and whether the card was offered reversed, or
    ``("", None, False)`` with no cards file.
    Never raises: a damaged file costs the cards, not the task.
    """
    path = cards_path()
    if not path.exists():
        return "", None, False
    try:
        async with _lock:
            cards = await asyncio.to_thread(load_cards, path)
            if not cards:
                return "", None, False
            await _credit(db, study_id, cards, current_round, pending_message)
            retire_failures(cards)
            selection = select_research_context(
                cards, field_ids, dataset, current_round=current_round
            )
            card = selection.get("card")
            if card is not None:
                card["last_used_round"] = current_round
            await asyncio.to_thread(save_cards, path, cards)
            text = format_for_strategist(selection, dataset)
            return text, (str(card["id"]) if card else None), bool(card and is_reversed(card))
    except Exception:
        log.exception("research_cards.offer_failed", study_id=study_id)
        return "", None, False


async def _credit(
    db: Any,
    study_id: int,
    cards: list[dict[str, Any]],
    current_round: int,
    pending_message: str,
) -> None:
    """Credit each batch whose simulations have all finished, once."""
    async with db.session() as session:
        rows = (
            await session.scalars(
                select(Trial)
                .where(Trial.study_id == study_id)
                .order_by(Trial.number.desc())
                .limit(CREDIT_WINDOW)
            )
        ).all()
        batches: dict[tuple[str, int], list[Trial]] = {}
        for trial in rows:
            p = trial.params or {}
            if p.get("card") and p.get("batch") is not None and not p.get("credited"):
                batches.setdefault((str(p["card"]), int(p["batch"])), []).append(trial)
        for (card_id, _), trials in batches.items():
            waiting = any(
                t.state in (TrialState.QUEUED, TrialState.RUNNING)
                or (t.state == TrialState.PRUNED and t.message == pending_message)
                for t in trials
            )
            if waiting:
                continue
            # One expression is simulated under several neutralizations and universes, and
            # some of them (a style factor, say) wreck a signal that works elsewhere. Judge
            # the idea by each expression's best run, not by the average of every run.
            best: dict[str, float] = {}
            for t in trials:
                if (
                    t.state == TrialState.COMPLETE
                    and t.values
                    and isinstance(t.values[0], int | float)
                ):
                    key = t.expression or str(t.id)
                    best[key] = max(best.get(key, float("-inf")), float(t.values[0]))
            scores = list(best.values())
            if scores:
                mean = sum(scores) / len(scores)
                # A batch written reversed is credited as the idea itself, not the negation,
                # so a card stays reversed while the negation keeps working.
                flipped = any((t.params or {}).get("flipped") for t in trials)
                record_card_outcome(cards, card_id, -mean if flipped else mean, current_round)
            for t in trials:
                t.params = {**(t.params or {}), "credited": True}
