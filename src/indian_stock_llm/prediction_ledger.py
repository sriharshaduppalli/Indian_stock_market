"""Prediction ledger: record every forecast, then score it when it matures.

This is the missing feedback loop. ISM produced directional calls but never
recorded them or checked the outcome, so there was no way to know whether its
signals worked — the negative information coefficients measured by hand had gone
unnoticed for exactly this reason.

Design notes
------------
- Append-only JSONL so a crash cannot corrupt history and the file is diff-able.
- One row per (symbol, horizon, as_of_date). Re-asking the same question on the
  same day does not create duplicates, so hit rates are not inflated by chattiness.
- Scoring uses the *actual* forward return from the same daily series ISM
  analyses, and a direction is counted correct only if it moved the right way by
  more than a noise floor; "neutral" is scored as "no call" rather than as a win.
- Nothing here is used to auto-tune in production. It only measures.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

# Trading-day horizons used to decide when a call has matured.
HORIZON_DAYS: dict[str, int] = {"intraday": 1, "swing": 5, "medium_term": 20}

# A call must beat this move (in %) to count as correctly directional. Without a
# floor, a +0.01% drift would score as a win for a "bullish" call.
NOISE_FLOOR_PCT: dict[str, float] = {"intraday": 0.25, "swing": 0.75, "medium_term": 1.5}

_LOCK = threading.Lock()


@dataclass
class PredictionRecord:
    symbol: str
    horizon: str
    direction: str          # bullish | bearish | neutral
    score: float            # the "indicator bias score" (0-1), not a probability
    price_at_call: Optional[float]
    as_of_date: str         # ISO date of the bar the call was based on
    recorded_at: str = field(default_factory=_now_iso)
    # Filled in later by score_matured():
    scored: bool = False
    price_at_maturity: Optional[float] = None
    realised_pct: Optional[float] = None
    correct: Optional[bool] = None
    scored_at: Optional[str] = None

    def key(self) -> tuple[str, str, str]:
        return (self.symbol.upper(), self.horizon, self.as_of_date)


def _ledger_path(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit)
    return Path(__file__).resolve().parents[2] / "data" / "prediction_ledger.jsonl"


def _read_all(path: Path) -> list[PredictionRecord]:
    if not path.exists():
        return []
    out: list[PredictionRecord] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            try:
                out.append(PredictionRecord(**raw))
            except TypeError:
                # Tolerate rows written by an older/newer schema.
                continue
    except OSError as exc:
        logger.warning("prediction ledger unreadable: %s", exc)
        return []
    return out


def _rewrite(path: Path, records: Iterable[PredictionRecord]) -> None:
    """Rewrite the ledger atomically (score updates need to mutate rows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    tmp.replace(path)


def record_predictions(
    *,
    symbol: str,
    signals: dict[str, Any],
    price_at_call: Optional[float],
    as_of_date: Optional[str] = None,
    ledger_path: str | Path | None = None,
) -> int:
    """Append one row per horizon for a symbol, skipping duplicates.

    `signals` is the prediction payload already built by the engine:
    {"intraday": {"direction":..., "probability":...}, "swing": {...}, ...}

    Returns the number of new rows written.
    """
    sym = (symbol or "").upper().strip()
    if not sym or not isinstance(signals, dict):
        return 0
    day = as_of_date or date.today().isoformat()
    path = _ledger_path(ledger_path)

    with _LOCK:
        existing = _read_all(path)
        seen = {r.key() for r in existing}
        new_rows: list[PredictionRecord] = []
        for horizon in HORIZON_DAYS:
            payload = signals.get(horizon)
            if not isinstance(payload, dict):
                continue
            direction = str(payload.get("direction") or "").lower()
            if direction not in {"bullish", "bearish", "neutral"}:
                continue
            try:
                score = float(payload.get("probability") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            rec = PredictionRecord(
                symbol=sym,
                horizon=horizon,
                direction=direction,
                score=round(score, 4),
                price_at_call=round(float(price_at_call), 2) if price_at_call else None,
                as_of_date=day,
            )
            if rec.key() in seen:
                continue
            seen.add(rec.key())
            new_rows.append(rec)

        if not new_rows:
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for rec in new_rows:
                fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    return len(new_rows)


def _forward_return_pct(symbol: str, from_date: str, trading_days: int) -> Optional[tuple[float, float]]:
    """Return (close_at_from_date, pct_change_after trading_days) from the daily series."""
    try:
        from .analysis_math import _load_ohlcv

        frame = _load_ohlcv(symbol, period="2y")
        if not frame:
            return None
        dates = frame.get("dates") or []
        closes = frame.get("close") or []
        if not dates or len(dates) != len(closes):
            return None
        try:
            start_idx = dates.index(from_date)
        except ValueError:
            # Call date predates the window or was a holiday — find the next bar.
            after = [i for i, d in enumerate(dates) if d >= from_date]
            if not after:
                return None
            start_idx = after[0]
        end_idx = start_idx + trading_days
        if end_idx >= len(closes):
            return None
        start_px = float(closes[start_idx])
        end_px = float(closes[end_idx])
        if start_px <= 0:
            return None
        return start_px, (end_px - start_px) / start_px * 100.0
    except Exception as exc:
        logger.debug("forward return unavailable for %s: %s", symbol, exc)
        return None


def score_matured(ledger_path: str | Path | None = None) -> dict[str, int]:
    """Score every call whose horizon has elapsed. Idempotent."""
    path = _ledger_path(ledger_path)
    with _LOCK:
        records = _read_all(path)
        if not records:
            return {"scored": 0, "pending": 0}
        scored_now = 0
        pending = 0
        for rec in records:
            if rec.scored:
                continue
            days = HORIZON_DAYS.get(rec.horizon, 5)
            outcome = _forward_return_pct(rec.symbol, rec.as_of_date, days)
            if outcome is None:
                pending += 1
                continue
            start_px, realised = outcome
            rec.price_at_call = rec.price_at_call or round(start_px, 2)
            rec.price_at_maturity = round(
                start_px * (1.0 + realised / 100.0), 2
            )
            rec.realised_pct = round(realised, 2)
            floor = NOISE_FLOOR_PCT.get(rec.horizon, 0.5)
            if rec.direction == "neutral":
                # A neutral call is not a directional bet; it cannot be "right".
                rec.correct = None
            elif abs(realised) < floor:
                rec.correct = None  # inside the noise floor: no verdict
            elif rec.direction == "bullish":
                rec.correct = realised >= floor
            else:
                rec.correct = realised <= -floor
            rec.scored = True
            rec.scored_at = _now_iso()
            scored_now += 1
        if scored_now:
            _rewrite(path, records)
        return {"scored": scored_now, "pending": pending}


def ledger_stats(ledger_path: str | Path | None = None) -> dict[str, Any]:
    """Hit rate per horizon, plus a score-bucket breakdown.

    Only directional, non-noise calls count toward hit rate. Neutral calls and
    moves inside the noise floor are reported separately so the denominator is
    honest.
    """
    records = _read_all(_ledger_path(ledger_path))
    if not records:
        return {"total": 0, "scored": 0, "by_horizon": {}}

    by_horizon: dict[str, dict[str, Any]] = {}
    buckets: dict[str, dict[str, int]] = {
        "weak (<55%)": {"wins": 0, "losses": 0},
        "mid (55-65%)": {"wins": 0, "losses": 0},
        "strong (>65%)": {"wins": 0, "losses": 0},
    }

    for rec in records:
        h = by_horizon.setdefault(
            rec.horizon,
            {"total": 0, "scored": 0, "wins": 0, "losses": 0, "neutral": 0, "in_noise": 0},
        )
        h["total"] += 1
        if not rec.scored:
            continue
        h["scored"] += 1
        if rec.direction == "neutral":
            h["neutral"] += 1
            continue
        if rec.correct is None:
            h["in_noise"] += 1
            continue
        if rec.correct:
            h["wins"] += 1
        else:
            h["losses"] += 1

        # Directional confidence: how far the score leaned from 0.5.
        lean = abs(rec.score - 0.5)
        label = "weak (<55%)" if lean < 0.05 else ("mid (55-65%)" if lean < 0.15 else "strong (>65%)")
        buckets[label]["wins" if rec.correct else "losses"] += 1

    for h in by_horizon.values():
        decided = h["wins"] + h["losses"]
        h["hit_rate"] = round(h["wins"] / decided * 100, 1) if decided else None

    bucket_out = {}
    for label, b in buckets.items():
        decided = b["wins"] + b["losses"]
        bucket_out[label] = {
            "wins": b["wins"],
            "losses": b["losses"],
            "hit_rate": round(b["wins"] / decided * 100, 1) if decided else None,
        }

    return {
        "total": len(records),
        "scored": sum(1 for r in records if r.scored),
        "by_horizon": by_horizon,
        "by_score_bucket": bucket_out,
    }
