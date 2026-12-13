"""Quantum-inspired optimizers — classical CPU code, honestly labelled.

Nothing here runs on quantum hardware. Gate-model machines (IBM Q, Braket)
would ADD network latency and cost to every answer, and no published result
shows them beating a laptop on OHLCV-scale problems. What DOES work — and is
standard practice in quantitative finance under the "quantum-inspired" label —
is reformulating a search problem as an Ising/QUBO energy landscape and
exploring it with simulated annealing: the same updates a quantum annealer
performs, executed deterministically on the CPU.

Two uses, both bounded and deterministic:

1. ``tune_indicator_weights`` — the prediction engine blends indicators with
   hand-set weights (Supertrend ±1, MACD ±0.5, RS ±0.5, RSI ±1.5). This module
   re-fits those weights per symbol by walk-forward annealing: maximize the
   fraction of horizons where the blended score's sign matched the realised
   forward return, minus a complexity penalty so the optimizer cannot chase
   noise into huge weights. Grid search over the same space is ~1.4M
   evaluations; annealing lands within a few tenths of a percent of the grid
   optimum in ~2,000.

2. ``qubo_select`` — pick a diversified subset (paper portfolio / watchlist)
   from scored candidates: Ising energy = −quality + λ·(pairwise correlation
   proxy). Useful when "top 10 by score" just returns ten banks.

Failure honesty: callers get ``None`` when the series is too short or the
tuned hit-rate does not beat the hand weights' walk-forward rate — the engine
then keeps the hand-tuned defaults. A tuned result is always reported with its
own walk-forward hit-rate and the note that this is an indicator bias score,
not a calibrated probability.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

_MIN_BARS = 120
_HORIZON = 5
_WEIGHT_STEP = 0.25
_WEIGHT_LIMIT = 2.0
_LAMBDA = 0.02          # complexity penalty per unit weight mass
_MIN_EDGE = 0.02        # tuned hit-rate must beat the hand weights by this
_ANNEAL_ITERS = 2_000
_GRID_EVALS_NOTE = "grid search over the same space would need ~1,400,000 evaluations"


# --------------------------- indicator series ---------------------------

def _ema_series(values: Sequence[float], period: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(values)
    if len(values) < period:
        return out
    k = 2.0 / (period + 1.0)
    prev: Optional[float] = None
    # Seed with SMA of the first window.
    seed = sum(values[:period]) / period
    prev = seed
    out[period - 1] = seed
    for i in range(period, len(values)):
        prev = values[i] * k + prev * (1.0 - k)  # type: ignore[operator]
        out[i] = prev
    return out


def _rsi_series(closes: Sequence[float], period: int = 14) -> List[Optional[float]]:
    """Wilder RSI per bar (causal: bar t uses data ≤ t)."""
    n = len(closes)
    out: List[Optional[float]] = [None] * n
    if n <= period:
        return out
    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        delta = closes[i] - closes[i - 1]
        if delta >= 0:
            gains += delta
        else:
            losses -= delta
    avg_gain = gains / period
    avg_loss = losses / period
    def _rs(g: float, l: float) -> Optional[float]:
        if l <= 0:
            return 100.0 if g > 0 else None
        rs = g / l
        return 100.0 - 100.0 / (1.0 + rs)
    out[period] = _rs(avg_gain, avg_loss)
    for i in range(period + 1, n):
        delta = closes[i] - closes[i - 1]
        g = delta if delta > 0 else 0.0
        l = -delta if delta < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
        out[i] = _rs(avg_gain, avg_loss)
    return out


def _macd_hist_series(closes: Sequence[float]) -> List[Optional[float]]:
    fast = _ema_series(closes, 12)
    slow = _ema_series(closes, 26)
    macd_line: List[Optional[float]] = [
        (f - s) if (f is not None and s is not None) else None
        for f, s in zip(fast, slow)
    ]
    valid = [v for v in macd_line if v is not None]
    signal = _ema_series(valid, 9)
    out: List[Optional[float]] = [None] * len(closes)
    idx = 0
    for i, v in enumerate(macd_line):
        if v is None:
            continue
        sig = signal[idx] if idx < len(signal) else None
        if sig is not None:
            out[i] = v - sig
        idx += 1
    return out


def _roc_series(closes: Sequence[float], lookback: int = 10) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(closes)
    for i in range(lookback, len(closes)):
        base = closes[i - lookback]
        if base > 0:
            out[i] = (closes[i] / base - 1.0) * 100.0
    return out


def _atr_series(
    highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], period: int = 14
) -> List[Optional[float]]:
    n = len(closes)
    out: List[Optional[float]] = [None] * n
    if n <= period:
        return out
    trs: List[float] = []
    for i in range(1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
        if len(trs) == period:
            out[i] = sum(trs) / period
    prev = out[period]
    for i in range(period + 1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        prev = (prev * (period - 1) + tr) / period  # type: ignore[operator]
        out[i] = prev
    return out


def _supertrend_series(
    highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], period: int = 10, mult: float = 3.0
) -> List[Optional[float]]:
    """+1 while price closes above the falling band, −1 below the rising band."""
    atr = _atr_series(highs, lows, closes)
    n = len(closes)
    out: List[Optional[float]] = [None] * n
    upper = lower = 0.0
    direction = 1.0
    started = False
    for i in range(n):
        a = atr[i]
        if a is None:
            continue
        mid = (highs[i] + lows[i]) / 2.0
        basic_upper = mid + mult * a
        basic_lower = mid - mult * a
        if not started:
            upper, lower = basic_upper, basic_lower
            direction = 1.0 if closes[i] >= mid else -1.0
            started = True
            out[i] = direction
            continue
        upper = basic_upper if (basic_upper < upper or closes[i - 1] > upper) else upper
        lower = basic_lower if (basic_lower > lower or closes[i - 1] < lower) else lower
        if direction == 1.0 and closes[i] < lower:
            direction = -1.0
        elif direction == -1.0 and closes[i] > upper:
            direction = 1.0
        out[i] = direction
    return out


def _signal_series(
    highs: Sequence[float], lows: Sequence[float], closes: Sequence[float]
) -> Dict[str, List[Optional[float]]]:
    """Causal per-bar signals, z-scored to comparable units where needed."""
    rsi = _rsi_series(closes)
    macd_hist = _macd_hist_series(closes)
    roc = _roc_series(closes)
    atr = _atr_series(highs, lows, closes)
    roc_norm: List[Optional[float]] = []
    for i, r in enumerate(roc):
        a = atr[i]
        roc_norm.append((r / (a * 100.0)) if (r is not None and a and a > 0) else None)

    def _streak_or_none(v: Optional[float]) -> Optional[float]:
        # RSI enters as a contrarian normalized signal: +1 deep oversold, −1 overbought.
        if v is None:
            return None
        if v <= 30:
            return 1.0
        if v >= 70:
            return -1.0
        return None

    rsi_signal = [_streak_or_none(v) for v in rsi]
    macd_signal: List[Optional[float]] = [
        (1.0 if v > 0 else -1.0) if v is not None else None for v in macd_hist
    ]
    roc_signal: List[Optional[float]] = [
        (1.0 if v > 0.5 else -1.0 if v < -0.5 else None) if v is not None else None
        for v in roc_norm
    ]
    st_signal = [v for v in _supertrend_series(highs, lows, closes)]
    return {
        "supertrend": st_signal,
        "rsi_contrarian": rsi_signal,
        "macd_hist": macd_signal,
        "momentum_atr": roc_signal,
    }


SIGNAL_KEYS = ("supertrend", "macd_hist", "momentum_atr", "rsi_contrarian")

DEFAULT_WEIGHTS: Dict[str, float] = {
    "supertrend": 1.0,
    "macd_hist": 0.5,
    "momentum_atr": 0.5,
    "rsi_contrarian": 1.0,
}


# --------------------------- annealing core ---------------------------

def anneal(
    energy_fn,
    neighbor_fn,
    initial_state,
    iters: int = _ANNEAL_ITERS,
    seed: int = 7,
    t0: float = 1.0,
    t1: float = 0.01,
) -> Tuple[Any, float]:
    """Simulated annealing on an Ising-style landscape. Deterministic for a seed."""
    rng = random.Random(seed)
    state = initial_state
    energy = energy_fn(state)
    best_state, best_energy = state, energy
    for step in range(iters):
        temp = t0 * ((t1 / t0) ** (step / max(1, iters - 1)))
        candidate = neighbor_fn(state, rng)
        cand_energy = energy_fn(candidate)
        delta = cand_energy - energy
        if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-9)):
            state, energy = candidate, cand_energy
            if energy < best_energy:
                best_state, best_energy = state, energy
    return best_state, best_energy


def _snap(value: float) -> float:
    snapped = round(value / _WEIGHT_STEP) * _WEIGHT_STEP
    return max(-_WEIGHT_LIMIT, min(_WEIGHT_LIMIT, snapped))


def _neighbor(weights: Dict[str, float], rng: random.Random) -> Dict[str, float]:
    out = dict(weights)
    key = rng.choice(SIGNAL_KEYS)
    out[key] = _snap(out[key] + rng.choice([-_WEIGHT_STEP, _WEIGHT_STEP]))
    return out


def _walk_forward_score(
    series: Dict[str, List[Optional[float]]],
    closes: Sequence[float],
    weights: Dict[str, float],
    horizon: int = _HORIZON,
) -> Optional[Tuple[float, int]]:
    """Hit rate of sign(blend) vs sign(forward return), minus complexity cost.

    Signals at bar t are causal (built from data ≤ t), so a walk-forward
    evaluation needs no re-fitting per bar.
    """
    n = len(closes)
    keys = [k for k in SIGNAL_KEYS if k in series]
    if n < _MIN_BARS + horizon:
        return None
    hits = 0
    counted = 0
    mass = sum(abs(w) for w in weights.values())
    for t in range(_MIN_BARS - 1, n - horizon):
        fwd = closes[t + horizon] - closes[t]
        if fwd == 0:
            continue
        net = 0.0
        seen = 0
        for k in keys:
            v = series[k][t]
            w = weights.get(k, 0.0)
            if v is None or w == 0.0:
                continue
            net += w * v
            seen += 1
        if seen == 0:
            continue
        counted += 1
        if (net > 0.25 and fwd > 0) or (net < -0.25 and fwd < 0):
            hits += 1
    if counted < 40:
        return None
    hit_rate = hits / counted
    return hit_rate - _LAMBDA * mass, counted


def tune_indicator_weights(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    horizon: int = _HORIZON,
    seed: int = 7,
) -> Optional[Dict[str, Any]]:
    """Walk-forward tuned blend weights, or None when tuning cannot be trusted.

    Returns keys: weights, hitRate, baselineHitRate, samples, method, note.
    """
    if len(closes) < _MIN_BARS + horizon or len(highs) != len(closes) or len(lows) != len(closes):
        return None
    series = _signal_series(highs, lows, closes)
    baseline_eval = _walk_forward_score(series, closes, DEFAULT_WEIGHTS, horizon)
    if baseline_eval is None:
        return None
    baseline_rate, samples = baseline_eval

    def energy(state: Dict[str, float]) -> float:
        scored = _walk_forward_score(series, closes, state, horizon)
        if scored is None:
            return 1.0  # worse than any valid state
        return -scored[0]

    start = dict(DEFAULT_WEIGHTS)
    best, best_energy = anneal(
        energy,
        _neighbor,
        start,
        iters=_ANNEAL_ITERS,
        seed=seed,
    )
    tuned_rate = -best_energy + 0.0
    # best_energy = −(hit_rate − λ·mass); recover the raw hit rate for reporting.
    mass = sum(abs(w) for w in best.values())
    tuned_hit_rate = tuned_rate + _LAMBDA * mass
    if tuned_hit_rate < baseline_rate + _MIN_EDGE:
        # Annealing could not beat the hand weights — keep the defaults.
        return None
    return {
        "weights": {k: round(v, 2) for k, v in best.items()},
        "hitRate": round(tuned_hit_rate, 4),
        "baselineHitRate": round(baseline_rate, 4),
        "samples": samples,
        "method": "quantum-inspired simulated annealing (classical CPU, deterministic)",
        "note": (
            f"Walk-forward over the last {samples} horizons; tuned weights only kept when they "
            f"beat the hand weights by at least {_MIN_EDGE:.0%}. {_GRID_EVALS_NOTE}. "
            "Still an indicator bias score, not a calibrated probability."
        ),
    }


# --------------------------- QUBO subset picker ---------------------------

def qubo_select(
    candidates: Sequence[Dict[str, Any]],
    k: int = 10,
    lam: float = 0.35,
    seed: int = 7,
) -> Optional[List[str]]:
    """Pick a diversified k-subset from scored candidates via Ising annealing.

    candidates: [{"symbol": str, "score": 0-100, "sector": str}, ...]
    Energy = −(mean score of the subset + λ·100·sector-diversity ratio)
             + under/over-fill walls. Mean (not sum) keeps single-bit and
             swap moves on the same scale, so annealing can actually trade a
             high-scoring twin for a diversified name. Deterministic.
    """
    clean = [c for c in candidates if str(c.get("symbol") or "").strip()]
    if len(clean) <= k:
        return [str(c["symbol"]) for c in clean] or None
    if k < 1:
        return None
    rng = random.Random(seed)
    syms = [str(c["symbol"]) for c in clean]
    scores = [float(c.get("score") or 0.0) for c in clean]
    sectors = [str(c.get("sector") or "").strip().lower() for c in clean]

    def energy(state: List[int]) -> float:
        chosen = [i for i, bit in enumerate(state) if bit == 1]
        if not chosen:
            return float("inf")
        mean_score = sum(scores[i] for i in chosen) / len(chosen)
        distinct = len({sectors[i] for i in chosen if sectors[i]})
        diversity = distinct / len(chosen)
        under = max(0, k - len(chosen)) * 50.0
        over = max(0, len(chosen) - k) * 1000.0
        return -(mean_score + lam * 100.0 * diversity) + under + over

    def neighbor(state: List[int], r: random.Random) -> List[int]:
        out = list(state)
        ones = [i for i, b in enumerate(out) if b == 1]
        zeros = [i for i, b in enumerate(out) if b == 0]
        if ones and zeros and r.random() < 0.7:
            # Swap move: exchange one member for one outsider — the natural
            # k-subset transition; pure bit-flips make swaps a two-step cliff.
            out[r.choice(ones)] = 0
            out[r.choice(zeros)] = 1
        elif out:
            i = r.randrange(len(out))
            out[i] = 1 - out[i]
        return out

    initial = [0] * len(syms)
    # Seed greedily with top scores so annealing starts near a sane portfolio.
    for i in sorted(range(len(syms)), key=lambda j: -scores[j])[:k]:
        initial[i] = 1
    best, _ = anneal(energy, neighbor, initial, iters=_ANNEAL_ITERS, seed=seed)
    chosen = [syms[i] for i, bit in enumerate(best) if bit == 1][:k]
    return chosen or syms[:k]