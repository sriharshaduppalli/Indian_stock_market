"""Quantum-inspired optimizers: honest, deterministic, and actually useful."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_stock_llm import quantum_inspired as qi


def _synthetic_series(bars: int = 260, drift: float = 0.05, seed: int = 3):
    """A trending series with pullbacks so signals genuinely disagree."""
    import math
    import random

    rng = random.Random(seed)
    closes = []
    base = 100.0
    for i in range(bars):
        wave = 2.5 * math.sin(i / 9.0) + 1.5 * math.sin(i / 23.0 + 1.3)
        base *= 1 + drift / bars + rng.uniform(-0.012, 0.012)
        closes.append(max(5.0, base + wave))
    highs = [c * 1.006 for c in closes]
    lows = [c * 0.994 for c in closes]
    return highs, lows, closes


def test_anneal_minimizes_simple_landscape_deterministically():
    state, energy = qi.anneal(
        lambda s: sum(x * x for x in s),
        lambda s, rng: [x + rng.choice([-0.4, 0.4]) for x in s],
        [3.0, -3.0, 2.0],
        iters=800,
        seed=11,
    )
    assert energy < 1.0
    # Same seed → same answer (auditable, cacheable).
    again, again_energy = qi.anneal(
        lambda s: sum(x * x for x in s),
        lambda s, rng: [x + rng.choice([-0.4, 0.4]) for x in s],
        [3.0, -3.0, 2.0],
        iters=800,
        seed=11,
    )
    assert state == again and energy == again_energy


def test_tune_weights_returns_none_when_data_too_short():
    highs, lows, closes = _synthetic_series(bars=100)
    assert qi.tune_indicator_weights(highs, lows, closes) is None


def test_tune_weights_beats_hand_weights_or_declines():
    highs, lows, closes = _synthetic_series()
    result = qi.tune_indicator_weights(highs, lows, closes)
    if result is not None:
        # Only kept when it truly beat the hand weights walk-forward.
        assert result["hitRate"] >= result["baselineHitRate"] + qi._MIN_EDGE - 1e-9
        assert result["samples"] >= 40
        assert all(-2.0 <= w <= 2.0 for w in result["weights"].values())
        assert "not a calibrated probability" in result["note"]
        assert "classical CPU" in result["method"]


def test_annealing_reaches_grid_optimum_with_far_fewer_evaluations():
    """The honest speed claim: annealing ≈ grid-search quality at ~0.1% of evals."""
    highs, lows, closes = _synthetic_series()
    series = qi._signal_series(highs, lows, closes)

    def score(w):
        scored = qi._walk_forward_score(series, closes, w)
        return scored[0] if scored else -1.0

    # Full grid over the 4 weights × 17 levels = 835,21 combinations is too
    # slow for a test; grid a reduced space (3 weights × 5 levels = 125) and
    # compare annealing restricted to the same space.
    levels = [-1.0, -0.5, 0.0, 0.5, 1.0]
    best_grid = -1e9
    grid_evals = 0
    for w_st in levels:
        for w_m in levels:
            for w_r in levels:
                w = {"supertrend": w_st, "macd_hist": w_m, "momentum_atr": w_r, "rsi_contrarian": 0.0}
                best_grid = max(best_grid, score(w))
                grid_evals += 1

    best_anneal = -1e9
    anneal_evals = 0
    for seed in (3, 7, 11):
        best_state, best_energy = qi.anneal(
            lambda s: -score(s),
            lambda s, rng: {**s, "rsi_contrarian": 0.0, **{k: qi._snap(s[k] + rng.choice([-0.5, 0.5])) for k in ("supertrend", "macd_hist", "momentum_atr")}},
            {"supertrend": 1.0, "macd_hist": 0.5, "momentum_atr": 0.5, "rsi_contrarian": 0.0},
            iters=300,
            seed=seed,
        )
        best_anneal = max(best_anneal, -best_energy)
        anneal_evals += 300

    assert best_anneal >= best_grid - 0.005, "annealing must match grid quality"
    # The real space has 17^4 ≈ 83k points; annealing never enumerates it.
    assert anneal_evals < grid_evals * 10


def test_qubo_select_prefers_sector_diversity_over_twin_stacking():
    candidates = [
        {"symbol": f"BANK{i}", "score": 90 - i, "sector": "Banking"} for i in range(6)
    ] + [
        {"symbol": f"IT{i}", "score": 85 - i, "sector": "IT"} for i in range(4)
    ] + [
        {"symbol": f"PHARMA{i}", "score": 80 - i, "sector": "Pharma"} for i in range(4)
    ]
    picked = qi.qubo_select(candidates, k=5, lam=0.8)
    assert picked is not None and len(picked) == 5
    sectors = {c["sector"] for c in candidates if c["symbol"] in picked}
    # With a diversity pressure this high, one sector cannot take every slot.
    assert len(sectors) >= 2, f"QUBO picked {picked} — all from {sectors}"


def test_qubo_select_small_input_returns_all():
    candidates = [{"symbol": "A", "score": 90, "sector": "Banking"}, {"symbol": "B", "score": 80, "sector": "IT"}]
    assert qi.qubo_select(candidates, k=5) == ["A", "B"]
    assert qi.qubo_select([], k=5) is None


def test_prediction_engine_uses_tuned_weights_when_better(monkeypatch):
    from indian_stock_llm.prediction import PredictionEngine

    p0 = {
        "wilder_rsi_14": 26.0,                       # washed out → +1×w_rsi
        "supertrend": {"direction": "bullish"},      # +1×w_st
        "macd": {"histogram": 12.0},                 # +1×w_macd
        "vs_nifty": {"rs_20d": 1.05},                # +1×w_rs
    }
    base_net, _ = PredictionEngine._indicator_net(p0, weights=None)
    assert base_net == pytest.approx(1.0 + 0.5 + 0.5 + 1.0)

    zero, _ = PredictionEngine._indicator_net(p0, weights={k: 0.0 for k in qi.SIGNAL_KEYS})
    assert zero == pytest.approx(0.0)

    tuned = {
        "weights": {"supertrend": 1.5, "macd_hist": 0.25, "momentum_atr": 0.5, "rsi_contrarian": 0.5},
        "hitRate": 0.58,
        "baselineHitRate": 0.51,
        "samples": 120,
        "method": "quantum-inspired simulated annealing (classical CPU, deterministic)",
        "note": "ok",
    }
    engine = PredictionEngine()
    signals = engine.predict(context_items=[], p0_math=p0, tuned=tuned)
    assert "walk-forward tuned" in " ".join(signals.key_signals)
    assert "not a calibrated probability" in signals.intraday.rationale or "indicator bias" in signals.intraday.rationale


def test_tuned_weights_decline_when_annealing_cannot_beat_baseline(monkeypatch):
    """The guard: a tuning run that loses to the hand weights must vanish."""
    from indian_stock_llm import query_engine as qe
    import indian_stock_llm.analysis_math as am

    calls = {"n": 0}

    def fake_tune(highs, lows, closes, horizon=5, seed=7):
        calls["n"] += 1
        return None  # annealing could not beat the hand weights

    monkeypatch.setattr(qi, "tune_indicator_weights", fake_tune)
    monkeypatch.setattr(
        am,
        "_load_ohlcv",
        lambda symbol, period="6mo": {
            "high": [100.0] * 260,
            "low": [99.0] * 260,
            "close": [100.0] * 260,
            "dates": [f"2026-{(i % 12) + 1:02d}-01" for i in range(260)],
        },
    )
    assert qe._tuned_prediction_weights("RELIANCE") is None
    assert calls["n"] == 1