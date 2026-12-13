"""Native ISM sector screen — no dependency on the BYSEL app layer.

Falls back to ISM's own builtin sector primers plus the P0 quant pack, so the
custom LLM can answer "best pharma stocks" on its own.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

# Curated liquid bellwethers per sector, used when the app's screener is absent.
SECTOR_UNIVERSE: dict[str, tuple[str, ...]] = {
    "PHARMA": ("SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA"),
    "BANKING": ("HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK", "BANKBARODA"),
    "IT": ("TCS", "INFY", "WIPRO", "HCLTECH", "TECHM", "LTIM"),
    "AUTO": ("MARUTI", "M&M", "TMPV", "BAJAJ-AUTO", "HEROMOTOCO", "EICHERMOT"),
    "FMCG": ("HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR", "MARICO"),
    "ENERGY": ("RELIANCE", "ONGC", "BPCL", "IOC", "NTPC", "POWERGRID"),
    "METAL": ("TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "SAIL", "NMDC"),
    "DEFENCE": ("HAL", "BEL", "BDL", "MAZDOCK", "COCHINSHIP", "BEML"),
    "CEMENT": ("ULTRACEMCO", "GRASIM", "SHREECEM", "AMBUJACEM", "ACC", "DALBHARAT"),
    "REALTY": ("DLF", "GODREJPROP", "OBEROIRLTY", "PRESTIGE", "PHOENIXLTD", "BRIGADE"),
    "PSU": ("SBIN", "ONGC", "NTPC", "POWERGRID", "COALINDIA", "BHEL"),
    "RAILWAY": ("IRCTC", "RVNL", "IRFC", "TITAGARH", "CONCOR", "RAILTEL"),
    "INFRA": ("LT", "ADANIPORTS", "GMRINFRA", "IRB", "KNRCON", "NBCC"),
}

SECTOR_LABEL: dict[str, str] = {
    "PHARMA": "Pharma",
    "BANKING": "Banking",
    "IT": "IT services",
    "AUTO": "Auto",
    "FMCG": "FMCG",
    "ENERGY": "Energy",
    "METAL": "Metals",
    "DEFENCE": "Defence",
    "CEMENT": "Cement",
    "REALTY": "Realty",
    "PSU": "PSU",
    "RAILWAY": "Railways",
    "INFRA": "Infrastructure",
}

_SECTOR_WORDS: tuple[tuple[str, str], ...] = (
    ("defence", "DEFENCE"), ("defense", "DEFENCE"),
    ("pharma", "PHARMA"), ("banking", "BANKING"), ("bank stocks", "BANKING"),
    ("it stocks", "IT"), ("it sector", "IT"),
    ("auto", "AUTO"), ("fmcg", "FMCG"),
    ("energy", "ENERGY"), ("oil", "ENERGY"), ("power", "ENERGY"),
    ("metal", "METAL"), ("steel", "METAL"),
    ("cement", "CEMENT"), ("realty", "REALTY"), ("real estate", "REALTY"),
    ("railway", "RAILWAY"), ("rail", "RAILWAY"),
    ("infra", "INFRA"), ("psu", "PSU"),
)


def detect_sector(query: str) -> str | None:
    q = (query or "").lower()
    for word, sector in _SECTOR_WORDS:
        if re.search(r"\b" + re.escape(word) + r"\b", q):
            return sector
    return None


def _leg(symbol: str) -> dict[str, Any] | None:
    try:
        from .analysis_math import build_p0_analysis_pack

        p = build_p0_analysis_pack(symbol) or {}
        if not p.get("ok"):
            return None
        val = p.get("valuation_math") or {}
        st = p.get("supertrend") or {}
        return {
            "symbol": symbol,
            "price": p.get("price"),
            "rsi": p.get("wilder_rsi_14"),
            "trend": st.get("direction"),
            "pe": val.get("pe"),
        }
    except Exception:
        return None


def build_sector_screen(query: str) -> str | None:
    """Render a sector screen from ISM's own universe and quant pack."""
    sector = detect_sector(query)
    if not sector:
        return None
    names = SECTOR_UNIVERSE.get(sector) or ()
    if not names:
        return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        legs = [x for x in pool.map(_leg, names[:6]) if x]

    label = SECTOR_LABEL.get(sector, sector.title())
    if not legs:
        # No live legs — still give the primer so the answer is not a refusal.
        return (
            f"**{label} sector (educational)**\n\n"
            f"I could not price the {label.lower()} universe right now, so no live table is shown.\n"
            "Ask for a specific name (e.g. `Technical analysis of SUNPHARMA`) once quotes are live."
        )

    priced = [x for x in legs if x.get("price") is not None]
    priced.sort(key=lambda x: x.get("rsi") if x.get("rsi") is not None else -1, reverse=True)

    parts = [f"**{label} sector screen (educational)**", ""]
    parts.append("| Stock | Price | Wilder RSI | Supertrend | P/E |")
    parts.append("| --- | --- | --- | --- | --- |")
    for x in priced[:6]:
        rsi = x.get("rsi")
        rsi_txt = f"{rsi:.1f}" if isinstance(rsi, (int, float)) else "n/a"
        pe = x.get("pe")
        pe_txt = f"{pe:.1f}" if isinstance(pe, (int, float)) else "n/a"
        parts.append(
            f"| {x['symbol']} | {x['price']:.2f} | {rsi_txt} | {x.get('trend') or 'n/a'} | {pe_txt} |"
        )
    parts.append("")
    parts.append(
        "Ranked by Wilder RSI (highest first). RSI measures momentum, not quality — "
        "a high reading means the move already happened, and the measured forward-return "
        "profile in this band is weaker, not stronger."
    )
    parts.append("")
    parts.append("_Educational sector scan — not a recommendation. Not SEBI RA advice._")
    return "\n".join(parts)


_SMALL_TALK: tuple[tuple[str, str], ...] = (
    (r"^(hi|hello|hey|yo|namaste|good (morning|afternoon|evening)|hii+)\b",
     "Hi! I am BYSEL AI. Ask me about a stock's price, technicals, valuation, or a paper trade plan."),
    (r"\b(thanks|thank you|thx|ty)\b", "You are welcome. Ask me anything else about Indian markets."),
    (r"\b(bye|goodbye|see you|exit)\b", "Goodbye. Validate with live NSE/BSE data before any decision."),
    (r"\b(how are you|how'?s it going)\b", "Ready to help with Indian market questions. What are you looking at?"),
    (r"^(ok|okay|cool|nice|great|good)\s*$", "Anything else you want to check on the market?"),
)


def build_small_talk_response(query: str) -> str | None:
    """Deterministic greeting/thanks/bye replies so ISM never refuses chit-chat."""
    q = (query or "").strip().lower()
    if not q:
        return None
    for pattern, reply in _SMALL_TALK:
        if re.search(pattern, q):
            return reply
    return None
