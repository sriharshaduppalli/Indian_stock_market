"""Native ISM Order Snapshot & Order-Book X-Ray Engine (`indian_stock_llm.order_xray`).

100% self-contained inside the Indian Stock LLM (ISM) with ZERO external LLM calls
(no Gemini, no Groq, no third-party neural APIs).

Pipeline:
1. Image Preprocessing (PIL): Auto-detects dark-mode vs light-mode trading screenshots
   (Zerodha Kite Dark, Groww Dark, Upstox, BYSEL Dark), normalizes contrast, and upscales
   small fonts for deterministic OCR.
2. Local OCR Engine: Uses Tesseract (`pytesseract` / `tesseract` CLI on Linux/Cloud Run)
   or Windows built-in `Windows.Media.Ocr` on Windows.
3. Multi-Format Indian Broker Card Parser + ISM `symbol_linker`:
   Parses single-line order text and multi-line broker cards (Zerodha Kite, Groww,
   Upstox, Angel One, ICICI Direct, Contract Slips, and BYSEL paper/trigger orders).
4. ISM P0 Quant Pack + Signal Engine (`analysis_math.build_p0_analysis_pack`):
   Evaluates each order against live NSE/BSE price, Wilder RSI(14), Wilder ATR(14),
   Supertrend(10,3), Weinstein 50/200 DMA Stage, Central Pivot Range (CPR), and
   9-Point Company Performance Scorecard.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Sequence

from .analysis_math import build_p0_analysis_pack
from .symbol_linker import link_symbols

logger = logging.getLogger(__name__)

_ORDER_QUERY_RE = re.compile(
    r"\b(review my (?:paper )?orders?|analyze my (?:paper )?orders?|"
    r"check my (?:paper )?orders?|order snapshot|orders? screenshot|"
    r"holdings? screenshot|uploaded order|my order book|"
    r"suggestions? (?:on|for) my orders?|"
    r"check my holdings|review my holdings|my holdings)\b",
    re.I,
)

_BROKER_COMPANY_ALIASES: dict[str, str] = {
    "reliance industries": "RELIANCE",
    "reliance": "RELIANCE",
    "tata consultancy services": "TCS",
    "tata consultancy": "TCS",
    "infosys": "INFY",
    "hdfc bank": "HDFCBANK",
    "icici bank": "ICICIBANK",
    "state bank of india": "SBIN",
    "sbi": "SBIN",
    "bharti airtel": "BHARTIARTL",
    "airtel": "BHARTIARTL",
    "larsen & toubro": "LT",
    "larsen and toubro": "LT",
    "bajaj finance": "BAJFINANCE",
    "bajaj finserv": "BAJAJFINSV",
    "kotak mahindra bank": "KOTAKBANK",
    "kotak bank": "KOTAKBANK",
    "axis bank": "AXISBANK",
    "hindustan unilever": "HINDUNILVR",
    "maruti suzuki": "MARUTI",
    "sun pharma": "SUNPHARMA",
    "sun pharmaceutical": "SUNPHARMA",
    "titan company": "TITAN",
    "tata motors passenger": "TMPV",
    "tata motors": "TMPV",
    "tata steel": "TATASTEEL",
    "ntpc": "NTPC",
    "power grid": "POWERGRID",
    "ongc": "ONGC",
    "coal india": "COALINDIA",
    "wipro": "WIPRO",
    "hcl technologies": "HCLTECH",
    "hcl tech": "HCLTECH",
    "asian paints": "ASIANPAINT",
    "ultratech cement": "ULTRACEMCO",
    "mahindra & mahindra": "M&M",
    "adani enterprises": "ADANIENT",
    "adani ports": "ADANIPORTS",
    "eternal": "ETERNAL",
    "zomato": "ETERNAL",
    "irctc": "IRCTC",
    "jio financial": "JIOFIN",
    "trent": "TRENT",
    "avenue supermarts": "DMART",
    "dmart": "DMART",
    "hindalco": "HINDALCO",
    "jsw steel": "JSWSTEEL",
    "cipla": "CIPLA",
    "dr reddy": "DRREDDY",
    "apollo hospitals": "APOLLOHOSP",
    "itc": "ITC",
    "acc": "ACC",
    "coal india": "COALINDIA",
}

_NOISE_TOKENS = {
    "BUY", "SELL", "LONG", "SHORT", "NSE", "BSE", "CNC", "MIS", "NRML", "MTF",
    "LIMIT", "MARKET", "SL", "SLM", "GTT", "OPEN", "EXECUTED", "COMPLETE",
    "COMPLETED", "PENDING", "REJECTED", "CANCELLED", "HOLDING", "HOLDINGS",
    "DELIVERY", "INTRADAY", "REGULAR", "AMO", "COVER", "BO", "CO", "QTY",
    "QUANTITY", "SHARES", "SHARE", "PRICE", "ORDER", "ORDERS", "AVG", "LTP",
    "LTQ", "TRIG", "TRIGGER", "STATUS", "TYPE", "EXCHANGE", "PRODUCT",
    "VALIDITY", "DAY", "IOC", "TOTAL", "VALUE", "PLACED", "SUCCESSFULLY",
    "BOOK", "PORTFOLIO", "BID", "OFFER", "OFFERS", "HIGH", "LOW", "CLOSE",
    "VOLUME", "INVESTED", "CURRENT", "POSITIONS", "EQUITY", "FAMILY",
    "ANALYTICS", "EVENT", "NIFTY", "BANK", "NIFTYBANK",
}

_TEXT_ORDER_PATTERNS = (
    re.compile(
        r"\b(?P<side>BUY|SELL|LONG|SHORT)\s+(?P<qty>\d+)\s+(?:shares?\s+of\s+)?"
        r"(?P<symbol>[A-Z][A-Z0-9.&-]{1,11})\s*(?:@|at|price|for|around)?\s*(?:₹|Rs\.?|INR)?\s*(?P<price>\d[\d,]*(?:\.\d+)?)",
        re.I,
    ),
    re.compile(
        r"\b(?P<symbol>[A-Z][A-Z0-9.&-]{1,11})\s+(?P<side>BUY|SELL|LONG|SHORT)\s+"
        r"(?:qty\s*)?(?P<qty>\d+)\s*(?:qty|shares?)?\s*(?:@|at|price|trigger|limit)?\s*(?:₹|Rs\.?|INR)?\s*(?P<price>\d[\d,]*(?:\.\d+)?)",
        re.I,
    ),
    re.compile(
        r"\b(?P<side>BUY|SELL)\s+(?P<symbol>[A-Z][A-Z0-9.&-]{1,11})\s+"
        r"(?:qty\s*)?(?P<qty>\d+)\s*(?:qty|shares?)?\s*(?:@|at|price|trigger|limit)?\s*(?:₹|Rs\.?|INR)?\s*(?P<price>\d[\d,]*(?:\.\d+)?)",
        re.I,
    ),
)


def is_order_xray_request(
    query: str,
    order_snapshot_base64: str | None = None,
    order_rows: Sequence[Mapping[str, Any]] | None = None,
    order_snapshot_bytes: bytes | None = None,
) -> bool:
    if order_snapshot_base64 and len(order_snapshot_base64.strip()) > 32:
        return True
    if order_snapshot_bytes and len(order_snapshot_bytes) > 64:
        return True
    if order_rows and len(order_rows) > 0:
        return True
    if _ORDER_QUERY_RE.search(query or ""):
        return True
    if parse_orders_from_text(query or ""):
        return True
    return False


def _clean_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        cleaned = re.sub(r"[^\d.]", "", str(val).replace(",", ""))
        if not cleaned:
            return None
        f = float(cleaned)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def _clean_int(val: Any) -> int:
    if val is None or val == "":
        return 1
    try:
        cleaned = str(val).replace(",", "").strip()
        return max(1, int(float(cleaned)))
    except (TypeError, ValueError):
        return 1


def _normalize_symbol(raw_sym: str) -> str | None:
    s = (raw_sym or "").strip().upper()
    if not s or s in _NOISE_TOKENS:
        return None
    low = s.lower()
    if low in _BROKER_COMPANY_ALIASES:
        return _BROKER_COMPANY_ALIASES[low]
    try:
        from .query_contract import _SKIP_TICKERS

        if s in _SKIP_TICKERS:
            return None
    except Exception:
        pass
    try:
        from app.market_data import normalize_listed_symbol

        s = normalize_listed_symbol(s)
    except Exception:
        if s == "TATAMOTORS":
            s = "TMPV"
    try:
        from app.stock_enricher import _is_catalog_symbol

        if not _is_catalog_symbol(s):
            return None
    except Exception:
        pass
    return s


def _find_symbol_in_line(line: str) -> str | None:
    """Detect an NSE/BSE ticker or known Indian company name in a single OCR line using ISM's symbol linker."""
    low = line.lower()
    for alias, ticker in sorted(_BROKER_COMPANY_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(alias)}\b", low):
            return ticker
    # Use ISM's native symbol_linker
    try:
        linked = link_symbols(line)
        for cand in linked:
            if cand not in _NOISE_TOKENS:
                norm = _normalize_symbol(cand)
                if norm:
                    return norm
    except Exception:
        pass
    for tok in re.findall(r"\b[A-Z][A-Z0-9&-]{1,11}\b", line.upper()):
        if tok in _NOISE_TOKENS:
            continue
        norm = _normalize_symbol(tok)
        if norm:
            return norm
    return None


def _parse_multiline_broker_orders(text: str) -> list[dict[str, Any]]:
    """Parse multi-line OCR text from Zerodha Kite, Groww, Upstox, Angel One, or BYSEL screenshots."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        return []

    sym_hits: list[tuple[int, str]] = []
    for idx, ln in enumerate(lines):
        s = _find_symbol_in_line(ln)
        if s:
            sym_hits.append((idx, s))

    if not sym_hits:
        return []

    orders: list[dict[str, Any]] = []
    seen: set[tuple[str, str, float]] = set()

    for pos, (line_idx, sym) in enumerate(sym_hits):
        prev_sym_idx = sym_hits[pos - 1][0] if pos > 0 else -1
        next_sym_idx = sym_hits[pos + 1][0] if (pos + 1) < len(sym_hits) else len(lines)

        start_idx = line_idx
        if line_idx - 1 > prev_sym_idx:
            prev_line = lines[line_idx - 1]
            if re.search(r"\b(BUY|SELL)\b", prev_line, re.I) and not re.search(
                r"\b(order\s*price|trigger|avg\.?\s*price)\b", prev_line, re.I
            ):
                start_idx = line_idx - 1

        end_idx = min(next_sym_idx, line_idx + 6)
        if end_idx == next_sym_idx and end_idx - 1 > line_idx:
            maybe_next_hdr = lines[end_idx - 1]
            if re.search(r"\b(BUY|SELL)\b.*\b\d+\s*/\s*\d+\b", maybe_next_hdr, re.I):
                end_idx -= 1

        card_lines = lines[start_idx:end_idx]
        block = " | ".join(card_lines)
        sym_line = lines[line_idx]

        side_m = re.search(r"\b(BUY|SELL|LONG|SHORT)\b", block, re.I)
        if not side_m:
            continue
        side_raw = side_m.group(1).upper()
        side = "SELL" if side_raw in {"SELL", "SHORT"} else "BUY"

        qty = 1
        qty_m = (
            re.search(r"\b(\d+)\s*/\s*(\d+)\b", block)
            or re.search(r"\b(?:qty|quantity)\s*[:=-]?\s*(\d+)\b", block, re.I)
            or re.search(r"\b(\d+)\s*(?:qty|shares?)\b", block, re.I)
        )
        if qty_m:
            qty = _clean_int(qty_m.group(2) if qty_m.lastindex and qty_m.lastindex >= 2 else qty_m.group(1))

        price: float | None = None
        labeled_px = re.search(
            r"\b(?:order\s*price|avg\.?\s*price|avg\.?|limit\s*price|limit|trigger\s*price|trigger|trig\.?|price|@)\s*[:=-]?\s*(?:₹|Rs\.?|INR)?\s*(\d[\d,]*(?:\.\d+)?)",
            block,
            re.I,
        )
        if labeled_px:
            price = _clean_float(labeled_px.group(1))

        if price is None:
            sym_line_clean = re.sub(
                r"\bLTP\s*[:=-]?\s*(?:₹|Rs\.?)?\s*\d[\d,]*(?:\.\d+)?", "", sym_line, flags=re.I
            )
            sym_line_clean = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", "", sym_line_clean)
            px_candidates = re.findall(r"(?:₹|Rs\.?)?\s*(\d[\d,]*\.\d{1,2}|\d{3,6})\b", sym_line_clean)
            if px_candidates:
                price = _clean_float(px_candidates[-1])

        if price is None:
            ltp_m = re.search(r"\bLTP\s*[:=-]?\s*(?:₹|Rs\.?)?\s*(\d[\d,]*(?:\.\d+)?)", block, re.I)
            if ltp_m:
                price = _clean_float(ltp_m.group(1))

        if price is None:
            continue

        status_m = re.search(r"\b(OPEN|PENDING|EXECUTED|COMPLETE|COMPLETED|TRIGGER)\b", block, re.I)
        status = status_m.group(1).upper() if status_m else "OPEN"
        if status in {"COMPLETE", "COMPLETED"}:
            status = "EXECUTED"

        otype_m = re.search(r"\b(LIMIT|MARKET|SL-M|SL|GTT|TRIGGER)\b", block, re.I)
        order_type = otype_m.group(1).upper() if otype_m else "LIMIT"

        key = (sym, side, round(price, 2))
        if key not in seen:
            seen.add(key)
            orders.append(
                {
                    "symbol": sym,
                    "side": side,
                    "qty": qty,
                    "order_price": price,
                    "order_type": order_type,
                    "status": status,
                    "source": "ism_snapshot_ocr",
                }
            )

    return orders


def parse_orders_from_text(text: str) -> list[dict[str, Any]]:
    """Extract order rows from single-line natural language OR multi-line broker OCR text."""
    if not text:
        return []
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, float]] = set()
    for pat in _TEXT_ORDER_PATTERNS:
        for m in pat.finditer(text):
            sym = _normalize_symbol(m.group("symbol"))
            if not sym:
                continue
            side_raw = m.group("side").upper()
            side = "SELL" if side_raw in {"SELL", "SHORT"} else "BUY"
            qty = _clean_int(m.group("qty"))
            price = _clean_float(m.group("price"))
            if price is None:
                continue
            key = (sym, side, round(price, 2))
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "symbol": sym,
                    "side": side,
                    "qty": qty,
                    "order_price": price,
                    "order_type": "LIMIT",
                    "status": "OPEN",
                    "source": "text",
                }
            )

    for card_row in _parse_multiline_broker_orders(text):
        key = (card_row["symbol"], card_row["side"], round(float(card_row["order_price"]), 2))
        if key not in seen:
            seen.add(key)
            rows.append(card_row)

    return rows[:6]


def normalize_order_rows(raw_rows: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize structured order/holding rows from Android client or DB."""
    if not raw_rows:
        return []
    out: list[dict[str, Any]] = []
    for r in raw_rows:
        if not isinstance(r, Mapping):
            continue
        raw_sym = str(r.get("symbol") or r.get("ticker") or "").strip()
        sym = _normalize_symbol(raw_sym) or _find_symbol_in_line(raw_sym)
        if not sym:
            continue
        side_raw = str(r.get("side") or r.get("type") or "BUY").strip().upper()
        side = "SELL" if side_raw in {"SELL", "SHORT", "SL-SELL"} else "BUY"
        qty = _clean_int(r.get("qty") or r.get("quantity") or 1)
        price = _clean_float(
            r.get("order_price")
            or r.get("trigger_price")
            or r.get("triggerPrice")
            or r.get("avg_price")
            or r.get("avgPrice")
            or r.get("price")
            or r.get("last")
        )
        status = str(r.get("status") or "OPEN").strip().upper()
        order_type = str(r.get("order_type") or r.get("orderType") or "PAPER").strip().upper()
        out.append(
            {
                "symbol": sym,
                "side": side,
                "qty": qty,
                "order_price": price,
                "order_type": order_type,
                "status": status,
                "source": str(r.get("source") or "paper_book"),
            }
        )
    return out[:6]


def _preprocess_screenshot_for_ocr(img_bytes: bytes) -> bytes:
    """Enhance dark-mode or low-contrast mobile screenshots into high-contrast dark-on-light PNG for OCR."""
    try:
        from PIL import Image, ImageOps, ImageStat

        with Image.open(io.BytesIO(img_bytes)) as im:
            gray = im.convert("L")
            mean_lum = ImageStat.Stat(gray).mean[0]
            # Auto-invert dark-mode screenshots (e.g., Zerodha Dark, Groww Dark, BYSEL Dark)
            if mean_lum < 115:
                gray = ImageOps.invert(gray)
            gray = ImageOps.autocontrast(gray, cutoff=1)
            # Upscale narrow mobile crops for sharper glyph recognition
            if gray.width < 900:
                scale = 2
                gray = gray.resize((gray.width * scale, gray.height * scale), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            gray.save(out, format="PNG")
            return out.getvalue()
    except Exception:
        return img_bytes


def extract_text_from_image_bytes(img_bytes: bytes) -> str:
    """Extract raw text from image bytes using local OCR only (no external cloud LLM)."""
    if not img_bytes or len(img_bytes) < 64:
        return ""

    prepped_bytes = _preprocess_screenshot_for_ocr(img_bytes)

    # 1. Try pytesseract if available (Linux Cloud Run / Docker)
    try:
        from PIL import Image
        import pytesseract  # type: ignore

        with Image.open(io.BytesIO(prepped_bytes)) as im:
            txt = pytesseract.image_to_string(im, config="--psm 6")
            if txt and txt.strip():
                return txt.strip()
    except Exception:
        pass

    # 2. Try tesseract CLI or Windows WinRT OCR
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(prepped_bytes)
            tmp_path = tf.name

        try:
            proc = subprocess.run(
                ["tesseract", tmp_path, "stdout", "--psm", "6"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass

        if sys.platform == "win32":
            ps_script = (
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]; "
                "$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]; "
                "$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]; "
                "function Await($op, [Type]$t) { "
                "  $m = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethod })[0].MakeGenericMethod($t); "
                "  $task = $m.Invoke($null, @($op)); $task.Wait(); return $task.Result "
                "} "
                f"$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{tmp_path}')) ([Windows.Storage.StorageFile]); "
                "$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream]); "
                "$dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder]); "
                "$bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); "
                "$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); "
                "$res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult]); "
                "foreach ($line in $res.Lines) { Write-Output $line.Text }; "
                "$stream.Dispose()"
            )
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
    except Exception as exc:
        logger.debug("ISM local OCR skipped: %s", exc)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    return ""


def _decode_image_b64(image_b64: str) -> bytes | None:
    if not image_b64:
        return None
    cleaned = image_b64.strip()
    if "," in cleaned and cleaned.lower().startswith("data:image"):
        cleaned = cleaned.split(",", 1)[1].strip()
    try:
        img_bytes = base64.b64decode(cleaned, validate=False)
    except Exception:
        return None
    return img_bytes if len(img_bytes) >= 64 else None


def extract_orders_from_image_base64(image_b64: str) -> list[dict[str, Any]]:
    """Extract NSE/BSE order rows from a Base64 screenshot using ISM's local OCR + broker parser only."""
    img_bytes = _decode_image_b64(image_b64)
    if not img_bytes:
        return []
    ocr_text = extract_text_from_image_bytes(img_bytes)
    return parse_orders_from_text(ocr_text) if ocr_text else []


def _analyze_single_order(order: dict[str, Any]) -> dict[str, Any]:
    """Run ISM P0 quant pack against one user order row."""
    sym = str(order.get("symbol") or "").upper()
    side = str(order.get("side") or "BUY").upper()
    qty = _clean_int(order.get("qty") or 1)
    order_px = _clean_float(order.get("order_price"))
    status = str(order.get("status") or "OPEN").upper()
    order_type = str(order.get("order_type") or "PAPER").upper()

    pack: dict[str, Any] = {}
    try:
        pack = build_p0_analysis_pack(sym) or {}
    except Exception as exc:
        logger.debug("ISM P0 pack failed for %s: %s", sym, exc)

    live_px = _clean_float(pack.get("price"))
    if live_px is None:
        try:
            from app.stock_enricher import _fetch_yfinance

            enriched = _fetch_yfinance(sym) or {}
            live_px = _clean_float(enriched.get("current_price"))
        except Exception:
            live_px = None

    ref_px = order_px or live_px
    atr_val = _clean_float(pack.get("atr_14"))
    rsi = _clean_float(pack.get("wilder_rsi_14"))
    st_dir = str((pack.get("supertrend") or {}).get("direction") or "n/a")
    t_stage = pack.get("trend_stage") if isinstance(pack.get("trend_stage"), dict) else {}
    comp_perf = pack.get("company_performance") if isinstance(pack.get("company_performance"), dict) else {}
    cpr = pack.get("cpr") if isinstance(pack.get("cpr"), dict) else {}
    pivots = pack.get("pivots_classic") if isinstance(pack.get("pivots_classic"), dict) else {}
    s1 = _clean_float(pivots.get("S1"))
    r1 = _clean_float(pivots.get("R1"))
    r2 = _clean_float(pivots.get("R2"))
    s2 = _clean_float(pivots.get("S2"))

    stop_px = None
    t1_px = None
    t2_px = None
    rr = None
    if ref_px and ref_px > 0:
        if side == "BUY":
            if atr_val and atr_val > 0:
                stop_px = round(ref_px - 1.5 * atr_val, 2)
                if s1 and s1 < ref_px and (ref_px - s1) <= 2.2 * atr_val:
                    stop_px = round(min(stop_px, s1 - 0.25 * atr_val), 2)
            elif s1 and s1 < ref_px:
                stop_px = round(s1 * 0.985, 2)
            risk_per_share = (ref_px - stop_px) if (stop_px and stop_px < ref_px) else None
            if risk_per_share and risk_per_share > 0:
                min_t1 = ref_px + 1.5 * risk_per_share
                if r1 and r1 >= min_t1:
                    t1_px = round(r1, 2)
                elif r2 and r2 >= min_t1:
                    t1_px = round(r2, 2)
                else:
                    t1_px = round(ref_px + 1.8 * risk_per_share, 2)
                t2_px = round(max(r2 or 0.0, t1_px + risk_per_share), 2)
                rr = round((t1_px - ref_px) / risk_per_share, 2)
        else:
            if atr_val and atr_val > 0:
                stop_px = round(ref_px + 1.5 * atr_val, 2)
            elif r1 and r1 > ref_px:
                stop_px = round(r1 * 1.015, 2)
            risk_per_share = (stop_px - ref_px) if (stop_px and stop_px > ref_px) else None
            if risk_per_share and risk_per_share > 0:
                min_t1 = ref_px - 1.5 * risk_per_share
                if s1 and s1 <= min_t1:
                    t1_px = round(s1, 2)
                elif s2 and s2 <= min_t1:
                    t1_px = round(s2, 2)
                else:
                    t1_px = round(max(0.05, ref_px - 1.8 * risk_per_share), 2)
                rr = round((ref_px - t1_px) / risk_per_share, 2)

    verdict = "ALIGNED"
    suggestion = "Hold discipline: place your invalidation stop before the next session swing."
    if side == "BUY":
        if rsi is not None and rsi >= 70:
            verdict = "CHASE RISK (OVERBOUGHT)"
            pullback_lvl = s1 or _clean_float(t_stage.get("ema_20")) or (ref_px * 0.98 if ref_px else None)
            pb_txt = f"₹{pullback_lvl:,.2f}" if pullback_lvl else "nearest support"
            suggestion = (
                f"Wilder RSI is stretched at {rsi:.1f}. Avoid chasing breakouts at full size; "
                f"consider staging a limit near {pb_txt} or trailing a tight stop at ₹{stop_px:,.2f}."
                if stop_px
                else f"Wilder RSI is stretched at {rsi:.1f} — prefer a pullback toward {pb_txt}."
            )
        elif order_px and live_px and order_px > live_px * 1.02:
            verdict = "ABOVE-MARKET ENTRY"
            suggestion = (
                f"Your order price ₹{order_px:,.2f} is {((order_px - live_px) / live_px * 100):.1f}% above live spot ₹{live_px:,.2f}. "
                + (
                    f"If this is an open limit buy, lower it toward ₹{live_px:,.2f} or S1 ₹{s1:,.2f}; if already executed, trail stop at ₹{stop_px:,.2f}."
                    if (s1 and stop_px)
                    else "Avoid paying above live spot unless it is an intentional breakout stop-buy."
                )
            )
        elif st_dir == "bearish" and t_stage.get("dma_regime") == "death_cross_bearish":
            verdict = "COUNTER-TREND BUY"
            suggestion = (
                "Both Supertrend(10,3) and 50/200 DMA structure are bearish (Stage 4). "
                "Treat this as a tactical bounce only and keep a hard stop."
            )
        elif order_px and live_px and order_px < live_px * 0.985:
            verdict = "PATIENT LIMIT BID"
            suggestion = (
                f"Your limit price ₹{order_px:,.2f} sits {((live_px - order_px) / live_px * 100):.1f}% below spot ₹{live_px:,.2f} — "
                "good patience near value/support."
            )
        elif st_dir == "bullish":
            verdict = "TREND-ALIGNED"
            suggestion = (
                f"Supertrend is bullish ({t_stage.get('weinstein_stage') or 'uptrend'}). "
                + (
                    f"Keep invalidation at ₹{stop_px:,.2f} and scale out near T1 ₹{t1_px:,.2f} (R:R 1:{rr:.1f})."
                    if (stop_px and t1_px and rr)
                    else "Trail stop below recent swing support."
                )
            )
    else:
        if order_type == "HOLDING" or status == "HOLDING":
            verdict = "POSITION REVIEW"
        elif st_dir == "bullish" and (rsi is None or rsi < 68):
            verdict = "EARLY EXIT / COUNTER-TREND SHORT"
            suggestion = (
                "Tape momentum is still bullish (Supertrend up). If booking profit, consider trailing stop "
                "to CPR/EMA20 rather than exiting the full lot early."
            )
        else:
            verdict = "DEFENSIVE / PROFIT-BOOKING"
            suggestion = "Momentum is cooling; locking gains or hedging near resistance is disciplined."

    rupee_risk = round(qty * abs(ref_px - stop_px), 2) if (ref_px and stop_px) else None

    return {
        "symbol": sym,
        "side": side,
        "qty": qty,
        "order_price": order_px,
        "live_price": live_px,
        "order_type": order_type,
        "status": status,
        "rsi": rsi,
        "supertrend": st_dir,
        "weinstein_stage": t_stage.get("weinstein_stage"),
        "dma_regime": t_stage.get("dma_regime"),
        "cpr_tc": _clean_float(cpr.get("TC")),
        "cpr_bc": _clean_float(cpr.get("BC")),
        "narrow_cpr": bool(t_stage.get("narrow_cpr_breakout_alert")),
        "company_grade": comp_perf.get("grade"),
        "quality_score": comp_perf.get("quality_score"),
        "quality_checks": comp_perf.get("quality_checks"),
        "stop_px": stop_px,
        "t1_px": t1_px,
        "t2_px": t2_px,
        "rr": rr,
        "rupee_risk": rupee_risk,
        "verdict": verdict,
        "suggestion": suggestion,
    }


# ---------------------------------------------------------------------------
# Non-order snapshots: Zerodha-style Market Depth and Holdings screenshots.
# ---------------------------------------------------------------------------

_OCR_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "S": "5", "s": "5", "I": "1", "l": "1", "B": "8"})

_STAT_LABELS: dict[str, str] = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "prev_close",
    "prev. close": "prev_close",
    "prev close": "prev_close",
    "volume": "volume",
    "avg. price": "vwap",
    "avg price": "vwap",
    "avg.": "vwap",
    "ltq": "ltq",
}

_NUM_TOKEN_RE = re.compile(r"^-?(?:\d{1,3}(?:[.,]\d{2,3})+|\d+)(?:[.,]\d{1,2})?$")


def _parse_indian_number(raw: str) -> float | None:
    """Parse Indian-format numbers with lakh/crore grouping: '3,06.912.50' -> 306912.50."""
    if raw is None:
        return None
    s = str(raw).strip()
    s = s.replace("₹", "").replace("Rs.", "").replace(",", "").replace(" ", "")
    neg = s.startswith("-")
    s = s.lstrip("-+")
    if not re.fullmatch(r"[0-9][0-9.,]*", s or ""):
        return None
    parts = [p for p in re.split(r"[.,]", s) if p != ""]
    if not parts:
        return None
    if len(parts) > 1 and len(parts[-1]) == 2:
        value = float("".join(parts[:-1]) + "." + parts[-1])
    else:
        try:
            value = float("".join(parts))
        except ValueError:
            return None
    if value <= 0:
        return None
    return -value if neg else value


def _token_number(line: str) -> float | None:
    s = line.strip().replace("₹", "").replace(",", "")
    if not re.fullmatch(r"\d+(?:\.\d{1,2})?", s):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _is_int_token(line: str) -> bool:
    return bool(re.fullmatch(r"\d{1,3}(?:,\d{2,3})*|\d+", line.strip()))


def _is_decimal_token(line: str) -> bool:
    return bool(re.fullmatch(r"\d{1,3}(?:,\d{3})*\.\d{1,2}|\d+\.\d{1,2}", line.strip()))


def parse_market_depth_from_text(text: str) -> dict[str, Any] | None:
    """Parse a broker Market Depth (order book ladder) screen into a structured dict."""
    if not text:
        return None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 8:
        return None

    upper = [ln.upper().rstrip(".") for ln in lines]
    bid_idx = next((i for i, u in enumerate(upper) if u in {"BID", "BIDS", "BUY QTY"}), None)
    off_idx = next((i for i, u in enumerate(upper) if u in {"OFFER", "OFFERS", "ASK", "SELL QTY"}), None)
    if bid_idx is None or off_idx is None:
        return None

    def _price_run(start: int) -> list[float]:
        out: list[float] = []
        for ln in lines[start + 1 :]:
            if _is_decimal_token(ln):
                val = _parse_indian_number(ln)
                if val is not None:
                    out.append(val)
            elif _is_int_token(ln) and len(out) >= 5:
                break
            elif out:
                break
            if len(out) >= 5:
                break
        return out

    bid_prices = _price_run(bid_idx)
    offer_prices = _price_run(off_idx)
    if len(bid_prices) < 2 or len(offer_prices) < 2:
        return None

    consumed: set[int] = set()

    def _mark_price_run(start: int) -> None:
        count = 0
        for j in range(start + 1, len(lines)):
            if _is_decimal_token(lines[j]):
                consumed.add(j)
                count += 1
                if count >= 5:
                    break
            elif count:
                break

    _mark_price_run(bid_idx)
    _mark_price_run(off_idx)

    def _int_groups(label_set: set[str]) -> list[list[int]]:
        groups: list[list[int]] = []
        for i, u in enumerate(upper):
            if u in label_set:
                group: list[int] = []
                for j in range(i + 1, len(lines)):
                    if _is_int_token(lines[j]):
                        group.append(int(lines[j].replace(",", "")))
                        consumed.add(j)
                        if len(group) >= 5:
                            break
                    elif group:
                        break
                if group:
                    groups.append(group)
        return groups

    orders_groups = _int_groups({"ORDERS", "ORDER", "NO. OF ORDERS", "ORDERS "})
    qty_groups = _int_groups({"QTY", "QTY.", "QUANTITY", "QUANTITIES"})

    side_orders = orders_groups[0] if len(orders_groups) > 0 else []
    offer_orders = orders_groups[1] if len(orders_groups) > 1 else []
    bid_qtys = qty_groups[0] if len(qty_groups) > 0 else []
    offer_qtys = qty_groups[1] if len(qty_groups) > 1 else []

    bids: list[dict[str, Any]] = []
    offers: list[dict[str, Any]] = []
    for i, px in enumerate(bid_prices[:5]):
        bids.append(
            {
                "price": px,
                "orders": side_orders[i] if i < len(side_orders) else None,
                "qty": bid_qtys[i] if i < len(bid_qtys) else None,
            }
        )
    for i, px in enumerate(offer_prices[:5]):
        offers.append(
            {
                "price": px,
                "orders": offer_orders[i] if i < len(offer_orders) else None,
                "qty": offer_qtys[i] if i < len(offer_qtys) else None,
            }
        )

    # Day stats: pair label blocks with the unconsumed numeric run that follows them.
    stats: dict[str, float] = {}
    i = 0
    while i < len(lines):
        key = _STAT_LABELS.get(lines[i].lower().rstrip("."))
        if key is None:
            i += 1
            continue
        block: list[tuple[str, str]] = []
        while i < len(lines):
            label = _STAT_LABELS.get(lines[i].lower().rstrip("."))
            if label is None:
                break
            block.append((label, lines[i]))
            i += 1
        values: list[float] = []
        j = i
        while j < len(lines):
            if j in consumed:
                j += 1
                continue
            if _STAT_LABELS.get(lines[j].lower().rstrip(".")):
                break
            if upper[j] in {"OFFER", "OFFERS", "ASK", "BID", "BIDS"}:
                break
            val = _token_number(lines[j])
            if val is not None:
                values.append(val)
                consumed.add(j)
            elif values:
                break
            j += 1
        labels = [label for label, _ in block]
        if len(values) == len(labels):
            for label, val in zip(labels, values):
                stats[label] = val
        elif values:
            # A missing reading (e.g. Volume clipped from the capture) — skip the
            # large-magnitude label so LTQ-style small values stay attached to LTQ.
            ordered = [lb for lb in labels if lb != "volume"]
            for label, val in zip(ordered, values):
                stats[label] = val

    symbol = None
    for ln in lines[:6]:
        cand = _find_symbol_in_line(ln)
        if cand:
            symbol = cand
            break
    if symbol is None:
        for ln in lines:
            cand = _find_symbol_in_line(ln)
            if cand:
                symbol = cand
                break
    if symbol is None:
        return None

    return {
        "symbol": symbol,
        "bids": bids,
        "offers": offers,
        "stats": stats,
        "raw_text": text,
    }


def build_market_depth_answer(depth: dict[str, Any]) -> dict[str, Any]:
    """Analyze a parsed market depth ladder with ISM's P0 quant pack."""
    sym = str(depth.get("symbol") or "").upper()
    bids = depth.get("bids") or []
    offers = depth.get("offers") or []
    stats: dict[str, float] = depth.get("stats") or {}

    best_bid = bids[0] if bids else {}
    best_offer = offers[0] if offers else {}
    bid_px = _clean_float(best_bid.get("price"))
    off_px = _clean_float(best_offer.get("price"))
    spread = round(off_px - bid_px, 2) if (bid_px and off_px and off_px > bid_px) else None
    mid = round((bid_px + off_px) / 2, 2) if (bid_px and off_px) else None
    spread_pct = round(spread / mid * 100, 3) if (spread and mid) else None

    bid_qty_visible = sum(int(b.get("qty") or 0) for b in bids)
    offer_qty_visible = sum(int(o.get("qty") or 0) for o in offers)
    imbalance = (
        round(bid_qty_visible / (bid_qty_visible + offer_qty_visible) * 100, 1)
        if (bid_qty_visible + offer_qty_visible) > 0
        else None
    )

    heaviest_bid = max(bids, key=lambda b: int(b.get("qty") or 0), default=None)
    heaviest_offer = max(offers, key=lambda o: int(o.get("qty") or 0), default=None)

    pack: dict[str, Any] = {}
    try:
        pack = build_p0_analysis_pack(sym) or {}
    except Exception as exc:
        logger.debug("ISM P0 pack failed for depth %s: %s", sym, exc)

    live_px = _clean_float(pack.get("price")) or mid
    rsi = _clean_float(pack.get("wilder_rsi_14"))
    atr_val = _clean_float(pack.get("atr_14"))
    st_dir = str((pack.get("supertrend") or {}).get("direction") or "n/a")
    t_stage = pack.get("trend_stage") if isinstance(pack.get("trend_stage"), dict) else {}
    comp = pack.get("company_performance") if isinstance(pack.get("company_performance"), dict) else {}
    pivots = pack.get("pivots_classic") if isinstance(pack.get("pivots_classic"), dict) else {}
    cpr = pack.get("cpr") if isinstance(pack.get("cpr"), dict) else {}

    day_open = stats.get("open")
    day_high = stats.get("high")
    day_low = stats.get("low")
    prev_close = stats.get("prev_close")
    vwap = stats.get("vwap")
    volume = stats.get("volume")
    ltq = stats.get("ltq")

    parts: list[str] = [
        f"**Market Depth X-Ray · {sym}**",
        "",
        f"**Live ladder read from the screenshot:** Best bid ₹{bid_px:,.2f} · Best offer ₹{off_px:,.2f}"
        + (f" · Spread ₹{spread:,.2f} ({spread_pct:.2f}% of mid)" if (spread is not None and spread_pct is not None) else "")
        if (bid_px and off_px)
        else "**Live ladder read from the screenshot:** price ladder partially read.",
        "",
    ]

    if imbalance is not None:
        tilt = "buyers leaning" if imbalance >= 55 else ("sellers leaning" if imbalance <= 45 else "balanced")
        parts.append(
            f"• **Visible book imbalance:** {imbalance:.1f}% of the visible 5-level quantity sits on the bid "
            f"({bid_qty_visible:,} bid vs {offer_qty_visible:,} offer) — **{tilt}**."
        )
    if spread_pct is not None:
        tight = spread_pct <= 0.05
        parts.append(
            f"• **Execution cost:** a ₹{spread:,.2f} spread is **{'tight' if tight else 'wide'}** "
            f"({spread_pct:.2f}% of mid). "
            + ("Fills near the touch are cheap." if tight else "Market orders pay a visible slippage toll here.")
        )
    if heaviest_bid and heaviest_bid.get("qty"):
        parts.append(
            f"• **Resting demand:** the heaviest bid sits at ₹{float(heaviest_bid['price']):,.2f} "
            f"({int(heaviest_bid['qty']):,} qty)"
            + (
                f" across {int(heaviest_bid['orders'])} orders — near-term support shelf."
                if heaviest_bid.get("orders")
                else " — near-term support shelf."
            )
        )
    if heaviest_offer and heaviest_offer.get("qty"):
        parts.append(
            f"• **Resting supply:** the heaviest offer sits at ₹{float(heaviest_offer['price']):,.2f} "
            f"({int(heaviest_offer['qty']):,} qty)"
            + (
                f" across {int(heaviest_offer['orders'])} orders — overhead resistance."
                if heaviest_offer.get("orders")
                else " — overhead resistance."
            )
        )
    if day_open and day_low and day_high:
        range_txt = f"• **Session range (as captured):** open ₹{day_open:,.2f} · low ₹{day_low:,.2f} · high ₹{day_high:,.2f}"
        if prev_close and mid:
            chg = (mid - prev_close) / prev_close * 100
            range_txt += f" · mid ₹{mid:,.2f} vs previous close ₹{prev_close:,.2f} ({chg:+.2f}%)"
        parts.append(range_txt)
    elif prev_close and mid:
        parts.append(f"• **Previous close (as captured):** ₹{prev_close:,.2f} vs book mid ₹{mid:,.2f}")
    if vwap and mid:
        side = "above" if mid >= vwap else "below"
        parts.append(f"• **VWAP ₹{vwap:,.2f} (as captured):** the book mid is **{side}** the session's average traded price.")
    if volume:
        parts.append(f"• **Volume:** {int(volume):,} shares traded so far this session.")
    if ltq:
        parts.append(f"• **Last traded quantity (LTQ):** {int(ltq):,} — the most recent fill size.")

    parts.append("")
    parts.append("**ISM structure overlay (daily timeframe, live):**")
    tech: list[str] = []
    if live_px:
        tech.append(f"live ₹{live_px:,.2f}")
    if mid:
        tech.append(f"screenshot book mid ₹{mid:,.2f}")
    if rsi is not None:
        tech.append(f"Wilder RSI(14) {rsi:.1f}")
    if st_dir != "n/a":
        tech.append(f"Supertrend(10,3) {st_dir}")
    if t_stage.get("weinstein_stage"):
        stage_labels = {
            "stage_1_basing": "Stage 1 (Basing)",
            "stage_2_advancing": "Stage 2 (Advancing Uptrend)",
            "stage_3_topping": "Stage 3 (Distribution)",
            "stage_4_declining": "Stage 4 (Declining Downtrend)",
        }
        tech.append(stage_labels.get(str(t_stage["weinstein_stage"]), str(t_stage["weinstein_stage"])))
    if atr_val:
        tech.append(f"Wilder ATR(14) ₹{atr_val:,.2f}")
    if tech:
        parts.append("• " + " · ".join(tech))
    levels: list[str] = []
    if pivots.get("S1"):
        levels.append(f"S1 ₹{float(pivots['S1']):,.2f}")
    if pivots.get("R1"):
        levels.append(f"R1 ₹{float(pivots['R1']):,.2f}")
    if cpr.get("TC") and cpr.get("BC"):
        levels.append(f"CPR ₹{float(cpr['BC']):,.2f}–₹{float(cpr['TC']):,.2f}")
    if levels:
        parts.append("• **Pivot levels:** " + " · ".join(levels))

    if bid_px and off_px and day_high and day_low and live_px:
        if off_px >= day_high * 0.999:
            parts.append("• **Where the book sits:** the offer stack is pressing the session high — buyers are paying up into resistance.")
        elif bid_px <= day_low * 1.001:
            parts.append("• **Where the book sits:** the bid stack is holding the session low — sellers are hitting into support.")
        else:
            pos = (mid - day_low) / (day_high - day_low) * 100 if day_high > day_low else None
            if pos is not None:
                parts.append(f"• **Where the book sits:** mid price is {pos:.0f}% up the session's low-to-high range.")

    parts.append("")
    parts.append(
        "**How to use this (educational):** depth shows *resting* orders, not intent — large bids can be pulled "
        "the moment price approaches. Treat the heaviest bid as a short-term support reference and the heaviest "
        "offer as a short-term resistance reference, then confirm with your own stop and position size."
    )
    parts.append("")
    parts.append("_Educational market-structure analysis — not a SEBI RA recommendation._")

    symbol_arg = sym if sym else None
    follow = []
    if sym:
        follow = [
            f"Technical analysis of {sym}",
            f"Support and resistance for {sym}",
            f"Is {sym} overvalued?",
            "What is bid-ask spread?",
            "How do I read market depth?",
        ]

    return {
        "answer": "\n".join(parts),
        "source": "indian-stock-llm",
        "confidence": 0.92,
        "symbol": symbol_arg,
        "suggestions": follow[:6],
        "snapshot_type": "market_depth",
    }


def parse_holdings_from_text(text: str) -> list[dict[str, Any]]:
    """Parse a broker Holdings / Positions screenshot into rows of symbol, qty, avg price."""
    if not text:
        return []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    _QTY_AVG_RE = re.compile(
        r"(?:qty|oty|0ty|quantity)\s*[.:]?\s*([0-9OoIlSs]+)\s*[\s\S]{0,12}?"
        r"(?:avg|avq)[.,:]?\s*([\d.,]+)",
        re.I,
    )
    _PAIR_RE = re.compile(r"^(\d{2,7})\s*[^\d\s]{1,3}\s*(\d{1,7}(?:\.\d{1,2})?)$")
    _QTY_ONLY_RE = re.compile(r"(?:qty|oty|0ty)\s*[.:]?\s*([0-9OoIlSs]+)", re.I)
    _AVG_ONLY_RE = re.compile(r"(?:avg|avq)[.,:]?\s*([\d.,]+)", re.I)

    seen_final: set[str] = set()
    pending_qty: int | None = None
    pending_avg: float | None = None
    captured_ltps: list[float] = []
    # Every captured row keeps its slot (even when the symbol is unreadable, e.g. a
    # bond ISIN) so the LTP column stays index-aligned with the holdings.
    slots: list[dict[str, Any]] = []

    _LTP_LABEL_RE = re.compile(r"(?:ltp|lip|i\tp|l\s?tp)\s*[.:]?\s*([\d.,]+)", re.I)
    _LTP_BARE_RE = re.compile(r"^([\d][\d.,]*)\s*\(\s*-?\d+(?:\.\d+)?%\s*\)$")

    for ln in lines:
        m = _QTY_AVG_RE.search(ln)
        if m:
            if pending_qty:
                slots.append({"symbol": None, "qty": pending_qty, "avg_price": pending_avg})
            qty_raw = m.group(1).translate(_OCR_DIGIT_FIX)
            qdigit = re.sub(r"[^0-9]", "", qty_raw)
            pending_qty = int(qdigit) if qdigit else None
            pending_avg = _parse_indian_number(m.group(2))
            continue
        m = _PAIR_RE.match(ln)
        if m:
            if pending_qty:
                slots.append({"symbol": None, "qty": pending_qty, "avg_price": pending_avg})
            pending_qty = int(m.group(1))
            pending_avg = _parse_indian_number(m.group(2))
            continue
        m = _QTY_ONLY_RE.search(ln)
        if m:
            qdigits = re.sub(r"[^0-9]", "", m.group(1).translate(_OCR_DIGIT_FIX))
            if qdigits:
                pending_qty = int(qdigits)
            m2 = _AVG_ONLY_RE.search(ln)
            if m2:
                pending_avg = _parse_indian_number(m2.group(1))
            continue
        m = _AVG_ONLY_RE.search(ln)
        if m:
            pending_avg = _parse_indian_number(m.group(1))
            continue

        m = _LTP_LABEL_RE.search(ln) or _LTP_BARE_RE.match(ln)
        if m:
            val = _parse_indian_number(m.group(1))
            if val:
                captured_ltps.append(val)
            continue

        sym = _find_symbol_in_line(ln)
        if pending_qty:
            # Every captured row keeps its slot, even when the ticker is
            # unreadable (bond ISIN, company outside the catalog), so the LTP
            # column stays index-aligned with the holdings.
            label = sym
            if not label:
                # Keep the raw line as the label (a bond ISIN reads as
                # "734GS2064-GS"). A footer/UI word that happens to sit next to a
                # number is not a position name, so it becomes "no readable name".
                raw = ln.strip()
                if re.fullmatch(
                    r"(?i)(day'?s|positions|holdings|current|invested|family|analytics|equity|total|units)",
                    raw,
                ):
                    label = "row with no readable name"
                else:
                    label = raw[:32]
            slots.append(
                {
                    "symbol": sym,
                    "label": label or "row with no readable name",
                    "qty": pending_qty,
                    "avg_price": pending_avg,
                }
            )
            pending_qty = None
            pending_avg = None
            continue

    if pending_qty:
        slots.append({"symbol": None, "label": None, "qty": pending_qty, "avg_price": pending_avg})

    if captured_ltps and slots:
        # The LTP column is read top-to-bottom after the row block, so the first N
        # prices belong to the first N rows; a cut-off last row simply has no LTP.
        # Before trusting that pairing, every pair must be plausible against the
        # row's own average price — a shifted column would put a bond price on an
        # equity and silently invent a huge P&L, so a failed check means no pairing.
        pairs = list(zip(slots, captured_ltps))
        checks = [
            abs(ltp / slot["avg_price"] - 1.0) <= 0.6
            for slot, ltp in pairs
            if slot.get("avg_price")
        ]
        plausible = bool(checks) and sum(1 for c in checks if c) >= max(2, int(len(checks) * 0.8))
        if plausible:
            for slot, ltp in pairs:
                slot["ltp"] = ltp

    rows = []
    for s in slots:
        sym = s.get("symbol")
        if sym and sym in seen_final:
            continue
        if sym:
            seen_final.add(sym)
        rows.append(
            {
                "symbol": sym,
                "label": s.get("label") or sym or "",
                "qty": s["qty"],
                "avg_price": s["avg_price"],
                "ltp": s.get("ltp"),
                "status": "HOLDING",
                "side": "BUY",
                "order_type": "HOLDING",
                "unscored": not bool(sym),
            }
        )
    return rows[:8]


def build_holdings_answer(rows: Sequence[Mapping[str, Any]], *, portfolio_note: str = "") -> dict[str, Any]:
    """Analyze a parsed holdings screenshot with ISM's P0 quant pack."""
    cleaned = [r for r in rows if _clean_int(r.get("qty") or 0) > 0]
    if not cleaned:
        return {}

    def _sector_of(sym: str) -> str:
        try:
            from app.portfolio_scorer import SECTOR_MAP

            return SECTOR_MAP.get(sym, "Other")
        except Exception:
            return "Other"

    # A price series older than this many calendar days is not "live" — quoting
    # RSI/Supertrend from it would describe a market that no longer exists.
    MAX_SERIES_STALE_DAYS = 5

    analyzed: list[dict[str, Any]] = []
    unscored: list[dict[str, Any]] = []
    for row in cleaned[:8]:
        sym = str(row.get("symbol") or "").upper().strip()
        qty = _clean_int(row.get("qty") or 0)
        avg = _clean_float(row.get("avg_price"))
        captured = _clean_float(row.get("ltp"))

        # Rows whose ticker was not recognised (a G-Sec ISIN such as
        # 734GS2064-GS, or a company outside the catalog) are still real
        # positions. Report them as held-but-unscored rather than dropping them.
        if not sym or row.get("unscored"):
            unscored.append(
                {
                    "label": str(row.get("label") or sym or "unidentified line"),
                    "qty": qty,
                    "avg": avg,
                    "captured": captured,
                    "invested": round(qty * avg, 2) if avg else None,
                }
            )
            continue

        pack: dict[str, Any] = {}
        try:
            pack = build_p0_analysis_pack(sym) or {}
        except Exception as exc:
            logger.debug("ISM P0 pack failed for holding %s: %s", sym, exc)
        live = _clean_float(pack.get("price"))
        stale_days = pack.get("price_series_stale_days")
        price_as_of = pack.get("price_as_of")
        series_stale = isinstance(stale_days, int) and stale_days > MAX_SERIES_STALE_DAYS

        atr_val = _clean_float(pack.get("atr_14"))
        rsi = _clean_float(pack.get("wilder_rsi_14"))
        st_dir = str((pack.get("supertrend") or {}).get("direction") or "n/a")
        t_stage = pack.get("trend_stage") if isinstance(pack.get("trend_stage"), dict) else {}
        comp = pack.get("company_performance") if isinstance(pack.get("company_performance"), dict) else {}
        pivots = pack.get("pivots_classic") if isinstance(pack.get("pivots_classic"), dict) else {}

        invested = round(qty * avg, 2) if avg else None
        # Average price is a static cost basis. The screenshot's own LTP is used
        # when present because it and the average price come from the same moment,
        # so the P&L reproduces the broker's number exactly. A live quote is used
        # only when the capture had no LTP, and is always shown separately.
        price_now = None
        price_basis = "unavailable"
        if captured:
            price_now, price_basis = captured, "captured"
        elif live:
            price_now, price_basis = live, "live"

        current = round(qty * price_now, 2) if (price_now and avg) else None
        pnl = round(current - invested, 2) if (current is not None and invested) else None
        pnl_pct = round((price_now - avg) / avg * 100, 2) if (price_now and avg) else None
        # ATR and pivots come from the daily series, so they may only be quoted
        # against a price from that same series. Mixing them with a captured price
        # would produce levels that belong to a different trading range, and a
        # stale series cannot describe today's structure at all.
        same_range = not (captured and live and abs(live - captured) / captured > 0.2)
        structure_usable = bool(live) and same_range and not series_stale
        stop = round(live - 1.5 * atr_val, 2) if (structure_usable and atr_val) else None

        if pnl_pct is None:
            state = "P&L not readable in this capture — the average price was clipped"
        elif pnl_pct >= 15:
            state = "Well in profit — protect gains rather than adding size"
        elif pnl_pct > 0:
            state = "Mildly in profit — hold while structure holds"
        elif pnl_pct > -8:
            state = "Small drawdown — inside normal noise"
        else:
            state = "Deep drawdown — review the original thesis"

        analyzed.append(
            {
                "symbol": sym,
                "qty": qty,
                "avg": avg,
                "captured": captured,
                "live": live,
                "price_as_of": price_as_of,
                "series_stale_days": stale_days,
                "series_stale": series_stale,
                "price_now": price_now,
                "price_basis": price_basis,
                "invested": invested,
                "current": current,
                "pnl": pnl,
                "pnl_pct": pnl_pct,
                "rsi": rsi,
                "supertrend": st_dir,
                "weinstein_stage": t_stage.get("weinstein_stage"),
                "grade": comp.get("grade"),
                "quality_score": comp.get("quality_score"),
                "quality_checks": comp.get("quality_checks"),
                "stop": stop,
                "s1": _clean_float(pivots.get("S1")) if structure_usable else None,
                "r1": _clean_float(pivots.get("R1")) if structure_usable else None,
                "structure_usable": structure_usable,
                "sector": _sector_of(sym),
                "state": state,
            }
        )

    priced = [a for a in analyzed if a.get("current") is not None]
    total_invested = sum(a["invested"] for a in priced if a.get("invested"))
    total_current = sum(a["current"] for a in priced if a.get("current"))
    total_pnl = round(total_current - total_invested, 2) if (total_invested and total_current) else None
    total_pnl_pct = round(total_pnl / total_invested * 100, 2) if (total_pnl is not None and total_invested) else None

    parts: list[str] = ["**Holdings X-Ray & Quant Suggestions**", ""]
    if portfolio_note:
        parts.append(portfolio_note)
        parts.append("")
    parts.append(
        f"Read **{len(analyzed) + len(unscored)}** position(s) from the screenshot and checked each equity against "
        "Wilder RSI(14), Supertrend(10,3) and Wilder ATR(14) on the daily series:"
    )
    parts.append("")

    for idx, a in enumerate(analyzed, 1):
        avg_txt = f"₹{a['avg']:,.2f}" if a.get("avg") else "n/a"
        now_txt = f"₹{a['price_now']:,.2f}" if a.get("price_now") else "n/a"
        parts.append(
            f"**{idx}. {a['symbol']} · {a['qty']} qty @ avg {avg_txt}** · price used {now_txt}"
        )
        if a.get("pnl") is not None:
            if a.get("price_basis") == "captured":
                basis_note = " — from the screenshot's own LTP, so this matches the broker"
            else:
                basis_note = " — from the daily-series close, because the capture had no LTP"
            parts.append(
                f"• **Position P&L:** ₹{a['pnl']:,.0f} ({a['pnl_pct']:+.2f}%) on ₹{a['invested']:,.0f} invested{basis_note}"
            )
        if a.get("series_stale"):
            parts.append(
                f"• **Price data withheld:** the local daily series ends {a.get('price_as_of') or 'unknown'} "
                f"({a.get('series_stale_days')} days old), so RSI/Supertrend/ATR are not quoted — "
                "they would describe an older market."
            )
        elif a.get("live") and a.get("price_now"):
            drift = (a["live"] - a["price_now"]) / a["price_now"] * 100
            if abs(drift) >= 5:
                parts.append(
                    f"• **Daily-series close now ₹{a['live']:,.2f}** ({drift:+.1f}% vs the captured price, "
                    f"as of {a.get('price_as_of') or 'unknown'}) — the P&L above is as-captured, not as-of-now."
                )

        tech: list[str] = []
        if a.get("structure_usable"):
            if a.get("rsi") is not None:
                tech.append(f"Wilder RSI {a['rsi']:.1f}")
            if a.get("supertrend") and a["supertrend"] != "n/a":
                tech.append(f"Supertrend {a['supertrend']}")
            if a.get("weinstein_stage"):
                stage_labels = {
                    "stage_1_basing": "Stage 1 (Basing)",
                    "stage_2_advancing": "Stage 2 (Advancing Uptrend)",
                    "stage_3_topping": "Stage 3 (Distribution)",
                    "stage_4_declining": "Stage 4 (Declining Downtrend)",
                }
                tech.append(stage_labels.get(str(a["weinstein_stage"]), str(a["weinstein_stage"])))
            if a.get("grade") and a["grade"] != "insufficient_data":
                tech.append(f"quality {str(a['grade']).upper()} ({a.get('quality_score')}/{a.get('quality_checks')})")
        if tech:
            parts.append("• **Tape & structure (daily series):** " + " · ".join(tech))
        elif a.get("captured") and a.get("live"):
            parts.append(
                "• **Tape & structure:** skipped for this row — the screenshot's price is too far from the "
                "daily series to place RSI/Supertrend/ATR on the same chart."
            )
        lv: list[str] = []
        if a.get("stop"):
            lv.append(f"ATR stop ₹{a['stop']:,.2f}")
        if a.get("s1"):
            lv.append(f"S1 ₹{a['s1']:,.2f}")
        if a.get("r1"):
            lv.append(f"R1 ₹{a['r1']:,.2f}")
        if lv:
            parts.append("• **Reference levels:** " + " · ".join(lv))
        parts.append(f"• **Read:** {a['state']}")
        parts.append("")

    if unscored:
        parts.append("**Held, but not scored:**")
        for u in unscored:
            avg_txt = f"₹{u['avg']:,.2f}" if u.get("avg") else "n/a"
            captured_txt = f" · LTP ₹{u['captured']:,.2f}" if u.get("captured") else ""
            parts.append(
                f"• **{u['label']}** · {u['qty']} qty @ avg {avg_txt}{captured_txt} — "
                "not an equity in the NSE/BSE catalog (bond, G-Sec, or unmapped name), "
                "so no RSI, Supertrend, or quality score applies."
            )
        parts.append("")

    if total_pnl is not None:
        parts.append("**Positions roll-up (cost basis from the screenshot):**")
        parts.append(
            f"• Invested ₹{total_invested:,.0f} · worth ₹{total_current:,.0f} now · "
            f"unrealised ₹{total_pnl:,.0f} ({total_pnl_pct:+.2f}%) across {len(priced)} priced position(s)."
        )
        if len(priced) < len(analyzed):
            parts.append(
                f"• {len(analyzed) - len(priced)} position(s) could not be priced "
                "(average price clipped in the capture), so they sit outside this roll-up."
            )
        parts.append("")

    weights = [(a["symbol"], a["current"], a["sector"]) for a in priced if a.get("current")]
    if total_current and weights:
        top = max(weights, key=lambda w: w[1] or 0)
        top_w = (top[1] or 0) / total_current * 100
        parts.append("**Concentration check:**")
        parts.append(f"• Largest position: **{top[0]}** at {top_w:.1f}% of the priced book.")
        if top_w > 35:
            parts.append("• A single name above 35% of the book dominates your outcomes — consider whether that is deliberate.")
        sector_totals: dict[str, float] = {}
        for _, val, sec in weights:
            sector_totals[sec] = sector_totals.get(sec, 0) + (val or 0)
        top_sector, top_sector_val = max(sector_totals.items(), key=lambda kv: kv[1])
        sector_w = top_sector_val / total_current * 100
        parts.append(f"• Heaviest sector: **{top_sector}** at {sector_w:.1f}% of the priced book.")
        if sector_w > 40:
            parts.append("• Sector weight above 40% means one macro shock hits most of the book at once.")
        parts.append("")

    parts.append("_Educational portfolio structure review — not a SEBI RA recommendation._")

    symbols = [a["symbol"] for a in analyzed]
    follow: list[str] = []
    for s in symbols[:3]:
        follow.append(f"Technical analysis of {s}")
        follow.append(f"Is {s} overvalued?")
    follow.append("How should I diversify my portfolio?")

    return {
        "answer": "\n".join(parts),
        "source": "indian-stock-llm",
        "confidence": 0.92,
        "symbol": symbols[0] if len(symbols) == 1 else None,
        "suggestions": follow[:6],
        "snapshot_type": "holdings",
    }


def analyze_non_order_snapshot(
    *,
    image_b64: str | None = None,
    image_bytes: bytes | None = None,
    query: str = "",
) -> dict[str, Any] | None:
    """Try Market Depth, then Holdings parsing on a snapshot that has no order rows."""
    img = image_bytes if image_bytes else _decode_image_b64(image_b64 or "")
    if not img:
        return None

    ocr_text = extract_text_from_image_bytes(img)
    if not ocr_text:
        return None

    depth = parse_market_depth_from_text(ocr_text)
    if depth:
        return build_market_depth_answer(depth)

    holdings = parse_holdings_from_text(ocr_text)
    if holdings:
        return build_holdings_answer(holdings)

    return None


def build_orders_xray_answer(
    *,
    query: str,
    order_snapshot_base64: str | None = None,
    order_snapshot_bytes: bytes | None = None,
    order_rows: Sequence[Mapping[str, Any]] | None = None,
    db_orders: Sequence[Mapping[str, Any]] | None = None,
    image_base64: str | None = None,
    image_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Produce a complete ISM Order-Book X-Ray card and follow-up suggestions."""
    snapshot_b64 = order_snapshot_base64 or image_base64
    snapshot_bytes = order_snapshot_bytes or image_bytes
    raw_snapshot = snapshot_bytes if snapshot_bytes else _decode_image_b64(snapshot_b64 or "")
    extracted: list[dict[str, Any]] = []
    from_snapshot = False
    snapshot_was_unreadable_as_orders = False

    if raw_snapshot:
        ocr_text = extract_text_from_image_bytes(raw_snapshot)
        if ocr_text:
            snap_rows = parse_orders_from_text(ocr_text)
            if snap_rows:
                extracted.extend(snap_rows)
                from_snapshot = True
            else:
                snapshot_was_unreadable_as_orders = True

    # An uploaded screenshot is what the user is asking about. If it holds no order
    # rows, try the holdings / market-depth readers before falling back to the
    # paper book — otherwise an attached holdings image would be silently ignored
    # in favour of unrelated pending paper orders.
    if snapshot_was_unreadable_as_orders:
        non_order = analyze_non_order_snapshot(image_bytes=raw_snapshot or b"", query=query)
        if non_order:
            return non_order

    text_rows = parse_orders_from_text(query or "")
    if text_rows:
        extracted.extend(text_rows)

    if not extracted and order_rows:
        extracted.extend(normalize_order_rows(order_rows))

    if not extracted and db_orders:
        extracted.extend(normalize_order_rows(db_orders))

    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for r in extracted:
        key = (str(r.get("symbol") or ""), str(r.get("side") or "BUY"))
        if not key[0] or key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(r)
        if len(deduped) >= 5:
            break

    if not deduped:
        if raw_snapshot:
            non_order = analyze_non_order_snapshot(image_bytes=raw_snapshot, query=query)
            if non_order:
                return non_order
            msg = (
                "**Order Snapshot X-Ray**\n\n"
                "I received your snapshot, but couldn't read a clear NSE/BSE ticker and price row from the image alone.\n\n"
                "**How to get an instant Order X-Ray right now:**\n"
                "• Type your order alongside the photo — e.g. `BUY 50 RELIANCE @ 1480` or `SELL 25 TCS @ 3400`\n"
                "• Or tap **Review My Orders** to X-ray your active BYSEL paper orders and holdings.\n\n"
                "_Educational order-structure review — not SEBI investment advice._"
            )
        else:
            msg = (
                "**BYSEL Order-Book X-Ray**\n\n"
                "You don't have any pending paper trigger orders or open holdings in your practice book yet, "
                "and no order lines were detected in your message.\n\n"
                "**Try either:**\n"
                "• Tap the **photo icon** in the chat bar to upload an order screenshot\n"
                "• Or type any order to test it — e.g. `BUY 50 RELIANCE @ 1480` or `BUY 20 HDFCBANK @ 1620`\n\n"
                "_Paper-practice review only — not investment advice._"
            )
        return {
            "answer": msg,
            "source": "indian-stock-llm",
            "confidence": 0.85,
            "suggestions": [
                "BUY 50 RELIANCE @ 1480",
                "BUY 20 TCS @ 3320",
                "Should I buy HDFCBANK now?",
            ],
        }

    if len(deduped) == 1:
        analyzed = [_analyze_single_order(deduped[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(deduped))) as pool:
            analyzed = list(pool.map(_analyze_single_order, deduped))

    header = (
        "**Order Snapshot X-Ray & Quant Suggestions**"
        if from_snapshot
        else "**BYSEL Paper Order-Book X-Ray & Quant Suggestions**"
    )
    parts: list[str] = [
        header,
        f"Reviewed **{len(analyzed)}** order/position row(s) against live NSE/BSE structure, Wilder RSI(14), Supertrend(10,3), and Wilder ATR(14):",
        "",
    ]

    total_rupee_risk = 0.0
    symbols_reviewed: list[str] = []

    for idx, item in enumerate(analyzed, 1):
        sym = item["symbol"]
        symbols_reviewed.append(sym)
        side = item["side"]
        qty = item["qty"]
        order_px = item.get("order_price")
        live_px = item.get("live_price")
        verdict = item.get("verdict") or "REVIEWED"

        px_txt = f"₹{order_px:,.2f}" if order_px else (f"₹{live_px:,.2f} (spot)" if live_px else "n/a")
        spot_txt = f" | Live spot: ₹{live_px:,.2f}" if (live_px and order_px and abs(live_px - order_px) >= 0.05) else (
            f" | Live spot: ₹{live_px:,.2f}" if live_px else ""
        )
        parts.append(f"**{idx}. {sym} · {side} {qty} qty @ {px_txt}**{spot_txt}")
        parts.append(f"• **Setup Verdict:** **{verdict}**")

        tech_bits: list[str] = []
        if item.get("rsi") is not None:
            tech_bits.append(f"Wilder RSI {item['rsi']:.1f}")
        if item.get("supertrend") and item.get("supertrend") != "n/a":
            tech_bits.append(f"Supertrend {item['supertrend']}")
        if item.get("weinstein_stage"):
            stage_labels = {
                "stage_1_basing": "Stage 1 (Basing)",
                "stage_2_advancing": "Stage 2 (Advancing Uptrend)",
                "stage_3_topping": "Stage 3 (Distribution)",
                "stage_4_declining": "Stage 4 (Declining Downtrend)",
            }
            w_raw = str(item["weinstein_stage"])
            tech_bits.append(stage_labels.get(w_raw, w_raw))
        if item.get("narrow_cpr"):
            tech_bits.append("Narrow CPR (<0.25% breakout alert)")
        if tech_bits:
            parts.append("• **Tape & Structure:** " + " · ".join(tech_bits))

        if item.get("company_grade") and item.get("company_grade") != "insufficient_data":
            parts.append(
                f"• **Company Quality:** {str(item['company_grade']).upper()} "
                f"({item.get('quality_score')}/{item.get('quality_checks')} fundamental checks)"
            )

        if item.get("stop_px") and item.get("t1_px"):
            rr_txt = f" | **R:R 1 : {item['rr']:.1f}**" if item.get("rr") else ""
            t2_txt = f" | T2: ₹{item['t2_px']:,.2f}" if item.get("t2_px") else ""
            parts.append(
                f"• **Practice Levels from Order:** Stop: ₹{item['stop_px']:,.2f} | "
                f"T1: ₹{item['t1_px']:,.2f}{t2_txt}{rr_txt}"
            )
        if item.get("rupee_risk"):
            total_rupee_risk += float(item["rupee_risk"])
            parts.append(f"• **Risk at Stop ({qty} qty):** ₹{item['rupee_risk']:,.0f}")

        parts.append(f"• **Best Action / Suggestion:** {item.get('suggestion')}")
        parts.append("")

    if total_rupee_risk > 0:
        parts.append("**Portfolio Risk & 3-5-7 Discipline Check:**")
        parts.append(
            f"• Total open risk to invalidation stops across these orders: **₹{total_rupee_risk:,.0f}** "
            "(keep single-order risk ≤ 1–3% of capital and total open risk ≤ 5%)."
        )
        parts.append("")

    parts.append("_Educational paper-order structure analysis — not a SEBI RA recommendation._")

    follow_ups: list[str] = []
    for sym in symbols_reviewed[:3]:
        follow_ups.append(f"Technical analysis of {sym}")
        follow_ups.append(f"Is {sym} overvalued?")
    follow_ups.append("What is the 3-5-7 risk rule?")

    return {
        "answer": "\n".join(parts),
        "source": "indian-stock-llm",
        "confidence": 0.92,
        "symbol": symbols_reviewed[0] if len(symbols_reviewed) == 1 else None,
        "suggestions": follow_ups[:6],
    }
