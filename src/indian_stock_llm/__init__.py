"""Indian stock market LLM assistant scaffold."""

from .api import ApiRequest, ChatApi, build_chat_api
from .order_xray import (
    analyze_non_order_snapshot,
    build_holdings_answer,
    build_market_depth_answer,
    build_orders_xray_answer,
    extract_orders_from_image_base64,
    extract_text_from_image_bytes,
    is_order_xray_request,
    normalize_order_rows,
    parse_holdings_from_text,
    parse_market_depth_from_text,
    parse_orders_from_text,
)
from .query_engine import StockMarketAssistant

__all__ = [
    "StockMarketAssistant",
    "ChatApi",
    "ApiRequest",
    "build_chat_api",
    "analyze_non_order_snapshot",
    "build_holdings_answer",
    "build_market_depth_answer",
    "build_orders_xray_answer",
    "extract_orders_from_image_base64",
    "extract_text_from_image_bytes",
    "is_order_xray_request",
    "normalize_order_rows",
    "parse_holdings_from_text",
    "parse_market_depth_from_text",
    "parse_orders_from_text",
]
