#!/usr/bin/env python3
"""
Techoment Investing — m.Stock CORS Bridge + Fundamentals, Deep Scan & TradingView-Aligned AVS, AlphaCore & Rich-Context Gemini AI Research (v13)
-----------------------------------------------------------------------------------------------------
1. Proxies all /openapi/... requests to https://api.mstock.trade with CORS headers.
2. GET /fundamentals?symbols=RELIANCE,TCS,...   -> Market Cap (INR Cr), Cap Tier, Sector & Industry.
3. GET /deep-scan?symbols=RELIANCE,TCS,...      -> Batch 1Y daily OHLCV via yfinance.
4. GET /index-sentiment?days=15&weeks=12        -> Daily & Weekly closing prices + SMA10 / SMA20
   ABOVE/BELOW status for NIFTY 50, NIFTY MIDCAP 100, and NIFTY SMALLCAP 100.

Setup (one-time):
    pip install requests yfinance pandas

Run locally:
    python3 mstock_bridge.py
"""

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import requests

try:
    import yfinance as yf
except ImportError:
    yf = None

PORT = int(os.environ.get("PORT", 8080))
HOST = os.environ.get("HOST", "0.0.0.0")
MSTOCK_UPSTREAM = "https://api.mstock.trade"

FUNDAMENTALS_CACHE = {}
DEEPSCAN_CACHE = {}
SENTIMENT_CACHE = {}
CACHE_TTL_SECONDS = 86400
DEEPSCAN_TTL_SECONDS = 1800  # 30 minutes
SENTIMENT_TTL_SECONDS = 300  # 5 minutes

IST_TZ = timezone(timedelta(hours=5, minutes=30))

INDEX_TICKER_CANDIDATES = {
    "nifty": ["^NSEI"],
    "midcap": ["NIFTY_MIDCAP_100.NS", "^CRSMID", "^CNXMID"],
    "smlcap": ["^CNXSC", "NIFTY_SMLCAP_100.NS"],
}


def classify_cap_tier(mcap_cr):
    if mcap_cr is None or mcap_cr <= 0:
        return ""
    if mcap_cr >= 50000:
        return "Large"
    if mcap_cr >= 15000:
        return "Mid"
    if mcap_cr >= 2000:
        return "Small"
    return "Micro"


def _safe_float(v):
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return None


def _extract_close_series(df):
    """Return a clean pandas Series of Close values indexed by DatetimeIndex."""
    if df is None or df.empty:
        return None
    if hasattr(df.columns, "levels") and len(df.columns.levels) > 1:
        if "Close" in df.columns.get_level_values(0):
            s = df["Close"]
            if hasattr(s, "iloc") and getattr(s, "ndim", 1) > 1:
                s = s.iloc[:, 0]
        else:
            s = df.iloc[:, 0]
    else:
        if "Close" not in df.columns:
            return None
        s = df["Close"]
    s = s.dropna()
    return s if len(s) >= 20 else None


def fetch_index_close_series(candidates, period="18mo"):
    """Try candidate Yahoo Finance tickers until one returns valid daily history."""
    if yf is None:
        return None, None
    for sym in candidates:
        try:
            df = yf.download(
                tickers=sym,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            s = _extract_close_series(df)
            if s is not None and len(s) >= 25:
                return s, sym
        except Exception:
            continue
    return None, None


def compute_index_sentiment(days=15, weeks=12, force=False):
    """Compute Daily & Weekly SMA10 / SMA20 ABOVE/BELOW status for NIFTY50, MIDCAP100, SMLCAP100."""
    if yf is None:
        return None, "yfinance not installed. Run: pip install yfinance"

    cache_key = f"{days}_{weeks}"
    now = time.time()
    cached = SENTIMENT_CACHE.get(cache_key)
    if not force and cached and (now - cached["ts"] < SENTIMENT_TTL_SECONDS):
        return cached["data"], None

    series_map = {}
    used_tickers = {}
    for key, cands in INDEX_TICKER_CANDIDATES.items():
        s, matched = fetch_index_close_series(cands, period="18mo")
        if s is not None:
            s = s.copy()
            s.index = s.index.tz_localize(None) if getattr(s.index, "tz", None) is not None else s.index
            series_map[key] = s
            used_tickers[key] = matched

    if not series_map:
        return None, "Could not fetch index history from Yahoo Finance"

    # --- 1. DAILY SENTIMENT ---
    daily_by_idx = {}
    all_daily_dates = set()
    for key, s in series_map.items():
        sma10 = s.rolling(10).mean()
        sma20 = s.rolling(20).mean()
        tail_idx = s.index[-days:]
        daily_by_idx[key] = {}
        for dt in tail_idx:
            d_str = dt.strftime("%Y-%m-%d")
            c_val = _safe_float(s.loc[dt])
            s10_val = _safe_float(sma10.loc[dt])
            s20_val = _safe_float(sma20.loc[dt])
            if c_val is None:
                continue
            daily_by_idx[key][d_str] = {
                "close": round(c_val, 2),
                "sma10": round(s10_val, 2) if s10_val is not None else None,
                "sma20": round(s20_val, 2) if s20_val is not None else None,
                "st10": ("ABOVE" if c_val >= s10_val else "BELOW") if s10_val is not None else "",
                "st20": ("ABOVE" if c_val >= s20_val else "BELOW") if s20_val is not None else "",
            }
            all_daily_dates.add(d_str)

    sorted_daily_dates = sorted(all_daily_dates)[-days:]
    daily_rows = []
    for d_str in sorted_daily_dates:
        n_d = daily_by_idx.get("nifty", {}).get(d_str, {})
        m_d = daily_by_idx.get("midcap", {}).get(d_str, {})
        s_d = daily_by_idx.get("smlcap", {}).get(d_str, {})
        daily_rows.append({
            "date": d_str,
            "sma10": {
                "nifty": n_d.get("st10", ""),
                "midcap": m_d.get("st10", ""),
                "smlcap": s_d.get("st10", ""),
            },
            "sma20": {
                "nifty": n_d.get("st20", ""),
                "midcap": m_d.get("st20", ""),
                "smlcap": s_d.get("st20", ""),
            },
            "meta": {
                "nifty": {"close": n_d.get("close"), "sma10": n_d.get("sma10"), "sma20": n_d.get("sma20")},
                "midcap": {"close": m_d.get("close"), "sma10": m_d.get("sma10"), "sma20": m_d.get("sma20")},
                "smlcap": {"close": s_d.get("close"), "sma10": s_d.get("sma10"), "sma20": s_d.get("sma20")},
            },
        })

    # --- 2. WEEKLY SENTIMENT ---
    weekly_by_idx = {}
    week_key_to_date = {}
    for key, s in series_map.items():
        week_records = []
        grouped = {}
        for dt, val in s.items():
            c_val = _safe_float(val)
            if c_val is None:
                continue
            iso_yr, iso_wk, _ = dt.isocalendar()
            wk_key = f"{iso_yr}-W{iso_wk:02d}"
            grouped[wk_key] = (dt.strftime("%Y-%m-%d"), c_val)
        for wk_key in sorted(grouped.keys()):
            d_str, c_val = grouped[wk_key]
            week_records.append((wk_key, d_str, c_val))
            if wk_key not in week_key_to_date or d_str > week_key_to_date[wk_key]:
                week_key_to_date[wk_key] = d_str

        closes = [r[2] for r in week_records]
        weekly_by_idx[key] = {}
        for i, (wk_key, d_str, c_val) in enumerate(week_records):
            s10_val = sum(closes[i - 9:i + 1]) / 10.0 if i >= 9 else None
            s20_val = sum(closes[i - 19:i + 1]) / 20.0 if i >= 19 else None
            weekly_by_idx[key][wk_key] = {
                "close": round(c_val, 2),
                "sma10": round(s10_val, 2) if s10_val is not None else None,
                "sma20": round(s20_val, 2) if s20_val is not None else None,
                "st10": ("ABOVE" if c_val >= s10_val else "BELOW") if s10_val is not None else "",
                "st20": ("ABOVE" if c_val >= s20_val else "BELOW") if s20_val is not None else "",
            }

    sorted_wk_keys = sorted(week_key_to_date.keys())[-weeks:]
    weekly_rows = []
    for wk_key in sorted_wk_keys:
        d_str = week_key_to_date[wk_key]
        n_w = weekly_by_idx.get("nifty", {}).get(wk_key, {})
        m_w = weekly_by_idx.get("midcap", {}).get(wk_key, {})
        s_w = weekly_by_idx.get("smlcap", {}).get(wk_key, {})
        weekly_rows.append({
            "weekKey": wk_key,
            "date": d_str,
            "sma10": {
                "nifty": n_w.get("st10", ""),
                "midcap": m_w.get("st10", ""),
                "smlcap": s_w.get("st10", ""),
            },
            "sma20": {
                "nifty": n_w.get("st20", ""),
                "midcap": m_w.get("st20", ""),
                "smlcap": s_w.get("st20", ""),
            },
            "meta": {
                "nifty": {"close": n_w.get("close"), "sma10": n_w.get("sma10"), "sma20": n_w.get("sma20")},
                "midcap": {"close": m_w.get("close"), "sma10": m_w.get("sma10"), "sma20": m_w.get("sma20")},
                "smlcap": {"close": s_w.get("close"), "sma10": s_w.get("sma10"), "sma20": s_w.get("sma20")},
            },
        })

    now_ist = datetime.now(IST_TZ)
    is_weekend = now_ist.weekday() >= 5
    market_closed = is_weekend or (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 35))

    result = {
        "daily": daily_rows,
        "weekly": weekly_rows,
        "tickers": used_tickers,
        "latestDate": daily_rows[-1]["date"] if daily_rows else None,
        "latestWeekDate": weekly_rows[-1]["date"] if weekly_rows else None,
        "istTime": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "marketClosed": market_closed,
    }
    SENTIMENT_CACHE[cache_key] = {"ts": now, "data": result}
    print(f"[Bridge] /index-sentiment computed {len(daily_rows)} daily & {len(weekly_rows)} weekly rows (latest={result['latestDate']})")
    return result, None


def compute_avs_b1_signal(ohlcv_bars):
    """Exact Python replication of Super AVS Suite_v2 'b1_signal' ('D' on Daily, 'W' on Weekly)."""
    n = len(ohlcv_bars)
    if n < 52:
        return False

    opens = [b[0] for b in ohlcv_bars]
    highs = [b[1] for b in ohlcv_bars]
    closes = [b[3] for b in ohlcv_bars]
    vols = [b[4] for b in ohlcv_bars]

    ema20 = _calc_ema_series(closes, 20)

    sma30 = [None] * n
    sma50 = [None] * n
    vol_sma50 = [None] * n
    for i in range(n):
        if i >= 29:
            sma30[i] = sum(closes[i - 29:i + 1]) / 30.0
        if i >= 49:
            sma50[i] = sum(closes[i - 49:i + 1]) / 50.0
            vol_sma50[i] = sum(vols[i - 49:i + 1]) / 50.0

    locked_bo = [None] * n
    cur_locked = None
    for i in range(n):
        raw_bo = max(highs[i - 20:i]) if i >= 20 else None
        is_stg4 = (
            sma30[i] is not None
            and i > 0
            and sma30[i - 1] is not None
            and closes[i] < sma30[i]
            and sma30[i] < sma30[i - 1]
        )
        in_tight_base = (
            raw_bo is not None
            and closes[i] >= raw_bo * 0.94
            and closes[i] > ema20[i]
            and not is_stg4
        )
        if cur_locked is None:
            cur_locked = raw_bo
        elif not in_tight_base:
            cur_locked = raw_bo
        elif closes[i] > cur_locked:
            cur_locked = raw_bo
        else:
            cur_locked = max(cur_locked, raw_bo) if raw_bo is not None else cur_locked
        locked_bo[i] = cur_locked

    i = n - 1
    if sma30[i] is None or sma30[i - 1] is None or sma50[i] is None or locked_bo[i] is None or locked_bo[i - 1] is None:
        return False

    ma30_slope_up = sma30[i] > sma30[i - 1]
    is_stage2 = (closes[i] > sma30[i]) and (closes[i] > sma50[i]) and ma30_slope_up

    prev20_max_vol = max(vols[i - 20:i])
    pivot_cond = vols[i] > prev20_max_vol
    vol_above_ma = (vol_sma50[i] is not None) and (vols[i] > vol_sma50[i])
    pocket_pivot = (pivot_cond or vol_above_ma) and (closes[i] > opens[i])

    price_breakout = (closes[i] > locked_bo[i]) and (closes[i - 1] <= locked_bo[i - 1])

    return bool(is_stage2 and pocket_pivot and price_breakout)


def resample_weekly_ohlcv(df):
    """Group daily OHLCV DataFrame by ISO (year, week) into weekly (O, H, L, C, V) tuples."""
    if df is None or df.empty:
        return []
    sub = df.dropna(subset=["Close"])
    if sub.empty:
        return []
    has_open = "Open" in sub.columns
    has_high = "High" in sub.columns
    has_low = "Low" in sub.columns
    has_vol = "Volume" in sub.columns

    grouped = {}
    for dt, row in sub.iterrows():
        c = _safe_float(row["Close"])
        if c is None or c <= 0:
            continue
        o = _safe_float(row["Open"]) if has_open else c
        h = _safe_float(row["High"]) if has_high else c
        l = _safe_float(row["Low"]) if has_low else c
        v = _safe_float(row["Volume"]) if has_vol else 0.0
        o = o if (o is not None and o > 0) else c
        h = h if (h is not None and h > 0) else c
        l = l if (l is not None and l > 0) else c
        v = v if (v is not None and v >= 0) else 0.0

        iso_yr, iso_wk, _ = dt.isocalendar()
        wk_key = (iso_yr, iso_wk)
        if wk_key not in grouped:
            grouped[wk_key] = [o, h, l, c, v]
        else:
            g = grouped[wk_key]
            if h > g[1]:
                g[1] = h
            if l < g[2]:
                g[2] = l
            g[3] = c
            g[4] += v

    return [tuple(grouped[k]) for k in sorted(grouped.keys())]


def _calc_ema_series(values, length):
    """Exact TradingView ta.ema: seeded with SMA of first `length` valid bars."""
    n = len(values)
    if n == 0:
        return []
    if n < length:
        k = 2.0 / (length + 1.0)
        out = [values[0]] * n
        for i in range(1, n):
            out[i] = values[i] * k + out[i - 1] * (1.0 - k)
        return out
    k = 2.0 / (length + 1.0)
    out = [None] * n
    seed = sum(values[:length]) / float(length)
    out[length - 1] = seed
    for i in range(length, n):
        out[i] = values[i] * k + out[i - 1] * (1.0 - k)
    for i in range(length - 1):
        out[i] = seed
    return out


def _calc_dema_series(values, length):
    ema1 = _calc_ema_series(values, length)
    ema2 = _calc_ema_series(ema1, length)
    return [2.0 * a - b for a, b in zip(ema1, ema2)]


def _calc_rsi_last(closes, length=14):
    """Wilder's RMA-based RSI(14) matching TradingView ta.rsi."""
    n = len(closes)
    if n <= length:
        return None
    gains = []
    losses = []
    for i in range(1, n):
        diff = closes[i] - closes[i - 1]
        gains.append(diff if diff > 0 else 0.0)
        losses.append(-diff if diff < 0 else 0.0)
    avg_g = sum(gains[:length]) / length
    avg_l = sum(losses[:length]) / length
    for i in range(length, len(gains)):
        avg_g = (avg_g * (length - 1) + gains[i]) / length
        avg_l = (avg_l * (length - 1) + losses[i]) / length
    if avg_l == 0:
        return 100.0 if avg_g > 0 else 50.0
    rs = avg_g / avg_l
    return 100.0 - (100.0 / (1.0 + rs))


def _resample_monthly_closes(df):
    if df is None or df.empty or "Close" not in df.columns:
        return []
    sub = df.dropna(subset=["Close"])
    grouped = {}
    for dt, row in sub.iterrows():
        c = _safe_float(row["Close"])
        if c is not None and c > 0:
            ym = (dt.year, dt.month)
            grouped[ym] = c
    return [grouped[k] for k in sorted(grouped.keys())]


def compute_alphacore_signals(df, ohlcv_daily, weekly_ohlcv):
    """Exact Python replication of AlphaCore Momentum Indicator v4 Signals 1, 2, 3, 4, 5."""
    empty = {"ac1": False, "ac2": False, "ac3": False, "ac4": False, "ac5": False}
    n = len(ohlcv_daily)
    if n < 35:
        return empty

    opens = [b[0] for b in ohlcv_daily]
    highs = [b[1] for b in ohlcv_daily]
    closes = [b[3] for b in ohlcv_daily]
    vols = [b[4] for b in ohlcv_daily]

    dema20 = _calc_dema_series(closes, 20)
    basis = _calc_ema_series(closes, 30)

    ema12 = _calc_ema_series(closes, 12)
    ema26 = _calc_ema_series(closes, 26)
    macd_line = [a - b for a, b in zip(ema12, ema26)]
    sig_line = _calc_ema_series(macd_line, 9)

    macd_cross_active = False
    for i in range(1, n):
        if macd_line[i] > sig_line[i] and macd_line[i - 1] <= sig_line[i - 1]:
            macd_cross_active = True
        elif macd_line[i] < sig_line[i] and macd_line[i - 1] >= sig_line[i - 1]:
            macd_cross_active = False

    rsi_d = _calc_rsi_last(closes, 14)
    w_closes = [b[3] for b in weekly_ohlcv]
    rsi_w = _calc_rsi_last(w_closes, 14)
    m_closes = _resample_monthly_closes(df)
    rsi_m = _calc_rsi_last(m_closes, 14)

    rsi_pass = (
        (1 if (rsi_d is not None and rsi_d > 60.0) else 0)
        + (1 if (rsi_w is not None and rsi_w > 55.0) else 0)
        + (1 if (rsi_m is not None and rsi_m > 55.0) else 0)
    )
    rsi_cond = rsi_pass >= 2

    is_stage2_w = False
    if len(w_closes) >= 31:
        wma30_curr = sum(w_closes[-30:]) / 30.0
        wma30_prev = sum(w_closes[-31:-1]) / 30.0
        if wma30_prev > 0:
            w_slope_pct = ((wma30_curr - wma30_prev) / wma30_prev) * 100.0
            is_stage2_w = (w_closes[-1] > wma30_curr) and (w_slope_pct > 0.3)

    vol_slice = vols[-20:]
    avg_vol = sum(vol_slice) / 20.0
    var_vol = sum((v - avg_vol) ** 2 for v in vol_slice) / 20.0
    std_vol = math.sqrt(var_vol)
    last_vol = vols[-1]
    z_score = ((last_vol - avg_vol) / std_vol) if std_vol > 0 else 0.0
    vol_spike = z_score > 2.0

    vol_cond1 = vol_spike or (last_vol > avg_vol * 1.5)
    vol_cond2 = vol_spike or (last_vol > avg_vol * 1.25)
    vol_cond3 = vol_spike or (last_vol > avg_vol * 0.5)

    o_last, h_last, c_last = opens[-1], highs[-1], closes[-1]
    body_high = max(o_last, c_last)
    body_low = min(o_last, c_last)
    body_height = body_high - body_low
    upper_wick = h_last - body_high

    is_green = c_last > o_last
    small_upper_wick = (body_height > 0) and (upper_wick < body_height * 0.33)
    strong_bull_candle = is_green and small_upper_wick and vol_cond2
    strong_bull_above_basis = strong_bull_candle and (c_last > basis[-1])

    cross_above_basis = (c_last > basis[-1]) and (closes[-2] <= basis[-2])
    diamond_signal = is_green and small_upper_wick and cross_above_basis and vol_cond3

    price_above_20dema = c_last > dema20[-1]
    buy_signal = macd_cross_active and price_above_20dema and rsi_cond and vol_cond1
    final_buy = buy_signal and is_stage2_w

    ac1 = bool(diamond_signal and not final_buy)
    ac2 = bool(strong_bull_above_basis and not diamond_signal)
    ac3 = bool(final_buy and not strong_bull_candle and not diamond_signal)
    ac4 = bool(final_buy and strong_bull_candle)
    ac5 = bool(final_buy and diamond_signal)

    return {"ac1": ac1, "ac2": ac2, "ac3": ac3, "ac4": ac4, "ac5": ac5}


def compute_metrics_from_df(df):
    """Compute screener momentum, DMA stage, 52W high, and volume surge from a 1Y daily DataFrame."""
    if df is None or df.empty:
        return None

    if "Close" not in df.columns:
        return None
    sub = df.dropna(subset=["Close"])
    if len(sub) < 2:
        return None

    opens = [_safe_float(x) for x in (sub["Open"].tolist() if "Open" in sub.columns else sub["Close"].tolist())]
    closes = [_safe_float(x) for x in sub["Close"].tolist()]
    highs = [_safe_float(x) for x in (sub["High"].tolist() if "High" in sub.columns else closes)]
    lows = [_safe_float(x) for x in (sub["Low"].tolist() if "Low" in sub.columns else closes)]
    vols = [_safe_float(x) or 0.0 for x in (sub["Volume"].tolist() if "Volume" in sub.columns else [0.0] * len(closes))]

    ohlcv_daily = []
    bars = []
    for o, h, l, c, v in zip(opens, highs, lows, closes, vols):
        if c is not None and c > 0:
            o_val = o if (o and o > 0) else c
            h_val = h if (h and h > 0) else c
            l_val = l if (l and l > 0) else c
            ohlcv_daily.append((o_val, h_val, l_val, c, v))
            bars.append((c, h_val, l_val, v))

    weekly_ohlcv = resample_weekly_ohlcv(sub)
    sig_d = compute_avs_b1_signal(ohlcv_daily)
    sig_w = compute_avs_b1_signal(weekly_ohlcv)
    ac_sigs = compute_alphacore_signals(sub, ohlcv_daily, weekly_ohlcv)

    n = len(bars)
    if n < 2:
        return None

    ltp = bars[-1][0]
    prev_close = bars[-2][0]

    def pct_from_lookback(lb):
        if n <= lb:
            return None
        base = bars[max(0, n - 1 - lb)][0]
        return round(((ltp - base) / base) * 100.0, 2) if base > 0 else None

    chg1d = round(((ltp - prev_close) / prev_close) * 100.0, 2) if prev_close > 0 else None
    chg1w = pct_from_lookback(5)
    chg1m = pct_from_lookback(21)
    chg3m = pct_from_lookback(63)
    chg6m = pct_from_lookback(126)
    bars_1y = bars[-252:] if n > 252 else bars
    chg1y = round(((ltp - bars_1y[0][0]) / bars_1y[0][0]) * 100.0, 2) if (len(bars_1y) >= 180 and bars_1y[0][0] > 0) else None

    high52w = max(b[1] for b in bars_1y)
    low52w = min(b[2] for b in bars_1y)
    pct_off_52wh = round(((ltp - high52w) / high52w) * 100.0, 2) if high52w > 0 else None

    def avg_close(length):
        if n < length:
            return None
        return sum(b[0] for b in bars[n - length:]) / length

    sma50 = avg_close(50)
    sma200 = avg_close(min(200, n)) if n >= 120 else None

    golden_cross = False
    death_cross = False
    gc_days_ago = None
    dc_days_ago = None
    crossover_status = ""
    if n >= 201:
        for lookback_d in range(0, min(15, n - 200)):
            idx_curr = n - 1 - lookback_d
            idx_prev = idx_curr - 1
            s50_curr = sum(b[0] for b in bars[idx_curr - 49:idx_curr + 1]) / 50.0
            s200_curr = sum(b[0] for b in bars[idx_curr - 199:idx_curr + 1]) / 200.0
            s50_prev = sum(b[0] for b in bars[idx_prev - 49:idx_prev + 1]) / 50.0
            s200_prev = sum(b[0] for b in bars[idx_prev - 199:idx_prev + 1]) / 200.0

            if gc_days_ago is None and s50_curr > s200_curr and s50_prev <= s200_prev:
                gc_days_ago = lookback_d
                if lookback_d <= 5:
                    golden_cross = True
            if dc_days_ago is None and s50_curr < s200_curr and s50_prev >= s200_prev:
                dc_days_ago = lookback_d
                if lookback_d <= 5:
                    death_cross = True

        if golden_cross:
            crossover_status = "Golden Cross"
        elif death_cross:
            crossover_status = "Death Cross"
        elif sma50 and sma200:
            crossover_status = "50 > 200" if sma50 > sma200 else "50 < 200"

    w_closes = [b[3] for b in weekly_ohlcv]
    w_n = len(w_closes)
    w_ma30_series = [None] * w_n
    for wi in range(w_n):
        if wi >= 29:
            w_ma30_series[wi] = sum(w_closes[wi - 29:wi + 1]) / 30.0

    wk_order = {}
    daily_dates_clean = []
    for dt, row in sub.iterrows():
        c = _safe_float(row["Close"])
        if c is not None and c > 0:
            yr, wk, _ = dt.isocalendar()
            if (yr, wk) not in wk_order:
                wk_order[(yr, wk)] = len(wk_order)
            daily_dates_clean.append((dt.strftime("%Y-%m-%d"), c, wk_order[(yr, wk)]))

    n_clean = len(daily_dates_clean)
    d_ma30 = [None] * n_clean
    d_ma50 = [None] * n_clean
    for di in range(n_clean):
        wi = daily_dates_clean[di][2]
        if 0 <= wi < w_n:
            d_ma30[di] = w_ma30_series[wi]
        if di >= 49:
            d_ma50[di] = sum(daily_dates_clean[k][1] for k in range(di - 49, di + 1)) / 50.0

    w_slope_up_by_wk = [False] * w_n
    w_slope_down_by_wk = [False] * w_n
    for wi in range(1, w_n):
        if w_ma30_series[wi] is not None and w_ma30_series[wi - 1] is not None:
            if w_ma30_series[wi] > w_ma30_series[wi - 1]:
                w_slope_up_by_wk[wi] = True
            elif w_ma30_series[wi] < w_ma30_series[wi - 1]:
                w_slope_down_by_wk[wi] = True

    def _pine_stage_at_bar(di):
        if di < 1 or di >= n_clean:
            return None
        c_now = daily_dates_clean[di][1]
        c_prev = daily_dates_clean[di - 1][1]
        wi_now = daily_dates_clean[di][2]
        m30_now = d_ma30[di]
        m50_now = d_ma50[di]
        m50_prev = d_ma50[di - 1]
        if m30_now is None or m50_now is None or m50_prev is None:
            return None

        ma30_slope_up = w_slope_up_by_wk[wi_now] if 0 <= wi_now < w_n else False
        ma30_slope_down = w_slope_down_by_wk[wi_now] if 0 <= wi_now < w_n else False
        crossunder_50 = (c_now < m50_now) and (c_prev >= m50_prev)

        if (c_now > m30_now) and (c_now > m50_now) and ma30_slope_up:
            return "Stage 2"

        if (c_now > m30_now * 0.95 and c_now < m30_now * 1.05) and (not ma30_slope_up) and (not ma30_slope_down):
            return "Stage 1 / Base"

        if ((c_now < m50_now) or crossunder_50) and (c_now > m30_now * 0.97 and c_now < m30_now * 1.03) and (not ma30_slope_up):
            return "Stage 3 / Top"

        if (c_now < m30_now) and ma30_slope_down:
            return "Downtrend"

        return "Mixed"

    stage = "Mixed"
    stage2_days = 0
    stage2_weeks = 0.0
    stage2_since = None

    latest_p_stage = _pine_stage_at_bar(n_clean - 1) if n_clean >= 51 else None
    if latest_p_stage:
        stage = latest_p_stage

    if stage == "Stage 2" and n_clean >= 51:
        day_streak = 0
        earliest_date = None
        for di in range(n_clean - 1, 0, -1):
            if _pine_stage_at_bar(di) == "Stage 2":
                day_streak += 1
                earliest_date = daily_dates_clean[di][0]
            else:
                break
        stage2_days = day_streak
        stage2_weeks = round(day_streak / 5.0, 1)
        stage2_since = earliest_date

    vol_ratio = None
    last_vol = bars[-1][3]
    if n >= 21 and last_vol > 0:
        avg_v = sum(b[3] for b in bars[n - 21:n - 1]) / 20.0
        if avg_v > 0:
            vol_ratio = round(last_vol / avg_v, 2)

    rs_raw = round(
        (chg1m or 0.0) * 0.20 + (chg3m or 0.0) * 0.40 + (chg6m or 0.0) * 0.20 + (chg1y or 0.0) * 0.20,
        2,
    )

    return {
        "ltp": round(ltp, 2),
        "prevClose": round(prev_close, 2),
        "chg1D": chg1d,
        "chg1W": chg1w,
        "chg1M": chg1m,
        "chg3M": chg3m,
        "chg6M": chg6m,
        "chg1Y": chg1y,
        "high52W": round(high52w, 2),
        "low52W": round(low52w, 2),
        "pctFrom52WH": pct_off_52wh,
        "sma50": round(sma50, 2) if sma50 else None,
        "sma200": round(sma200, 2) if sma200 else None,
        "goldenCross": golden_cross,
        "deathCross": death_cross,
        "gcDaysAgo": gc_days_ago,
        "dcDaysAgo": dc_days_ago,
        "crossoverStatus": crossover_status,
        "stage": stage,
        "stage2Days": stage2_days,
        "stage2Weeks": stage2_weeks,
        "stage2Since": stage2_since,
        "volRatio": vol_ratio,
        "rsRaw": rs_raw,
        "sigD": sig_d,
        "sigW": sig_w,
        "ac1": ac_sigs["ac1"],
        "ac2": ac_sigs["ac2"],
        "ac3": ac_sigs["ac3"],
        "ac4": ac_sigs["ac4"],
        "ac5": ac_sigs["ac5"],
    }


def _extract_ticker_df(raw_df, ns):
    """Safely extract a single ticker's DataFrame across all yfinance MultiIndex layouts."""
    if raw_df is None or raw_df.empty:
        return None
    if hasattr(raw_df.columns, "levels") and len(raw_df.columns.levels) > 1:
        lvl0 = raw_df.columns.get_level_values(0)
        if ns in lvl0:
            return raw_df[ns]
        lvl1 = raw_df.columns.get_level_values(1)
        if ns in lvl1:
            return raw_df.xs(ns, axis=1, level=1)
        return None
    return raw_df


def fetch_batch_deep_scan(symbols):
    """Fetch 1Y daily OHLCV for a batch of NSE symbols with polite threading & retry on empty."""
    if yf is None:
        return {}, "yfinance not installed. Run: pip install yfinance"

    now = time.time()
    results = {}
    to_fetch = []
    for sym in symbols:
        cached = DEEPSCAN_CACHE.get(sym)
        if cached and (now - cached["ts"] < DEEPSCAN_TTL_SECONDS):
            results[sym] = cached["data"]
        else:
            to_fetch.append(sym)

    if not to_fetch:
        return results, None

    ns_tickers = [f"{s}.NS" for s in to_fetch]
    raw_df = None
    last_err = None

    for attempt in range(2):
        try:
            raw_df = yf.download(
                tickers=ns_tickers if len(ns_tickers) > 1 else ns_tickers[0],
                period="3y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=4,
                progress=False,
            )
            if raw_df is not None and not raw_df.empty:
                break
        except Exception as exc:
            last_err = str(exc)
        if attempt == 0:
            time.sleep(2.5)

    if raw_df is None or raw_df.empty:
        print(f"[Bridge] /deep-scan batch of {len(to_fetch)} returned empty (err={last_err})")
        return results, last_err

    ok_count = 0
    for sym, ns in zip(to_fetch, ns_tickers):
        try:
            sub_df = _extract_ticker_df(raw_df, ns)
            metrics = compute_metrics_from_df(sub_df)
            if metrics:
                DEEPSCAN_CACHE[sym] = {"ts": now, "data": metrics}
                results[sym] = metrics
                ok_count += 1
        except Exception:
            continue

    print(f"[Bridge] /deep-scan fetched {ok_count}/{len(to_fetch)} new (total returned {len(results)})")
    return results, None


def fetch_single_fundamental(symbol):
    sym = symbol.strip().upper()
    if not sym:
        return sym, None

    now = time.time()
    cached = FUNDAMENTALS_CACHE.get(sym)
    if cached and (now - cached["ts"] < CACHE_TTL_SECONDS):
        return sym, cached["data"]

    if yf is None:
        return sym, {"error": "yfinance not installed. Run: pip install yfinance"}

    try:
        ticker = yf.Ticker(f"{sym}.NS")
        info = ticker.info or {}
        mcap_raw = info.get("marketCap")
        mcap_cr = round(mcap_raw / 1e7, 2) if isinstance(mcap_raw, (int, float)) and mcap_raw > 0 else None
        sector = info.get("sector") or ""
        industry = info.get("industry") or ""
        data = {
            "symbol": sym,
            "marketCapCr": mcap_cr,
            "capTier": classify_cap_tier(mcap_cr),
            "sector": sector,
            "industry": industry,
        }
        FUNDAMENTALS_CACHE[sym] = {"ts": now, "data": data}
        return sym, data
    except Exception as exc:
        return sym, {"symbol": sym, "marketCapCr": None, "capTier": "", "sector": "", "industry": "", "error": str(exc)}


AI_RESEARCH_CACHE = {}
AI_CACHE_TTL_SECONDS = 900  # 15 minutes per symbol + prompt bucket


def _fetch_stock_ai_context(sym):
    """Collect rich fundamentals, price history stats & recent news for a ticker via yfinance (cached 15m)."""
    now = time.time()
    cached = AI_RESEARCH_CACHE.get(f"ctx::{sym}")
    if cached and (now - cached["ts"] < AI_CACHE_TTL_SECONDS):
        return cached["data"]

    ctx = {
        "symbol": sym,
        "companyName": "",
        "sector": "",
        "industry": "",
        "marketCapCr": None,
        "pe": None,
        "forwardPE": None,
        "pb": None,
        "trailingEps": None,
        "roePct": None,
        "operatingMarginPct": None,
        "profitMarginPct": None,
        "revenueGrowthPct": None,
        "earningsGrowthPct": None,
        "debtToEquity": None,
        "dividendYieldPct": None,
        "week52High": None,
        "week52Low": None,
        "dma50": None,
        "dma200": None,
        "businessSummary": "",
        "news": [],
    }
    if yf is None:
        return ctx

    try:
        t = yf.Ticker(f"{sym}.NS")
        info = {}
        try:
            info = t.info or {}
        except Exception:
            info = {}

        ctx["companyName"] = info.get("longName") or info.get("shortName") or ""
        ctx["sector"] = info.get("sector") or ""
        ctx["industry"] = info.get("industry") or ""
        mcap_raw = _safe_float(info.get("marketCap"))
        ctx["marketCapCr"] = round(mcap_raw / 1e7, 2) if (mcap_raw and mcap_raw > 0) else None
        ctx["pe"] = _safe_float(info.get("trailingPE"))
        ctx["forwardPE"] = _safe_float(info.get("forwardPE"))
        ctx["pb"] = _safe_float(info.get("priceToBook"))
        ctx["trailingEps"] = _safe_float(info.get("trailingEps"))

        roe_raw = _safe_float(info.get("returnOnEquity"))
        ctx["roePct"] = round(roe_raw * 100.0, 2) if roe_raw is not None else None
        opm_raw = _safe_float(info.get("operatingMargins"))
        ctx["operatingMarginPct"] = round(opm_raw * 100.0, 2) if opm_raw is not None else None
        pm_raw = _safe_float(info.get("profitMargins"))
        ctx["profitMarginPct"] = round(pm_raw * 100.0, 2) if pm_raw is not None else None
        rg_raw = _safe_float(info.get("revenueGrowth"))
        ctx["revenueGrowthPct"] = round(rg_raw * 100.0, 2) if rg_raw is not None else None
        eg_raw = _safe_float(info.get("earningsGrowth"))
        ctx["earningsGrowthPct"] = round(eg_raw * 100.0, 2) if eg_raw is not None else None
        ctx["debtToEquity"] = _safe_float(info.get("debtToEquity"))
        dy_raw = _safe_float(info.get("dividendYield"))
        ctx["dividendYieldPct"] = round(dy_raw * 100.0, 2) if dy_raw is not None else None

        summary = (info.get("longBusinessSummary") or "").strip()
        if summary:
            ctx["businessSummary"] = summary[:420] + ("..." if len(summary) > 420 else "")

        hist = None
        try:
            hist = t.history(period="1y", interval="1d", auto_adjust=True)
        except Exception:
            hist = None
        if hist is not None and not hist.empty and "Close" in hist.columns:
            closes = [x for x in (_safe_float(v) for v in hist["Close"].tolist()) if x and x > 0]
            highs = [x for x in (_safe_float(v) for v in (hist["High"].tolist() if "High" in hist.columns else hist["Close"].tolist())) if x and x > 0]
            lows = [x for x in (_safe_float(v) for v in (hist["Low"].tolist() if "Low" in hist.columns else hist["Close"].tolist())) if x and x > 0]
            if highs:
                ctx["week52High"] = round(max(highs), 2)
            if lows:
                ctx["week52Low"] = round(min(lows), 2)
            if len(closes) >= 50:
                ctx["dma50"] = round(sum(closes[-50:]) / 50.0, 2)
            if len(closes) >= 200:
                ctx["dma200"] = round(sum(closes[-200:]) / 200.0, 2)

        raw_news = []
        try:
            raw_news = getattr(t, "news", None) or []
        except Exception:
            raw_news = []
        headlines = []
        for item in raw_news[:6]:
            content = item.get("content") if isinstance(item, dict) else None
            title = (content.get("title") if isinstance(content, dict) else None) or (item.get("title") if isinstance(item, dict) else "")
            pub = (content.get("pubDate") if isinstance(content, dict) else None) or ""
            if title:
                headlines.append(f"{title} ({pub[:10]})" if pub else title)
        ctx["news"] = headlines
    except Exception:
        pass

    AI_RESEARCH_CACHE[f"ctx::{sym}"] = {"ts": now, "data": ctx}
    return ctx


def run_gemini_stock_research(symbol, question, metrics=None):
    """Call Gemini REST API with grounded screener + rich fundamental context."""
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        return None, "GEMINI_API_KEY is not set in Render Environment variables."

    sym = (symbol or "").strip().upper()
    q_text = (question or "").strip() or "Provide a structured technical, momentum, and fundamental research breakdown with key levels and risks."
    m = metrics if isinstance(metrics, dict) else {}

    q_hash = abs(hash(q_text.lower())) % 100000
    cache_key = f"ans::{sym}::{q_hash}"
    now = time.time()
    cached = AI_RESEARCH_CACHE.get(cache_key)
    if cached and (now - cached["ts"] < AI_CACHE_TTL_SECONDS):
        return cached["data"], None

    extra_ctx = _fetch_stock_ai_context(sym) if sym else {}
    model_name = (os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash").strip()
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"

    system_prompt = (
        "You are a sharp, institutional equity research analyst for TECHOMENT. "
        "Write thorough, clear, well-structured research in markdown with **Bold Headings** and concise bullet points. "
        "Always include: (1) **Snapshot & Trend Context**, (2) **Fundamentals & Valuation**, (3) **Catalysts & Key Risks**, "
        "and (4) **Risk / Stop-Loss Perspective**. "
        "Use exact numbers from the provided screener and fundamental context whenever available. "
        "If a specific ratio or headline is null/missing in the context, use your domain knowledge of the company/sector while clearly labeling what came from live context vs. general knowledge—never output vague half-sentences. "
        "End with a concise research disclaimer (not personalized investment advice)."
    )

    user_prompt = (
        f"Stock Symbol: {sym or 'General Market'}\n"
        f"Screener & Technical Metrics: {json.dumps(m, default=str)}\n"
        f"Fundamentals, Moving Averages & News Context: {json.dumps(extra_ctx, default=str)}\n\n"
        f"User Question: {q_text}"
    )

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.35, "maxOutputTokens": 1400},
    }

    last_err = None
    for attempt in range(2):
        try:
            resp = requests.post(
                endpoint,
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=75,
            )
            body = resp.json() if resp.content else {}
            if not resp.ok:
                err_detail = (body.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    last_err = f"Gemini API error: {err_detail}"
                    time.sleep(1.5)
                    continue
                return None, f"Gemini API error: {err_detail}"

            candidates = body.get("candidates") or []
            parts = (((candidates[0] if candidates else {}).get("content") or {}).get("parts")) or []
            answer_text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")).strip()
            if not answer_text:
                return None, "Gemini returned an empty response."

            AI_RESEARCH_CACHE[cache_key] = {"ts": now, "data": answer_text}
            return answer_text, None
        except Exception as exc:
            last_err = f"Failed to reach Gemini API: {exc}"
            if attempt == 0:
                time.sleep(1.5)
                continue
            return None, last_err

    return None, last_err or "Failed to reach Gemini API."


class BridgeHandler(BaseHTTPRequestHandler):
    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Mirae-Version")

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def _parse_symbols(self, query_params):
        raw_syms = query_params.get("symbols", []) + query_params.get("symbol", [])
        symbols = []
        for entry in raw_syms:
            for part in entry.split(","):
                s = part.strip().upper()
                if s and s not in symbols:
                    symbols.append(s)
        return symbols

    def _send_json(self, code, obj):
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def _handle_fundamentals(self, query_params):
        symbols = self._parse_symbols(query_params)
        if not symbols:
            self._send_json(400, {"status": "error", "message": "Pass ?symbols=RELIANCE,TCS"})
            return

        results = {}
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(fetch_single_fundamental, s) for s in symbols]
            for fut in as_completed(futures):
                sym, data = fut.result()
                if data is not None:
                    results[sym] = data

        self._send_json(200, {"status": "success", "data": results})

    def _handle_deep_scan(self, query_params):
        symbols = self._parse_symbols(query_params)
        if not symbols:
            self._send_json(400, {"status": "error", "message": "Pass ?symbols=RELIANCE,TCS"})
            return

        results, err = fetch_batch_deep_scan(symbols)
        if err and not results:
            self._send_json(500, {"status": "error", "message": err})
            return
        self._send_json(200, {"status": "success", "data": results, "count": len(results)})

    def _handle_index_sentiment(self, query_params):
        try:
            days = max(1, min(90, int((query_params.get("days") or ["15"])[0])))
        except Exception:
            days = 15
        try:
            weeks = max(1, min(52, int((query_params.get("weeks") or ["12"])[0])))
        except Exception:
            weeks = 12
        force = str((query_params.get("force") or ["0"])[0]).lower() in ("1", "true", "yes")

        data, err = compute_index_sentiment(days=days, weeks=weeks, force=force)
        if err and not data:
            self._send_json(500, {"status": "error", "message": err})
            return
        self._send_json(200, {"status": "success", "data": data})

    def _proxy_mstock(self, method):
        target_url = f"{MSTOCK_UPSTREAM}{self.path}"
        req_headers = {}
        for h in ("Authorization", "Content-Type", "X-Mirae-Version"):
            val = self.headers.get(h)
            if val:
                req_headers[h] = val

        body = None
        if method in ("POST", "PUT"):
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            if content_len > 0:
                body = self.rfile.read(content_len)

        try:
            resp = requests.request(method, target_url, headers=req_headers, data=body, timeout=25)
            self.send_response(resp.status_code)
            self._send_cors_headers()
            ctype = resp.headers.get("Content-Type", "application/json")
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(resp.content)
        except Exception as exc:
            self._send_json(502, {"status": "error", "message": f"Bridge upstream error: {exc}"})

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, {
                "status": "ok",
                "yfinance": yf is not None,
                "deepScan": True,
                "indexSentiment": True,
                "version": 13, "aiResearch": True,
            })
            return
        if parsed.path == "/fundamentals":
            self._handle_fundamentals(parse_qs(parsed.query))
            return
        if parsed.path == "/deep-scan":
            self._handle_deep_scan(parse_qs(parsed.query))
            return
        if parsed.path == "/index-sentiment":
            self._handle_index_sentiment(parse_qs(parsed.query))
            return
        self._proxy_mstock("GET")

    def _handle_ai_research(self):
        content_len = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"status": "error", "message": "Invalid JSON request body"})
            return

        symbol = (data.get("symbol") or "").strip().upper()
        question = (data.get("question") or "").strip()
        metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}

        answer, err = run_gemini_stock_research(symbol=symbol, question=question, metrics=metrics)
        if err:
            self._send_json(502, {"status": "error", "message": err})
            return
        self._send_json(200, {"status": "success", "symbol": symbol, "answer": answer})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/ai-research":
            self._handle_ai_research()
            return
        self._proxy_mstock("POST")

    def log_message(self, fmt, *args):
        print(f"[Bridge] {self.address_string()} - {fmt % args}")


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), BridgeHandler)
    print(f"Techoment m.Stock, Fundamentals, Deep-Scan & Index-Sentiment Bridge (v13) running on http://{HOST}:{PORT}")
    if yf is None:
        print("WARNING: yfinance is not installed. Run: pip install yfinance")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBridge stopped.")
        server.server_close()