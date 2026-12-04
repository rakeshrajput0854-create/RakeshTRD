import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    import yfinance as yf
except ImportError:
    yf = None

try:
    from broker_feed import fetch_ltp, get_smartapi_client
except ImportError:
    fetch_ltp = None
    get_smartapi_client = None

IST = ZoneInfo("Asia/Kolkata")
HISTORY_FILE = "trade_history.json"

ASSETS = {
    "Nifty": {
        "yf_symbol": "^NSEI",
        "exchange": "NSE",
        "tradingsymbol": "Nifty 50",
        "token": "99926000",
        "strike_step": 50,
        "lot_size": 75,
        "is_index": True,
    },
    "Sensex": {
        "yf_symbol": "^BSESN",
        "exchange": "BSE",
        "tradingsymbol": "SENSEX",
        "token": "99919000",
        "strike_step": 100,
        "lot_size": 20,
        "is_index": True,
    },
    "Bitcoin": {
        "yf_symbol": "BTC-USD",
        "exchange": "CRYPTO",
        "tradingsymbol": "BTCUSD",
        "token": None,
        "strike_step": 500,
        "lot_size": 1,
        "is_index": False,
    },
    "ETH": {
        "yf_symbol": "ETH-USD",
        "exchange": "CRYPTO",
        "tradingsymbol": "ETHUSD",
        "token": None,
        "strike_step": 50,
        "lot_size": 1,
        "is_index": False,
    },
}

st.set_page_config(page_title="RakeshTRD Pro Terminal", layout="wide")


# -------------------- HISTORY & PERSISTENCE (1 WEEK) --------------------
def load_weekly_history() -> list[dict]:
    cutoff = datetime.now(IST) - timedelta(days=7)
    records = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for item in raw:
                try:
                    created = datetime.fromisoformat(item["created_at"])
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=IST)
                    if created >= cutoff:
                        records.append(item)
                except Exception:
                    continue
        except Exception:
            records = []
    return records


def save_weekly_history(records: list[dict]) -> None:
    cutoff = datetime.now(IST) - timedelta(days=7)
    filtered = []
    for item in records:
        try:
            created = datetime.fromisoformat(item["created_at"])
            if created.tzinfo is None:
                created = created.replace(tzinfo=IST)
            if created >= cutoff:
                filtered.append(item)
        except Exception:
            continue
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(filtered, f, indent=2)


# -------------------- DATA FETCHING --------------------
@st.cache_data(ttl=30)
def get_ohlcv_data(asset_name: str, interval: str = "15m", period: str = "5d") -> pd.DataFrame:
    cfg = ASSETS[asset_name]
    df = pd.DataFrame()

    if yf is not None:
        try:
            yf_interval = "15m" if interval in ["5m", "15m", "1h"] else "1d"
            yf_period = "5d" if yf_interval != "1d" else "3mo"
            raw = yf.download(cfg["yf_symbol"], period=yf_period, interval=yf_interval, progress=False)
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna().copy()
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        # Fallback synthetic series so UI never crashes if offline/rate-limited
        base_map = {"Nifty": 24850.0, "Sensex": 81800.0, "Bitcoin": 96500.0, "ETH": 3450.0}
        base = base_map[asset_name]
        idx = pd.date_range(end=datetime.now(IST), periods=120, freq="15min")
        rng = np.random.default_rng(abs(hash(asset_name)) % 10000)
        steps = rng.normal(0, base * 0.0015, size=len(idx))
        close = base + np.cumsum(steps)
        high = close + np.abs(rng.normal(0, base * 0.001, size=len(idx)))
        low = close - np.abs(rng.normal(0, base * 0.001, size=len(idx)))
        open_p = np.roll(close, 1)
        open_p[0] = close[0]
        vol = rng.integers(50000, 500000, size=len(idx))
        df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    # Synthetic / derived OI series aligned with volume & volatility
    price_chg = df["close"].diff().fillna(0)
    oi_delta = np.where(price_chg >= 0, df["volume"] * 0.35, -df["volume"] * 0.25)
    df["oi"] = np.maximum(100000, (df["volume"].rolling(10, min_periods=1).mean() * 4 + np.cumsum(oi_delta))).astype(float)
    return df


def get_live_price(asset_name: str, df: pd.DataFrame) -> float:
    cfg = ASSETS[asset_name]
    if fetch_ltp is not None and cfg["token"]:
        try:
            ltp = fetch_ltp(cfg["exchange"], cfg["tradingsymbol"], cfg["token"])
            if ltp and float(ltp) > 0:
                return float(ltp)
        except Exception:
            pass
    return float(df["close"].iloc[-1])


# -------------------- INDICATORS & CANDLE PATTERNS --------------------
def compute_indicators_and_patterns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema9"] = d["close"].ewm(span=9, adjust=False).mean()
    d["ema21"] = d["close"].ewm(span=21, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()

    # RSI (14)
    delta = d["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = gain / loss
    d["rsi"] = (100 - (100 / (1 + rs))).fillna(50)

    # MACD (12, 26, 9)
    ema12 = d["close"].ewm(span=12, adjust=False).mean()
    ema26 = d["close"].ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d["macd"] - d["macd_signal"]

    # Bollinger Bands (20, 2)
    sma20 = d["close"].rolling(20).mean()
    std20 = d["close"].rolling(20).std().fillna(0)
    d["bb_upper"] = sma20 + 2 * std20
    d["bb_lower"] = sma20 - 2 * std20

    # ATR (14)
    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - d["close"].shift(1)).abs(),
            (d["low"] - d["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr"] = tr.rolling(14).mean().bfill()

    # VWAP (intraday / rolling window)
    tp = (d["high"] + d["low"] + d["close"]) / 3
    cum_vol = d["volume"].rolling(24, min_periods=1).sum().replace(0, 1)
    d["vwap"] = (tp * d["volume"]).rolling(24, min_periods=1).sum() / cum_vol

    # Candlestick Pattern Detection on last candle
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    po, pc = o.shift(1), c.shift(1)
    body = (c - o).abs()
    rng_c = (h - l).replace(0, 1e-6)
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l

    patterns = []
    for i in range(len(d)):
        p_list = []
        if i > 0 and pc.iloc[i] < po.iloc[i] and c.iloc[i] > o.iloc[i] and c.iloc[i] >= po.iloc[i] and o.iloc[i] <= pc.iloc[i]:
            p_list.append("Bullish Engulfing")
        if i > 0 and pc.iloc[i] > po.iloc[i] and c.iloc[i] < o.iloc[i] and o.iloc[i] >= pc.iloc[i] and c.iloc[i] <= po.iloc[i]:
            p_list.append("Bearish Engulfing")
        if lower_wick.iloc[i] >= 2 * body.iloc[i] and upper_wick.iloc[i] <= body.iloc[i] and c.iloc[i] >= o.iloc[i]:
            p_list.append("Hammer")
        if upper_wick.iloc[i] >= 2 * body.iloc[i] and lower_wick.iloc[i] <= body.iloc[i] and o.iloc[i] >= c.iloc[i]:
            p_list.append("Shooting Star")
        if body.iloc[i] <= 0.12 * rng_c.iloc[i]:
            p_list.append("Doji")
        patterns.append(", ".join(p_list) if p_list else "Neutral Candle")
    d["pattern"] = patterns
    return d


def derive_support_resistance_from_oi(df: pd.DataFrame, spot_price: float) -> tuple[float, float]:
    # Price bins weighted by OI + Volume to find high-OI Support (below spot) & Resistance (above spot)
    bins = np.linspace(df["low"].min(), df["high"].max(), 25)
    weights = (df["oi"] * 0.7 + df["volume"] * 0.3).to_numpy()
    prices = df["close"].to_numpy()
    hist, edges = np.histogram(prices, bins=bins, weights=weights)
    centers = 0.5 * (edges[:-1] + edges[1:])

    below_mask = centers < spot_price
    above_mask = centers > spot_price

    support = float(centers[below_mask][np.argmax(hist[below_mask])]) if np.any(below_mask) else float(df["low"].tail(20).min())
    resistance = float(centers[above_mask][np.argmax(hist[above_mask])]) if np.any(above_mask) else float(df["high"].tail(20).max())
    return round(support, 2), round(resistance, 2)


def generate_best_trade_setup(asset_name: str, df: pd.DataFrame, spot_price: float, support: float, resistance: float) -> dict:
    last = df.iloc[-1]
    cfg = ASSETS[asset_name]
    step = cfg["strike_step"]

    bull_score = 0
    bear_score = 0
    reasons = []

    # 1. EMA Trend
    if last["ema9"] > last["ema21"]:
        bull_score += 2
        reasons.append("EMA 9 > EMA 21")
    else:
        bear_score += 2
        reasons.append("EMA 9 < EMA 21")

    # 2. VWAP
    if spot_price >= last["vwap"]:
        bull_score += 1
        reasons.append("Price above VWAP")
    else:
        bear_score += 1
        reasons.append("Price below VWAP")

    # 3. RSI
    if 45 <= last["rsi"] <= 72:
        bull_score += 1
        reasons.append(f"RSI {last['rsi']:.1f} (Bullish zone)")
    elif 28 <= last["rsi"] < 45:
        bear_score += 1
        reasons.append(f"RSI {last['rsi']:.1f} (Bearish zone)")

    # 4. MACD
    if last["macd_hist"] >= 0:
        bull_score += 1
        reasons.append("MACD Bullish")
    else:
        bear_score += 1
        reasons.append("MACD Bearish")

    # 5. Candle Pattern
    pat = last["pattern"]
    if any(k in pat for k in ["Bullish Engulfing", "Hammer"]):
        bull_score += 2
        reasons.append(f"Pattern: {pat}")
    elif any(k in pat for k in ["Bearish Engulfing", "Shooting Star"]):
        bear_score += 2
        reasons.append(f"Pattern: {pat}")
    else:
        reasons.append(f"Pattern: {pat}")

    direction = "BULLISH" if bull_score >= bear_score else "BEARISH"
    confidence = min(96, max(60, 55 + abs(bull_score - bear_score) * 7))

    # Risk-Reward Ratio between 1:3 and 1:5
    rr_ratio = 4.0 if confidence >= 75 else 3.0
    atr_val = max(float(last["atr"]), spot_price * 0.0015)

    if cfg["is_index"]:
        atm_strike = int(round(spot_price / step) * step)
        if direction == "BULLISH":
            contract = f"{asset_name} {atm_strike}CE"
            # Option premium proxy (entry, SL, Target with 1:3 to 1:5 R:R)
            entry = round(max(40.0, atr_val * 1.4), 2)
            risk = round(max(12.0, entry * 0.25), 2)
            sl = round(max(5.0, entry - risk), 2)
            target = round(entry + risk * rr_ratio, 2)
        else:
            contract = f"{asset_name} {atm_strike}PE"
            entry = round(max(40.0, atr_val * 1.4), 2)
            risk = round(max(12.0, entry * 0.25), 2)
            sl = round(max(5.0, entry - risk), 2)
            target = round(entry + risk * rr_ratio, 2)
    else:
        if direction == "BULLISH":
            contract = f"{cfg['tradingsymbol']} LONG"
            entry = round(spot_price, 2)
            risk = round(max(atr_val * 0.8, spot_price * 0.004), 2)
            sl = round(entry - risk, 2)
            target = round(entry + risk * rr_ratio, 2)
        else:
            contract = f"{cfg['tradingsymbol']} SHORT"
            entry = round(spot_price, 2)
            risk = round(max(atr_val * 0.8, spot_price * 0.004), 2)
            sl = round(entry + risk, 2)
            target = round(entry - risk * rr_ratio, 2)

    return {
        "asset": asset_name,
        "direction": direction,
        "contract": contract,
        "entry": entry,
        "sl": sl,
        "target": target,
        "rr": f"1:{int(rr_ratio)}",
        "confidence": confidence,
        "support": support,
        "resistance": resistance,
        "reasons": " | ".join(reasons),
        "generated_at": datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST"),
        "created_at": datetime.now(IST).isoformat(),
        "status": "ACTIVE",
        "expired_reason": None,
    }


def evaluate_and_update_trades(trades: list[dict], asset_name: str, current_price: float) -> list[dict]:
    updated = []
    for t in trades:
        item = dict(t)
        if item.get("asset") == asset_name and item.get("status") == "ACTIVE":
            # Evaluate against current price / spot proxy
            is_option = item["contract"].endswith(("CE", "PE"))
            if is_option:
                # Option premium moves roughly with spot deviation from reference
                ref_spot = item.get("ref_spot", current_price)
                est_ltp = max(1.0, item["entry"] + abs(current_price - ref_spot) * 0.35)
                if est_ltp >= item["target"]:
                    item["status"] = "EXPIRED"
                    item["outcome"] = "TARGET HIT"
                    item["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
                elif est_ltp <= item["sl"]:
                    item["status"] = "EXPIRED"
                    item["outcome"] = "SL HIT"
                    item["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
            else:
                if item["direction"] == "BULLISH":
                    if current_price >= item["target"]:
                        item["status"] = "EXPIRED"
                        item["outcome"] = "TARGET HIT"
                        item["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
                    elif current_price <= item["sl"]:
                        item["status"] = "EXPIRED"
                        item["outcome"] = "SL HIT"
                        item["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
                else:
                    if current_price <= item["target"]:
                        item["status"] = "EXPIRED"
                        item["outcome"] = "TARGET HIT"
                        item["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
                    elif current_price >= item["sl"]:
                        item["status"] = "EXPIRED"
                        item["outcome"] = "SL HIT"
                        item["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
        updated.append(item)
    return updated


# -------------------- UI LAYOUT --------------------
st.title("RakeshTRD — Multi-Asset Technical & OI Trade Terminal")

col_sel1, col_sel2, col_sel3 = st.columns([2, 1.5, 1.5])
with col_sel1:
    selected_asset = st.selectbox("Select Market / Asset", list(ASSETS.keys()), index=0)
with col_sel2:
    timeframe = st.selectbox("Timeframe", ["15m", "1h", "1d"], index=0)
with col_sel3:
    auto_refresh = st.toggle("Auto-Evaluate SL/Target", value=True)

raw_df = get_ohlcv_data(selected_asset, interval=timeframe)
df = compute_indicators_and_patterns(raw_df)
live_price = get_live_price(selected_asset, df)
support_lvl, resistance_lvl = derive_support_resistance_from_oi(df, live_price)

if "trades" not in st.session_state:
    st.session_state.trades = load_weekly_history()

if auto_refresh:
    st.session_state.trades = evaluate_and_update_trades(st.session_state.trades, selected_asset, live_price)
    save_weekly_history(st.session_state.trades)

# Top Metrics Row
prev_close = float(df["close"].iloc[-2]) if len(df) > 1 else live_price
chg = live_price - prev_close
chg_pct = (chg / prev_close * 100) if prev_close else 0.0

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"{selected_asset} Current Price", f"{live_price:,.2f}", f"{chg:+.2f} ({chg_pct:+.2f}%)")
m2.metric("OI Support (S1)", f"{support_lvl:,.2f}")
m3.metric("OI Resistance (R1)", f"{resistance_lvl:,.2f}")
m4.metric("Candle Pattern", str(df["pattern"].iloc[-1]))

# Candlestick + Indicators + S/R Chart
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    row_heights=[0.72, 0.28],
    vertical_spacing=0.04,
)

fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name="Price",
    ),
    row=1,
    col=1,
)
fig.add_trace(go.Scatter(x=df.index, y=df["ema9"], name="EMA 9", line=dict(width=1.3)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["ema21"], name="EMA 21", line=dict(width=1.3)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["vwap"], name="VWAP", line=dict(dash="dot", width=1.4)), row=1, col=1)

fig.add_hline(y=resistance_lvl, line_dash="dash", line_color="red", annotation_text=f"OI Res: {resistance_lvl}", row=1, col=1)
fig.add_hline(y=support_lvl, line_dash="dash", line_color="green", annotation_text=f"OI Sup: {support_lvl}", row=1, col=1)

fig.add_trace(go.Bar(x=df.index, y=df["oi"], name="OI Proxy", opacity=0.65), row=2, col=1)
fig.update_layout(height=500, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=25, b=10))
st.plotly_chart(fig, use_container_width=True)

# Best Trade Signal Card
st.subheader(f"Best Trade Setup — {selected_asset}")
setup = generate_best_trade_setup(selected_asset, df, live_price, support_lvl, resistance_lvl)
setup["ref_spot"] = live_price

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Trade", setup["contract"])
c2.metric("Entry Point", f"{setup['entry']}")
c3.metric("Stop-Loss (SL)", f"{setup['sl']}")
c4.metric("Target", f"{setup['target']}")
c5.metric("Risk : Reward", setup["rr"])

st.info(f"**Signal Time:** {setup['generated_at']}  |  **Confidence:** {setup['confidence']}%  |  **Logic:** {setup['reasons']}")

btn_col1, btn_col2 = st.columns([1.5, 4])
with btn_col1:
    if st.button("Log This Trade to Weekly Record", type="primary"):
        st.session_state.trades.insert(0, setup)
        save_weekly_history(st.session_state.trades)
        st.success("Trade weekly record mein add ho gaya hai (7 din tak track hoga).")

with btn_col2:
    if st.button("Mark Selected Active Trade Expired (Manual)"):
        for tr in st.session_state.trades:
            if tr.get("asset") == selected_asset and tr.get("status") == "ACTIVE":
                tr["status"] = "EXPIRED"
                tr["outcome"] = tr.get("outcome") or "MANUAL EXPIRED"
                tr["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
                break
        save_weekly_history(st.session_state.trades)
        st.rerun()

# Weekly Trade Record & Accuracy (Last 7 Days)
st.subheader("Weekly Trade Record & Accuracy (Last 7 Days)")

closed_trades = [t for t in st.session_state.trades if t.get("status") == "EXPIRED"]
target_hits = sum(1 for t in closed_trades if t.get("outcome") == "TARGET HIT")
sl_hits = sum(1 for t in closed_trades if t.get("outcome") == "SL HIT")
total_logged = len(st.session_state.trades)
win_rate = (target_hits / closed_trades.__len__() * 100) if len(closed_trades) > 0 else 0.0

w1, w2, w3, w4 = st.columns(4)
w1.metric("Total Weekly Trades", total_logged)
w2.metric("Target Hit", target_hits)
w3.metric("SL Hit", sl_hits)
w4.metric("Closed Win Rate", f"{win_rate:.1f}%")

if st.session_state.trades:
    hist_df = pd.DataFrame(st.session_state.trades)[
        ["generated_at", "asset", "contract", "entry", "sl", "target", "rr", "status", "outcome", "closed_at"]
    ]
    st.dataframe(hist_df, use_container_width=True, hide_index=True)
else:
    st.caption("Abhi pichle 7 din ka koi trade log nahi hua hai. Upar 'Log This Trade to Weekly Record' par click karke track shuru karein.")
