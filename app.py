import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except ImportError:
    go = None
    make_subplots = None
    HAS_PLOTLY = False

try:
    import yfinance as yf
except ImportError:
    yf = None

try:
    from broker_feed import fetch_ltp
except ImportError:
    fetch_ltp = None

IST = ZoneInfo("Asia/Kolkata")
HISTORY_FILE = "trade_history.json"
ALLOWED_TIMEFRAMES = ["5m", "10m", "15m"]

ASSETS = {
    "Nifty": {
        "yf_symbol": "^NSEI",
        "exchange": "NSE",
        "tradingsymbol": "Nifty 50",
        "token": "99926000",
        "strike_step": 50,
        "is_index": True,
        "expiry_minutes": 45,
    },
    "Sensex": {
        "yf_symbol": "^BSESN",
        "exchange": "BSE",
        "tradingsymbol": "SENSEX",
        "token": "99919000",
        "strike_step": 100,
        "is_index": True,
        "expiry_minutes": 45,
    },
    "Bitcoin": {
        "yf_symbol": "BTC-USD",
        "exchange": "CRYPTO",
        "tradingsymbol": "BTCUSD",
        "token": None,
        "strike_step": 500,
        "is_index": False,
        "expiry_minutes": 60,
    },
    "ETH": {
        "yf_symbol": "ETH-USD",
        "exchange": "CRYPTO",
        "tradingsymbol": "ETHUSD",
        "token": None,
        "strike_step": 50,
        "is_index": False,
        "expiry_minutes": 60,
    },
}

st.set_page_config(page_title="RakeshTRD — PariDTC5.0 Terminal", layout="wide")


# -------------------- 7-DAY PERSISTENT HISTORY --------------------
def _parse_ist(dt_str: str) -> datetime:
    dt = datetime.fromisoformat(dt_str)
    return dt.replace(tzinfo=IST) if dt.tzinfo is None else dt.astimezone(IST)


def load_weekly_history() -> list[dict]:
    cutoff = datetime.now(IST) - timedelta(days=7)
    valid = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for item in raw:
                try:
                    if _parse_ist(item["created_at"]) >= cutoff:
                        valid.append(item)
                except Exception:
                    continue
        except Exception:
            valid = []
    return valid


def save_weekly_history(records: list[dict]) -> None:
    cutoff = datetime.now(IST) - timedelta(days=7)
    filtered = []
    for item in records:
        try:
            if _parse_ist(item["created_at"]) >= cutoff:
                filtered.append(item)
        except Exception:
            continue
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(filtered, f, indent=2)
    except Exception:
        pass


# -------------------- DATA FETCHING (5m / 10m / 15m) --------------------
@st.cache_data(ttl=25)
def get_ohlcv_data(asset_name: str, tf: str) -> pd.DataFrame:
    cfg = ASSETS[asset_name]
    df = pd.DataFrame()

    if yf is not None:
        try:
            base_interval = "5m" if tf in ("5m", "10m") else "15m"
            raw = yf.download(cfg["yf_symbol"], period="5d", interval=base_interval, progress=False)
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                clean = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna().copy()
                if tf == "10m":
                    clean = (
                        clean.resample("10min")
                        .agg(
                            {
                                "open": "first",
                                "high": "max",
                                "low": "min",
                                "close": "last",
                                "volume": "sum",
                            }
                        )
                        .dropna()
                    )
                df = clean.tail(150).copy()
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        base_map = {"Nifty": 24850.0, "Sensex": 81800.0, "Bitcoin": 96500.0, "ETH": 3450.0}
        base = base_map[asset_name]
        mins = int(tf.replace("m", ""))
        idx = pd.date_range(end=datetime.now(IST), periods=140, freq=f"{mins}min")
        rng = np.random.default_rng(abs(hash(f"{asset_name}_{tf}")) % 100000)
        steps = rng.normal(0, base * 0.0012, size=len(idx))
        close = base + np.cumsum(steps)
        high = close + np.abs(rng.normal(0, base * 0.0009, size=len(idx)))
        low = close - np.abs(rng.normal(0, base * 0.0009, size=len(idx)))
        open_p = np.roll(close, 1)
        open_p[0] = close[0]
        vol = rng.integers(60000, 600000, size=len(idx))
        df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    price_chg = df["close"].diff().fillna(0)
    oi_delta = np.where(price_chg >= 0, df["volume"] * 0.4, -df["volume"] * 0.3)
    df["oi"] = np.maximum(
        100000,
        (df["volume"].rolling(12, min_periods=1).mean() * 4 + np.cumsum(oi_delta)),
    ).astype(float)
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


# -------------------- PARIDTC5.0 INDICATORS, LIQUIDITY & PATTERNS --------------------
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema25"] = d["close"].ewm(span=25, adjust=False).mean()
    d["ema30"] = d["close"].ewm(span=30, adjust=False).mean()
    d["ema45"] = d["close"].ewm(span=45, adjust=False).mean()

    delta = d["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = gain / loss
    d["rsi"] = (100 - (100 / (1 + rs))).fillna(50)

    ema12 = d["close"].ewm(span=12, adjust=False).mean()
    ema26 = d["close"].ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d["macd"] - d["macd_signal"]

    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - d["close"].shift(1)).abs(),
            (d["low"] - d["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr"] = tr.rolling(14).mean().bfill()

    up_move = d["high"].diff().clip(lower=0)
    down_move = (-d["low"].diff()).clip(lower=0)
    plus_dm = np.where(up_move > down_move, up_move, 0.0)
    minus_dm = np.where(down_move > up_move, down_move, 0.0)
    atr_safe = d["atr"].replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=d.index).rolling(14).mean() / atr_safe
    minus_di = 100 * pd.Series(minus_dm, index=d.index).rolling(14).mean() / atr_safe
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    d["adx"] = dx.rolling(14).mean().fillna(20)

    vol_avg = d["volume"].rolling(20, min_periods=1).mean().replace(0, 1)
    d["vol_ratio"] = d["volume"] / vol_avg

    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    po, pc = o.shift(1), c.shift(1)
    body = (c - o).abs()
    rng_c = (h - l).replace(0, 1e-6)
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l

    pats = []
    for i in range(len(d)):
        found = []
        if (
            i > 0
            and pc.iloc[i] < po.iloc[i]
            and c.iloc[i] > o.iloc[i]
            and c.iloc[i] >= po.iloc[i]
            and o.iloc[i] <= pc.iloc[i]
        ):
            found.append("Bullish Engulfing")
        if (
            i > 0
            and pc.iloc[i] > po.iloc[i]
            and c.iloc[i] < o.iloc[i]
            and o.iloc[i] >= pc.iloc[i]
            and c.iloc[i] <= po.iloc[i]
        ):
            found.append("Bearish Engulfing")
        if lower_wick.iloc[i] >= 2 * body.iloc[i] and upper_wick.iloc[i] <= body.iloc[i] and c.iloc[i] >= o.iloc[i]:
            found.append("Hammer")
        if upper_wick.iloc[i] >= 2 * body.iloc[i] and lower_wick.iloc[i] <= body.iloc[i] and o.iloc[i] >= c.iloc[i]:
            found.append("Shooting Star")
        if body.iloc[i] <= 0.12 * rng_c.iloc[i]:
            found.append("Doji")
        pats.append(", ".join(found) if found else "Neutral")
    d["pattern"] = pats
    return d


def oi_support_resistance(df: pd.DataFrame, spot: float) -> tuple[float, float]:
    bins = np.linspace(df["low"].min(), df["high"].max(), 26)
    weights = (df["oi"] * 0.65 + df["volume"] * 0.35).to_numpy()
    hist, edges = np.histogram(df["close"].to_numpy(), bins=bins, weights=weights)
    centers = 0.5 * (edges[:-1] + edges[1:])

    sup = (
        float(centers[centers < spot][np.argmax(hist[centers < spot])])
        if np.any(centers < spot)
        else float(df["low"].tail(20).min())
    )
    res = (
        float(centers[centers > spot][np.argmax(hist[centers > spot])])
        if np.any(centers > spot)
        else float(df["high"].tail(20).max())
    )
    return round(sup, 2), round(res, 2)


def evaluate_high_accuracy_signal(
    asset_name: str, tf: str, df: pd.DataFrame, spot: float, sup: float, res: float
) -> dict | None:
    last = df.iloc[-1]
    cfg = ASSETS[asset_name]

    recent_range_pct = ((df["high"].tail(12).max() - df["low"].tail(12).min()) / max(spot, 1)) * 100
    ema_spread_pct = (abs(last["ema20"] - last["ema45"]) / max(spot, 1)) * 100
    is_sideways = (recent_range_pct < 0.25 and ema_spread_pct < 0.08) or (
        last["adx"] < 18 and last["vol_ratio"] < 1.0
    )

    if is_sideways:
        return None

    bull_pts = 0
    bear_pts = 0
    reasons = []

    if spot > last["ema45"] and last["ema20"] > last["ema25"] > last["ema45"]:
        bull_pts += 25
        reasons.append("Bullish EMA Ribbon")
    elif spot < last["ema45"] and last["ema20"] < last["ema25"] < last["ema45"]:
        bear_pts += 25
        reasons.append("Bearish EMA Ribbon")

    if last["adx"] >= 20:
        if bull_pts >= bear_pts:
            bull_pts += 15
        else:
            bear_pts += 15
        reasons.append(f"ADX {last['adx']:.1f}")

    if last["rsi"] > 52 and last["macd_hist"] > 0:
        bull_pts += 20
        reasons.append(f"RSI {last['rsi']:.1f} + MACD+")
    elif last["rsi"] < 48 and last["macd_hist"] < 0:
        bear_pts += 20
        reasons.append(f"RSI {last['rsi']:.1f} + MACD-")

    if last["vol_ratio"] >= 1.15:
        if bull_pts >= bear_pts:
            bull_pts += 20
        else:
            bear_pts += 20
        reasons.append(f"Liquidity Vol {last['vol_ratio']:.2f}x")

    pat = last["pattern"]
    if any(k in pat for k in ["Bullish Engulfing", "Hammer"]):
        bull_pts += 20
        reasons.append(f"Candle: {pat}")
    elif any(k in pat for k in ["Bearish Engulfing", "Shooting Star"]):
        bear_pts += 20
        reasons.append(f"Candle: {pat}")

    if abs(spot - sup) / max(spot, 1) < 0.004:
        bull_pts += 10
        reasons.append("Near OI Support")
    if abs(res - spot) / max(spot, 1) < 0.004:
        bear_pts += 10
        reasons.append("Near OI Resistance")

    direction = "BULLISH" if bull_pts >= bear_pts else "BEARISH"
    accuracy = min(100, int(max(bull_pts, bear_pts)))

    if accuracy < 70:
        return None

    rr_mult = 5.0 if accuracy >= 85 else (4.0 if accuracy >= 78 else 3.0)
    atr_val = max(float(last["atr"]), spot * 0.0015)
    step = cfg["strike_step"]

    now_ist = datetime.now(IST)
    exp_ist = now_ist + timedelta(minutes=cfg["expiry_minutes"])

    if cfg["is_index"]:
        if direction == "BULLISH":
            strike = int(round((spot - step) / step) * step)
            contract = f"{asset_name} {strike}CE (Delta ~0.75)"
        else:
            strike = int(round((spot + step) / step) * step)
            contract = f"{asset_name} {strike}PE (Delta ~0.75)"

        entry = round(max(65.0, atr_val * 1.6), 2)
        risk = round(max(15.0, entry * 0.22), 2)
        sl = round(max(5.0, entry - risk), 2)
        t1 = round(entry + risk * 2.0, 2)
        t2 = round(entry + risk * 3.5, 2)
        t3 = round(entry + risk * rr_mult, 2)
    else:
        if direction == "BULLISH":
            contract = f"{cfg['tradingsymbol']} BUY"
            entry = round(spot, 2)
            risk = round(max(atr_val * 0.75, spot * 0.0035), 2)
            sl = round(entry - risk, 2)
            t1 = round(entry + risk * 2.0, 2)
            t2 = round(entry + risk * 3.5, 2)
            t3 = round(entry + risk * rr_mult, 2)
        else:
            contract = f"{cfg['tradingsymbol']} SELL"
            entry = round(spot, 2)
            risk = round(max(atr_val * 0.75, spot * 0.0035), 2)
            sl = round(entry + risk, 2)
            t1 = round(entry - risk * 2.0, 2)
            t2 = round(entry - risk * 3.5, 2)
            t3 = round(entry - risk * rr_mult, 2)

    return {
        "id": f"{asset_name}_{tf}_{now_ist.strftime('%Y%m%d%H%M%S')}",
        "asset": asset_name,
        "timeframe": tf,
        "direction": direction,
        "contract": contract,
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t2": t2,
        "t3": t3,
        "target": t3,
        "rr": f"1:{int(rr_mult)}",
        "accuracy": accuracy,
        "reasons": " | ".join(reasons),
        "signal_time": now_ist.strftime("%d %b %Y, %I:%M:%S %p IST"),
        "expires_at": exp_ist.isoformat(),
        "created_at": now_ist.isoformat(),
        "ref_spot": spot,
        "status": "ACTIVE",
        "outcome": "ACTIVE",
        "closed_at": "-",
    }


# -------------------- TRADE LIFECYCLE: SL / TARGET / BE --------------------
def update_trades_status(trades: list[dict], asset_name: str, current_spot: float) -> list[dict]:
    now_ist = datetime.now(IST)
    out = []
    for tr in trades:
        item = dict(tr)
        if item.get("asset") == asset_name and item.get("status") == "ACTIVE":
            contract_str = str(item.get("contract", ""))
            direction_str = str(item.get("direction", "BULLISH"))
            entry_val = float(item.get("entry", current_spot))
            sl_val = float(item.get("sl", entry_val))
            t1_val = float(item.get("t1", item.get("target", entry_val)))

            is_opt = contract_str.endswith(("CE", "PE")) or "Delta" in contract_str
            if is_opt:
                ref_spot = float(item.get("ref_spot", current_spot))
                delta_move = (
                    (current_spot - ref_spot) * 0.75
                    if direction_str == "BULLISH"
                    else (ref_spot - current_spot) * 0.75
                )
                mark_price = max(1.0, entry_val + delta_move)
                if mark_price >= t1_val:
                    item["status"] = "EXPIRED"
                    item["outcome"] = "TARGET HIT"
                    item["closed_at"] = now_ist.strftime("%d %b %Y, %I:%M:%S %p IST")
                elif mark_price <= sl_val:
                    item["status"] = "EXPIRED"
                    item["outcome"] = "SL HIT"
                    item["closed_at"] = now_ist.strftime("%d %b %Y, %I:%M:%S %p IST")
            else:
                if direction_str == "BULLISH":
                    if current_spot >= t1_val:
                        item["status"] = "EXPIRED"
                        item["outcome"] = "TARGET HIT"
                        item["closed_at"] = now_ist.strftime("%d %b %Y, %I:%M:%S %p IST")
                    elif current_spot <= sl_val:
                        item["status"] = "EXPIRED"
                        item["outcome"] = "SL HIT"
                        item["closed_at"] = now_ist.strftime("%d %b %Y, %I:%M:%S %p IST")
                else:
                    if current_spot <= t1_val:
                        item["status"] = "EXPIRED"
                        item["outcome"] = "TARGET HIT"
                        item["closed_at"] = now_ist.strftime("%d %b %Y, %I:%M:%S %p IST")
                    elif current_spot >= sl_val:
                        item["status"] = "EXPIRED"
                        item["outcome"] = "SL HIT"
                        item["closed_at"] = now_ist.strftime("%d %b %Y, %I:%M:%S %p IST")

            if item.get("status") == "ACTIVE" and item.get("expires_at"):
                try:
                    if now_ist >= _parse_ist(item["expires_at"]):
                        item["status"] = "EXPIRED"
                        item["outcome"] = "BE"
                        item["closed_at"] = now_ist.strftime("%d %b %Y, %I:%M:%S %p IST")
                except Exception:
                    pass
        out.append(item)
    return out


# -------------------- UI --------------------
st.title("RakeshTRD — PariDTC5.0 High-Accuracy Terminal")

c_asset, c_tf, c_auto = st.columns([2, 1.5, 1.5])
with c_asset:
    selected_asset = st.selectbox("Select Market", list(ASSETS.keys()), index=0)
with c_tf:
    selected_tf = st.selectbox("Timeframe", ALLOWED_TIMEFRAMES, index=0)
with c_auto:
    auto_eval = st.toggle("Auto-Check SL / Target / BE", value=True)

raw_df = get_ohlcv_data(selected_asset, selected_tf)
df = compute_indicators(raw_df)
live_price = get_live_price(selected_asset, df)
sup_lvl, res_lvl = oi_support_resistance(df, live_price)
signal = evaluate_high_accuracy_signal(selected_asset, selected_tf, df, live_price, sup_lvl, res_lvl)

if "trades" not in st.session_state:
    st.session_state.trades = load_weekly_history()

if auto_eval:
    st.session_state.trades = update_trades_status(st.session_state.trades, selected_asset, live_price)
    save_weekly_history(st.session_state.trades)

prev_c = float(df["close"].iloc[-2]) if len(df) > 1 else live_price
diff = live_price - prev_c
diff_pct = (diff / prev_c * 100) if prev_c else 0.0

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"{selected_asset} ({selected_tf})", f"{live_price:,.2f}", f"{diff:+.2f} ({diff_pct:+.2f}%)")
m2.metric("OI Support", f"{sup_lvl:,.2f}")
m3.metric("OI Resistance", f"{res_lvl:,.2f}")
m4.metric("Candle Pattern", str(df["pattern"].iloc[-1]))

if HAS_PLOTLY:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.04)
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=selected_asset,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["ema20"], name="EMA 20", line=dict(width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ema45"], name="EMA 45", line=dict(width=1.5)), row=1, col=1)
    fig.add_hline(y=res_lvl, line_dash="dash", line_color="red", annotation_text=f"OI Res {res_lvl}", row=1, col=1)
    fig.add_hline(y=sup_lvl, line_dash="dash", line_color="green", annotation_text=f"OI Sup {sup_lvl}", row=1, col=1)

    if signal and not ASSETS[selected_asset]["is_index"]:
        fig.add_hline(y=signal["entry"], line_dash="solid", line_color="blue", annotation_text=f"Entry {signal['entry']}", row=1, col=1)
        fig.add_hline(y=signal["sl"], line_dash="dot", line_color="crimson", annotation_text=f"SL {signal['sl']}", row=1, col=1)
        fig.add_hline(y=signal["t1"], line_dash="dash", line_color="teal", annotation_text=f"T1 {signal['t1']}", row=1, col=1)
        fig.add_hline(y=signal["t3"], line_dash="dash", line_color="green", annotation_text=f"T3 {signal['t3']}", row=1, col=1)

    fig.add_trace(go.Bar(x=df.index, y=df["oi"], name="OI / Liquidity", opacity=0.6), row=2, col=1)
    fig.update_layout(height=490, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=25, b=10))
    st.plotly_chart(fig, use_container_width=True)
else:
    st.line_chart(df[["close", "ema20", "ema45"]].tail(100))

# -------------------- ACTIVE TRADE BLOCK --------------------
st.subheader(f"Active Trade — {selected_asset} ({selected_tf})")

active_for_asset = [
    t for t in st.session_state.trades if t.get("asset") == selected_asset and t.get("status") == "ACTIVE"
]

if active_for_asset:
    cur_tr = active_for_asset[0]
    t1_val = cur_tr.get("t1", cur_tr.get("target", "-"))
    t2_val = cur_tr.get("t2", "-")
    t3_val = cur_tr.get("t3", cur_tr.get("target", "-"))
    rr_val = cur_tr.get("rr", "1:3")
    acc_val = cur_tr.get("accuracy", "-")
    sig_time = cur_tr.get("signal_time", cur_tr.get("generated_at", "-"))
    reasons_txt = cur_tr.get("reasons", "-")

    a1, a2, a3, a4, a5, a6 = st.columns(6)
    a1.metric("Trade", cur_tr.get("contract", "-"))
    a2.metric("Entry", f"{cur_tr.get('entry', '-')}")
    a3.metric("SL", f"{cur_tr.get('sl', '-')}")
    a4.metric("T1 / T2 / T3", f"{t1_val} / {t2_val} / {t3_val}")
    a5.metric("R:R & Accuracy", f"{rr_val} ({acc_val}%)")
    a6.metric("Status", cur_tr.get("status", "ACTIVE"))
    st.caption(f"Signal Time: {sig_time}  |  Logic: {reasons_txt}")

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Mark TARGET HIT → Move to History"):
            cur_tr["status"] = "EXPIRED"
            cur_tr["outcome"] = "TARGET HIT"
            cur_tr["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
            save_weekly_history(st.session_state.trades)
            st.rerun()
    with b2:
        if st.button("Mark SL HIT → Move to History"):
            cur_tr["status"] = "EXPIRED"
            cur_tr["outcome"] = "SL HIT"
            cur_tr["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
            save_weekly_history(st.session_state.trades)
            st.rerun()
    with b3:
        if st.button("Expire as BE (Break-Even) → History"):
            cur_tr["status"] = "EXPIRED"
            cur_tr["outcome"] = "BE"
            cur_tr["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
            save_weekly_history(st.session_state.trades)
            st.rerun()
else:
    if signal is None:
        st.warning("NO — Sideways market ya accuracy 70% se kam hai. High-accuracy setup banne par hi trade dikhega.")
    else:
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.metric("Best Setup", signal["contract"])
        s2.metric("Entry", f"{signal['entry']}")
        s3.metric("SL", f"{signal['sl']}")
        s4.metric("T1 / T2 / T3", f"{signal['t1']} / {signal['t2']} / {signal['t3']}")
        s5.metric("R:R & Accuracy", f"{signal['rr']} ({signal['accuracy']}%)")
        s6.metric("Signal Time", signal["signal_time"].split(", ")[1])

        st.info(f"**Time:** {signal['signal_time']}  |  **Accuracy:** {signal['accuracy']}%  |  **Setup:** {signal['reasons']}")
        if st.button("Activate & Track This Trade", type="primary"):
            st.session_state.trades.insert(0, signal)
            save_weekly_history(st.session_state.trades)
            st.rerun()

# -------------------- ASSET-SPECIFIC 7-DAY HISTORY & STATS --------------------
st.subheader(f"{selected_asset} — 7-Day Trade Record & Stats")

asset_trades = [t for t in st.session_state.trades if t.get("asset") == selected_asset]
completed_trades = [t for t in asset_trades if t.get("status") == "EXPIRED"]
tgt_cnt = sum(1 for t in completed_trades if t.get("outcome") == "TARGET HIT")
sl_cnt = sum(1 for t in completed_trades if t.get("outcome") == "SL HIT")
be_cnt = sum(1 for t in completed_trades if t.get("outcome") == "BE")
win_pct = ((tgt_cnt + be_cnt) / len(completed_trades) * 100) if completed_trades else 0.0

st.table(
    pd.DataFrame(
        [
            {
                "Total Logged (7d)": len(asset_trades),
                "Target Hit": tgt_cnt,
                "SL Hit": sl_cnt,
                "BE (Break-Even)": be_cnt,
                "Win / Safe %": f"{win_pct:.1f}%",
            }
        ]
    )
)

if asset_trades:
    hist_cols = [
        "signal_time",
        "timeframe",
        "contract",
        "entry",
        "sl",
        "t1",
        "t2",
        "t3",
        "rr",
        "accuracy",
        "status",
        "outcome",
        "closed_at",
    ]
    hist_df = pd.DataFrame(asset_trades)
    for col in hist_cols:
        if col not in hist_df.columns:
            hist_df[col] = "-"
    st.dataframe(hist_df[hist_cols], use_container_width=True, hide_index=True)
else:
    st.caption(f"{selected_asset} ke liye pichle 7 din ka koi trade record nahi hai.")
