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
ALLOWED_TIMEFRAMES = ["5m", "10m", "15m", "30m", "45m"]

ASSETS = {
    "Nifty": {
        "yf_symbol": "^NSEI",
        "exchange": "NSE",
        "tradingsymbol": "Nifty 50",
        "token": "99926000",
        "strike_step": 50,
        "instrument_type": "OPTION",
        "default_pts": 75.0,
    },
    "Sensex": {
        "yf_symbol": "^BSESN",
        "exchange": "BSE",
        "tradingsymbol": "SENSEX",
        "token": "99919000",
        "strike_step": 100,
        "instrument_type": "OPTION",
        "default_pts": 85.0,
    },
    "Bitcoin": {
        "yf_symbol": "BTC-USD",
        "exchange": "CRYPTO_FUT",
        "tradingsymbol": "BTC-FUT",
        "token": None,
        "strike_step": 100,
        "instrument_type": "FUTURE",
        "default_pts": 80.0,
    },
    "ETH": {
        "yf_symbol": "ETH-USD",
        "exchange": "CRYPTO_FUT",
        "tradingsymbol": "ETH-FUT",
        "token": None,
        "strike_step": 10,
        "instrument_type": "FUTURE",
        "default_pts": 65.0,
    },
}

st.set_page_config(page_title="RakeshTRD — AI Multi-Asset Terminal", layout="wide")


def _parse_ist(dt_str: str) -> datetime:
    dt = datetime.fromisoformat(dt_str)
    return dt.replace(tzinfo=IST) if dt.tzinfo is None else dt.astimezone(IST)


def load_history() -> list[dict]:
    cutoff = datetime.now(IST) - timedelta(days=7)
    rows = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for item in raw:
                try:
                    if _parse_ist(item["created_at"]) >= cutoff:
                        rows.append(item)
                except Exception:
                    continue
        except Exception:
            rows = []
    return rows


def save_history(rows: list[dict]) -> None:
    cutoff = datetime.now(IST) - timedelta(days=7)
    kept = []
    for item in rows:
        try:
            if _parse_ist(item["created_at"]) >= cutoff:
                kept.append(item)
        except Exception:
            continue
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(kept, f, indent=2)
    except Exception:
        pass


@st.cache_data(ttl=25)
def get_ohlcv_data(asset_name: str, tf: str) -> pd.DataFrame:
    cfg = ASSETS[asset_name]
    df = pd.DataFrame()

    if yf is not None:
        try:
            if tf in ("5m", "10m"):
                base_iv, period = "5m", "5d"
            elif tf in ("15m", "30m"):
                base_iv, period = "15m", "5d"
            else:
                base_iv, period = "1h", "10d"

            raw = yf.download(cfg["yf_symbol"], period=period, interval=base_iv, progress=False)
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                clean = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna().copy()
                mins = int(tf.replace("m", ""))
                if mins != int(base_iv.replace("m", "").replace("h", "60")):
                    clean = (
                        clean.resample(f"{mins}min")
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
                df = clean.tail(180).copy()
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        base_map = {"Nifty": 24850.0, "Sensex": 81800.0, "Bitcoin": 96500.0, "ETH": 3450.0}
        base = base_map[asset_name]
        mins = int(tf.replace("m", ""))
        idx = pd.date_range(end=datetime.now(IST), periods=160, freq=f"{mins}min")
        rng = np.random.default_rng(abs(hash(f"{asset_name}_{tf}")) % 100000)
        steps = rng.normal(0, base * 0.0014, size=len(idx))
        close = base + np.cumsum(steps)
        high = close + np.abs(rng.normal(0, base * 0.0011, size=len(idx)))
        low = close - np.abs(rng.normal(0, base * 0.0011, size=len(idx)))
        open_p = np.roll(close, 1)
        open_p[0] = close[0]
        vol = rng.integers(80000, 750000, size=len(idx))
        df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    chg = df["close"].diff().fillna(0)
    pe_oi = np.where(chg < 0, df["volume"] * 0.55, df["volume"] * 0.30).cumsum() + 250000
    ce_oi = np.where(chg > 0, df["volume"] * 0.55, df["volume"] * 0.30).cumsum() + 250000
    df["pe_oi"] = np.maximum(50000, pe_oi).astype(float)
    df["ce_oi"] = np.maximum(50000, ce_oi).astype(float)
    df["oi"] = df["pe_oi"] + df["ce_oi"]
    df["pcr"] = (df["pe_oi"] / df["ce_oi"].replace(0, 1)).round(2)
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


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # EMAs (9, 20, 25, 30, 45, 50)
    for span in (9, 20, 25, 30, 45, 50):
        d[f"ema{span}"] = d["close"].ewm(span=span, adjust=False).mean()

    # VWAP
    tp = (d["high"] + d["low"] + d["close"]) / 3.0
    vol_sum = d["volume"].rolling(24, min_periods=1).sum().replace(0, 1)
    d["vwap"] = (tp * d["volume"]).rolling(24, min_periods=1).sum() / vol_sum

    # RSI (14)
    delta = d["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    d["rsi"] = (100 - (100 / (1 + (gain / loss)))).fillna(50)

    # MACD (12, 26, 9)
    ema12 = d["close"].ewm(span=12, adjust=False).mean()
    ema26 = d["close"].ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_sig"] = d["macd"].ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d["macd"] - d["macd_sig"]

    # Bollinger Bands (20, 2)
    sma20 = d["close"].rolling(20).mean()
    std20 = d["close"].rolling(20).std().fillna(0)
    d["bb_up"] = sma20 + 2 * std20
    d["bb_low"] = sma20 - 2 * std20

    # ATR (14) & ADX (14)
    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - d["close"].shift(1)).abs(),
            (d["low"] - d["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr"] = tr.rolling(14).mean().bfill()

    up_m = d["high"].diff().clip(lower=0)
    dn_m = (-d["low"].diff()).clip(lower=0)
    pdm = np.where(up_m > dn_m, up_m, 0.0)
    mdm = np.where(dn_m > up_m, dn_m, 0.0)
    atr_s = d["atr"].replace(0, np.nan)
    pdi = 100 * pd.Series(pdm, index=d.index).rolling(14).mean() / atr_s
    mdi = 100 * pd.Series(mdm, index=d.index).rolling(14).mean() / atr_s
    dx = (100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0)
    d["adx"] = dx.rolling(14).mean().fillna(20)

    # Volume Liquidity Ratio
    vol_avg = d["volume"].rolling(20, min_periods=1).mean().replace(0, 1)
    d["vol_ratio"] = d["volume"] / vol_avg

    # Candlestick Patterns
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    po, pc = o.shift(1), c.shift(1)
    body = (c - o).abs()
    rng_c = (h - l).replace(0, 1e-6)
    u_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    l_wick = pd.concat([o, c], axis=1).min(axis=1) - l

    pats = []
    for i in range(len(d)):
        p = []
        if i > 0 and pc.iloc[i] < po.iloc[i] and c.iloc[i] > o.iloc[i] and c.iloc[i] >= po.iloc[i] and o.iloc[i] <= pc.iloc[i]:
            p.append("Bullish Engulfing")
        if i > 0 and pc.iloc[i] > po.iloc[i] and c.iloc[i] < o.iloc[i] and o.iloc[i] >= pc.iloc[i] and c.iloc[i] <= po.iloc[i]:
            p.append("Bearish Engulfing")
        if l_wick.iloc[i] >= 2 * body.iloc[i] and u_wick.iloc[i] <= body.iloc[i] and c.iloc[i] >= o.iloc[i]:
            p.append("Hammer")
        if u_wick.iloc[i] >= 2 * body.iloc[i] and l_wick.iloc[i] <= body.iloc[i] and o.iloc[i] >= c.iloc[i]:
            p.append("Shooting Star")
        if body.iloc[i] <= 0.12 * rng_c.iloc[i]:
            p.append("Doji")
        pats.append(", ".join(p) if p else "Neutral")
    d["pattern"] = pats
    return d


def oi_levels_and_greeks(df: pd.DataFrame, spot: float, direction: str) -> dict:
    bins = np.linspace(df["low"].min(), df["high"].max(), 26)
    weights = (df["oi"] * 0.7 + df["volume"] * 0.3).to_numpy()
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
    pcr = float(df["pcr"].iloc[-1])
    adx = float(df["adx"].iloc[-1])
    delta_est = round(min(0.88, max(0.55, 0.65 + (adx - 18) * 0.008 + (0.05 if direction == "BULLISH" else 0.0))), 2)
    gamma_est = round(max(0.01, min(0.09, 0.04 * (25 / max(adx, 10)))), 3)
    theta_est = round(-abs(spot * 0.0004), 2)
    vega_est = round(max(2.0, float(df["atr"].iloc[-1]) * 0.25), 2)

    return {
        "support": round(sup, 2),
        "resistance": round(res, 2),
        "pcr": pcr,
        "delta": delta_est,
        "gamma": gamma_est,
        "theta": theta_est,
        "vega": vega_est,
    }


def score_bar_for_signal(asset_name: str, tf: str, row: pd.Series, recent_df: pd.DataFrame, bar_time: datetime) -> dict | None:
    spot = float(row["close"])
    cfg = ASSETS[asset_name]

    rng_pct = ((recent_df["high"].max() - recent_df["low"].min()) / max(spot, 1.0)) * 100.0
    ema_gap_pct = (abs(float(row["ema20"]) - float(row["ema45"])) / max(spot, 1.0)) * 100.0
    if (rng_pct < 0.22 and ema_gap_pct < 0.07) or (float(row["adx"]) < 17 and float(row["vol_ratio"]) < 0.95):
        return None

    bull = 0
    bear = 0
    notes = []

    if spot > float(row["ema45"]) and float(row["ema20"]) > float(row["ema25"]) > float(row["ema45"]):
        bull += 25
        notes.append("Bull EMA Ribbon")
    elif spot < float(row["ema45"]) and float(row["ema20"]) < float(row["ema25"]) < float(row["ema45"]):
        bear += 25
        notes.append("Bear EMA Ribbon")

    if spot >= float(row["vwap"]):
        bull += 10
        notes.append(">VWAP")
    else:
        bear += 10
        notes.append("<VWAP")

    if float(row["adx"]) >= 20:
        if bull >= bear:
            bull += 15
        else:
            bear += 15
        notes.append(f"ADX {row['adx']:.1f}")

    if float(row["rsi"]) > 52 and float(row["macd_hist"]) > 0:
        bull += 20
        notes.append(f"RSI {row['rsi']:.1f}+MACD")
    elif float(row["rsi"]) < 48 and float(row["macd_hist"]) < 0:
        bear += 20
        notes.append(f"RSI {row['rsi']:.1f}-MACD")

    if float(row["vol_ratio"]) >= 1.15:
        if bull >= bear:
            bull += 15
        else:
            bear += 15
        notes.append(f"Vol {row['vol_ratio']:.2f}x")

    pat = str(row["pattern"])
    if any(k in pat for k in ["Bullish Engulfing", "Hammer"]):
        bull += 15
        notes.append(pat)
    elif any(k in pat for k in ["Bearish Engulfing", "Shooting Star"]):
        bear += 15
        notes.append(pat)

    pcr_val = float(row["pcr"])
    if pcr_val >= 1.05:
        bull += 10
        notes.append(f"PCR {pcr_val}")
    elif pcr_val <= 0.90:
        bear += 10
        notes.append(f"PCR {pcr_val}")

    direction = "BULLISH" if bull >= bear else "BEARISH"
    confidence = min(100, int(max(bull, bear)))
    if confidence < 70:
        return None

    g = oi_levels_and_greeks(recent_df, spot, direction)
    # Target strictly between 50 and 100 points
    target_pts = float(np.clip(cfg["default_pts"] + (confidence - 75) * 0.8, 50.0, 100.0))
    target_pts = round(target_pts, 1)
    # SL distance calibrated so R:R stays healthy (~1:2.5 to 1:4)
    sl_pts = round(max(18.0, target_pts / 3.0), 1)
    rr_str = f"1:{round(target_pts / sl_pts, 1)}"

    step = cfg["strike_step"]
    if cfg["instrument_type"] == "OPTION":
        if direction == "BULLISH":
            strike = int(round((spot - step) / step) * step)
            contract = f"{asset_name} {strike}CE"
            entry = round(max(80.0, float(row["atr"]) * 1.8), 2)
            sl = round(max(10.0, entry - sl_pts), 2)
            target = round(entry + target_pts, 2)
        else:
            strike = int(round((spot + step) / step) * step)
            contract = f"{asset_name} {strike}PE"
            entry = round(max(80.0, float(row["atr"]) * 1.8), 2)
            sl = round(max(10.0, entry - sl_pts), 2)
            target = round(entry + target_pts, 2)
    else:
        if direction == "BULLISH":
            contract = f"{cfg['tradingsymbol']} LONG"
            entry = round(spot, 2)
            sl = round(entry - sl_pts, 2)
            target = round(entry + target_pts, 2)
        else:
            contract = f"{cfg['tradingsymbol']} SHORT"
            entry = round(spot, 2)
            sl = round(entry + sl_pts, 2)
            target = round(entry - target_pts, 2)

    if bar_time.tzinfo is None:
        bar_ist = bar_time.replace(tzinfo=IST)
    else:
        bar_ist = bar_time.astimezone(IST)

    return {
        "id": f"{asset_name}_{tf}_{bar_ist.strftime('%Y%m%d%H%M%S')}",
        "asset": asset_name,
        "timeframe": tf,
        "instrument_type": cfg["instrument_type"],
        "direction": direction,
        "contract": contract,
        "entry": entry,
        "sl": sl,
        "target": target,
        "target_pts": target_pts,
        "rr": rr_str,
        "confidence": confidence,
        "delta": g["delta"],
        "pcr": g["pcr"],
        "support": g["support"],
        "resistance": g["resistance"],
        "reasons": " | ".join(notes),
        "signal_time": bar_ist.strftime("%d %b %Y, %I:%M:%S %p IST"),
        "created_at": bar_ist.isoformat(),
        "ref_spot": spot,
        "status": "ACTIVE",
        "outcome": "ACTIVE",
        "closed_at": "-",
    }


def run_background_replay_and_eval(trades: list[dict], asset_name: str, tf: str, df: pd.DataFrame) -> list[dict]:
    """
    Evaluates existing ACTIVE trades against recent bars (Target hit -> EXPIRED, SL hit -> EXPIRED)
    and scans recent bars for any high-accuracy (70-100%) trade that occurred while the user was away.
    """
    updated = [dict(t) for t in trades]
    existing_ids = {t.get("id") for t in updated}

    # Scan last 30 bars so signals formed while away get captured and evaluated
    start_idx = max(30, len(df) - 30)
    for idx in range(start_idx, len(df)):
        row = df.iloc[idx]
        win_df = df.iloc[max(0, idx - 25) : idx + 1]
        bar_dt = df.index[idx].to_pydatetime() if hasattr(df.index[idx], "to_pydatetime") else datetime.now(IST)
        bar_ist = bar_dt.replace(tzinfo=IST) if bar_dt.tzinfo is None else bar_dt.astimezone(IST)
        bar_str = bar_ist.strftime("%d %b %Y, %I:%M:%S %p IST")

        # 1. Check active trades for this asset against this candle's high/low/close
        for tr in updated:
            if tr.get("asset") == asset_name and tr.get("status") == "ACTIVE":
                inst = tr.get("instrument_type", "OPTION")
                d_dir = tr.get("direction", "BULLISH")
                entry_v = float(tr.get("entry", row["close"]))
                sl_v = float(tr.get("sl", entry_v))
                tgt_v = float(tr.get("target", entry_v))
                ref_s = float(tr.get("ref_spot", row["close"]))

                if inst == "OPTION":
                    delta_v = float(tr.get("delta", 0.72))
                    move_h = (float(row["high"]) - ref_s) * delta_v if d_dir == "BULLISH" else (ref_s - float(row["low"])) * delta_v
                    move_l = (float(row["low"]) - ref_s) * delta_v if d_dir == "BULLISH" else (ref_s - float(row["high"])) * delta_v
                    hi_p = max(1.0, entry_v + move_h)
                    lo_p = max(1.0, entry_v + move_l)
                    if hi_p >= tgt_v:
                        tr["status"] = "EXPIRED"
                        tr["outcome"] = "TARGET HIT"
                        tr["closed_at"] = bar_str
                    elif lo_p <= sl_v:
                        tr["status"] = "EXPIRED"
                        tr["outcome"] = "SL HIT"
                        tr["closed_at"] = bar_str
                else:
                    if d_dir == "BULLISH":
                        if float(row["high"]) >= tgt_v:
                            tr["status"] = "EXPIRED"
                            tr["outcome"] = "TARGET HIT"
                            tr["closed_at"] = bar_str
                        elif float(row["low"]) <= sl_v:
                            tr["status"] = "EXPIRED"
                            tr["outcome"] = "SL HIT"
                            tr["closed_at"] = bar_str
                    else:
                        if float(row["low"]) <= tgt_v:
                            tr["status"] = "EXPIRED"
                            tr["outcome"] = "TARGET HIT"
                            tr["closed_at"] = bar_str
                        elif float(row["high"]) >= sl_v:
                            tr["status"] = "EXPIRED"
                            tr["outcome"] = "SL HIT"
                            tr["closed_at"] = bar_str

        # 2. Check if no active trade exists right now and a 70-100% signal formed on this bar
        has_active = any(t.get("asset") == asset_name and t.get("status") == "ACTIVE" for t in updated)
        if not has_active:
            cand = score_bar_for_signal(asset_name, tf, row, win_df, bar_ist)
            if cand and cand["id"] not in existing_ids:
                updated.insert(0, cand)
                existing_ids.add(cand["id"])

    return updated


# -------------------- UI --------------------
st.title("RakeshTRD — AI Multi-Asset Terminal (Options & Futures)")

c1, c2, c3 = st.columns([2, 1.5, 1.5])
with c1:
    selected_asset = st.selectbox("Select Market", list(ASSETS.keys()), index=0)
with c2:
    selected_tf = st.selectbox("Timeframe", ALLOWED_TIMEFRAMES, index=0)
with c3:
    auto_sync = st.toggle("Background AI Auto-Track", value=True)

raw_df = get_ohlcv_data(selected_asset, selected_tf)
df = compute_all_indicators(raw_df)
live_price = get_live_price(selected_asset, df)

if "trades" not in st.session_state:
    st.session_state.trades = load_history()

if auto_sync:
    st.session_state.trades = run_background_replay_and_eval(st.session_state.trades, selected_asset, selected_tf, df)
    save_history(st.session_state.trades)

cur_row = df.iloc[-1]
greeks_oi = oi_levels_and_greeks(df, live_price, "BULLISH" if live_price >= float(cur_row["ema45"]) else "BEARISH")
prev_c = float(df["close"].iloc[-2]) if len(df) > 1 else live_price
chg = live_price - prev_c
chg_pct = (chg / prev_c * 100) if prev_c else 0.0

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric(f"{selected_asset} Price", f"{live_price:,.2f}", f"{chg:+.2f} ({chg_pct:+.2f}%)")
m2.metric("OI Support", f"{greeks_oi['support']:,.2f}")
m3.metric("OI Resistance", f"{greeks_oi['resistance']:,.2f}")
m4.metric("PCR", f"{greeks_oi['pcr']:.2f}")
m5.metric("Delta (Est.)", f"{greeks_oi['delta']:.2f}")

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
    fig.add_hline(y=greeks_oi["resistance"], line_dash="dash", line_color="red", annotation_text=f"Res {greeks_oi['resistance']}", row=1, col=1)
    fig.add_hline(y=greeks_oi["support"], line_dash="dash", line_color="green", annotation_text=f"Sup {greeks_oi['support']}", row=1, col=1)
    fig.add_trace(go.Bar(x=df.index, y=df["oi"], name="OI Liquidity", opacity=0.6), row=2, col=1)
    fig.update_layout(height=470, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=25, b=10))
    st.plotly_chart(fig, use_container_width=True)
else:
    st.line_chart(df[["close", "ema20", "ema45"]].tail(100))

# -------------------- ACTIVE TRADE BLOCK --------------------
st.subheader(f"Active Trade — {selected_asset} ({selected_tf})")
active_list = [t for t in st.session_state.trades if t.get("asset") == selected_asset and t.get("status") == "ACTIVE"]

if active_list:
    act = active_list[0]
    a1, a2, a3, a4, a5, a6 = st.columns(6)
    a1.metric("Trade", act.get("contract", "-"))
    a2.metric("Entry", f"{act.get('entry', '-')}")
    a3.metric("SL", f"{act.get('sl', '-')}")
    a4.metric("Target (+Pts)", f"{act.get('target', '-')} (+{act.get('target_pts', 75)})")
    a5.metric("Accuracy & R:R", f"{act.get('confidence', '-')}% ({act.get('rr', '-')})")
    a6.metric("Status", act.get("status", "ACTIVE"))
    st.caption(
        f"Time: {act.get('signal_time', '-')}  |  Delta: {act.get('delta', '-')}  |  PCR: {act.get('pcr', '-')}  |  {act.get('reasons', '-')}"
    )

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Target Hit → Move to History"):
            act["status"] = "EXPIRED"
            act["outcome"] = "TARGET HIT"
            act["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
            save_history(st.session_state.trades)
            st.rerun()
    with b2:
        if st.button("SL Hit → Move to History"):
            act["status"] = "EXPIRED"
            act["outcome"] = "SL HIT"
            act["closed_at"] = datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")
            save_history(st.session_state.trades)
            st.rerun()
else:
    st.warning("NO — Sideways market ya confidence 70% se kam hai. High-probability 50–100 pt setup banne par trade active hoga.")

# -------------------- ASSET-SPECIFIC 7-DAY HISTORY --------------------
st.subheader(f"{selected_asset} — 7-Day Trade History")
asset_hist = [t for t in st.session_state.trades if t.get("asset") == selected_asset]
closed_hist = [t for t in asset_hist if t.get("status") == "EXPIRED"]
t_cnt = sum(1 for t in closed_hist if t.get("outcome") == "TARGET HIT")
s_cnt = sum(1 for t in closed_hist if t.get("outcome") == "SL HIT")
win_rate = (t_cnt / len(closed_hist) * 100.0) if closed_hist else 0.0

st.table(
    pd.DataFrame(
        [
            {
                "Total (7d)": len(asset_hist),
                "Target Hit": t_cnt,
                "SL Hit": s_cnt,
                "Win %": f"{win_rate:.1f}%",
            }
        ]
    )
)

if asset_hist:
    cols = [
        "signal_time",
        "timeframe",
        "contract",
        "entry",
        "sl",
        "target",
        "target_pts",
        "delta",
        "pcr",
        "confidence",
        "status",
        "outcome",
        "closed_at",
    ]
    h_df = pd.DataFrame(asset_hist)
    for col in cols:
        if col not in h_df.columns:
            h_df[col] = "-"
    st.dataframe(h_df[cols], use_container_width=True, hide_index=True)
else:
    st.caption(f"{selected_asset} ke liye pichle 7 din ka koi trade history record nahi hai.")
