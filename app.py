from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

try:  # optional: Angel One SmartAPI (pip install smartapi-python pyotp)
    import pyotp
    from SmartApi import SmartConnect
except ImportError:
    SmartConnect = None
    pyotp = None

IST = ZoneInfo("Asia/Kolkata")
TIMEFRAMES = ["5m", "10m", "15m", "30m", "45m"]
LEVELS = {"Low": 70, "Mid": 80, "High": 90}  # min confluence score
CLOSED = ["TARGET HIT", "SL HIT", "BE EXIT", "TIMEOUT"]

ASSETS = {
    "Nifty": {"yf": "^NSEI", "type": "OPTION", "step": 50, "nse": True, "exchange": "NSE", "token": "99926000"},
    "Sensex": {"yf": "^BSESN", "type": "OPTION", "step": 100, "nse": True, "exchange": "BSE", "token": "99919000"},
    "Bitcoin": {"yf": "BTC-USD", "type": "FUTURE", "step": 100, "nse": False, "exchange": None, "token": None},
    "ETH": {"yf": "ETH-USD", "type": "FUTURE", "step": 10, "nse": False, "exchange": None, "token": None},
}

st.set_page_config(page_title="RakeshTRD AI Terminal", page_icon="📈", layout="wide")

st.markdown(
    """
<style>
.stApp {background: radial-gradient(circle at top left,#0b1220 0%,#0a0f1c 45%,#05080f 100%); color:#e6edf7;}
.block-container {padding-top:1.2rem; max-width:1300px;}
.hero {padding:18px 24px; border-radius:18px; margin-bottom:14px;
  background:linear-gradient(120deg,#0ea5e9 0%,#6366f1 55%,#a855f7 100%); box-shadow:0 10px 30px rgba(99,102,241,.35);}
.hero h1 {margin:0; color:#fff; font-size:1.7rem;}
.hero p {margin:2px 0 0; color:#e0e7ff; font-size:.9rem;}
div[data-testid="stMetric"] {background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.08); padding:12px 14px; border-radius:14px;}
.sig {padding:20px 24px; border-radius:18px; margin:6px 0 14px; border:1px solid rgba(255,255,255,.12);}
.sig.bull {background:linear-gradient(135deg,rgba(16,185,129,.28),rgba(5,46,35,.6)); box-shadow:0 0 30px rgba(16,185,129,.25);}
.sig.bear {background:linear-gradient(135deg,rgba(239,68,68,.28),rgba(60,10,10,.6)); box-shadow:0 0 30px rgba(239,68,68,.25);}
.sig.none {background:rgba(255,255,255,.04);}
.sig .tag {font-size:.75rem; letter-spacing:2px; opacity:.8;}
.sig .big {font-size:1.9rem; font-weight:800; margin:2px 0 10px;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(120px,1fr)); gap:10px;}
.cell {background:rgba(0,0,0,.28); border-radius:12px; padding:10px 12px;}
.cell small {opacity:.65; display:block;}
.cell b {font-size:1.1rem;}
.note {font-size:.78rem; opacity:.65;}
</style>
""",
    unsafe_allow_html=True,
)


# ================================================================== DATA
def _prep(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    d = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna().copy()
    idx = pd.to_datetime(d.index)
    d.index = idx.tz_localize("UTC").tz_convert(IST) if idx.tz is None else idx.tz_convert(IST)
    return d.sort_index()


@st.cache_resource(ttl=6 * 3600)
def angel_session():
    """Angel One login. st.secrets me [angel] api_key, client_code, pin, totp_secret chahiye."""
    if SmartConnect is None:
        return None
    try:
        s = st.secrets["angel"]
        api = SmartConnect(api_key=s["api_key"])
        r = api.generateSession(s["client_code"], s["pin"], pyotp.TOTP(s["totp_secret"]).now())
        return api if r and r.get("status") else None
    except Exception:
        return None


def load_angel(cfg: dict, base_mins: int, days: int) -> pd.DataFrame:
    api = angel_session()
    iv = {5: "FIVE_MINUTE", 15: "FIFTEEN_MINUTE"}[base_mins]
    if api is None or not cfg.get("token"):
        return pd.DataFrame()
    now = datetime.now(IST)
    try:
        r = api.getCandleData({
            "exchange": cfg["exchange"], "symboltoken": cfg["token"], "interval": iv,
            "fromdate": (now - timedelta(days=days)).strftime("%Y-%m-%d %H:%M"),
            "todate": now.strftime("%Y-%m-%d %H:%M"),
        })
        rows = (r or {}).get("data") or []
        if not rows:
            return pd.DataFrame()
        d = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume"])
        d.index = pd.DatetimeIndex(pd.to_datetime(d.pop("t"), utc=True)).tz_convert(IST)
        return d.astype(float).sort_index()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)
def load_ohlcv(asset: str, tf: str):
    cfg = ASSETS[asset]
    mins = int(tf[:-1])
    base_m, period_days = (5, 10) if mins in (5, 10) else (15, 30)
    d, source = load_angel(cfg, base_m, period_days), "Angel One"
    if d.empty:
        source = "Yahoo Finance"
        try:
            d = _prep(yf.download(cfg["yf"], period=f"{period_days}d", interval=f"{base_m}m", progress=False))
        except Exception:
            return pd.DataFrame(), source
    if d.empty:
        return d, source
    if mins not in (5, 15):
        d = (d.resample(f"{mins}min", offset="15min" if cfg["nse"] else "0min")
             .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
             .dropna(subset=["close"]))
    if len(d) and d.index[-1] + timedelta(minutes=mins) > datetime.now(IST):
        d = d.iloc[:-1]  # sirf closed candle
    return d, source


@st.cache_data(ttl=600, show_spinner=False)
def load_htf(symbol: str) -> pd.Series:
    try:
        d = _prep(yf.download(symbol, period="60d", interval="1h", progress=False))
    except Exception:
        return pd.Series(dtype=float)
    if d.empty:
        return pd.Series(dtype=float)
    e20, e50 = d["close"].ewm(span=20, adjust=False).mean(), d["close"].ewm(span=50, adjust=False).mean()
    return pd.Series(np.where(e20 > e50, 1, -1), index=d.index).shift(1)


# ================================================================== INDICATORS
def supertrend(h, l, c, atr, mult=3.0) -> np.ndarray:
    hl2 = (h + l) / 2
    ub, lb, cc = (hl2 + mult * atr).to_numpy(), (hl2 - mult * atr).to_numpy(), c.to_numpy()
    n = len(cc)
    fub, flb, dr = ub.copy(), lb.copy(), np.ones(n)
    for i in range(1, n):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or cc[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or cc[i - 1] < flb[i - 1]) else flb[i - 1]
        if dr[i - 1] == 1 and cc[i] < flb[i]:
            dr[i] = -1
        elif dr[i - 1] == -1 and cc[i] > fub[i]:
            dr[i] = 1
        else:
            dr[i] = dr[i - 1]
    return dr


def add_indicators(d: pd.DataFrame, htf: pd.Series, nse: bool) -> pd.DataFrame:
    d = d.copy()
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    has_vol = d["volume"].sum() > 0
    d.attrs["has_vol"] = has_vol
    day = d.index.date

    for s in (9, 20, 25, 45):
        d[f"ema{s}"] = c.ewm(span=s, adjust=False).mean()

    tp = (h + l + c) / 3
    w = d["volume"] if has_vol else pd.Series(1.0, index=d.index)
    d["vwap"] = (tp * w).groupby(day).cumsum() / w.groupby(day).cumsum()

    delta = c.diff()
    ag = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    al = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    d["rsi"] = (100 - 100 / (1 + ag / al)).fillna(50)

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["atr"] = atr
    d["st"] = supertrend(h, l, c, tr.ewm(alpha=1 / 10, adjust=False).mean(), 3.0)

    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0)

    d["vol_ratio"] = d["volume"] / d["volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
    d["range_x"] = (h - l) / atr.replace(0, np.nan)

    # Donchian 20 breakout (last 3 bars me)
    d["brk_up"] = (c > h.rolling(20).max().shift(1)).astype(float).rolling(3).max() > 0
    d["brk_dn"] = (c < l.rolling(20).min().shift(1)).astype(float).rolling(3).max() > 0

    # Bollinger width = chop/squeeze filter
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["bb_w"] = 4 * sd / ma
    d["bb_ok"] = d["bb_w"] > d["bb_w"].rolling(100, min_periods=30).quantile(0.25)

    # Opening Range Breakout (NSE/BSE: 9:15-9:30)
    if nse:
        mods = pd.Series(d.index.hour * 60 + d.index.minute, index=d.index)
        in_or = (mods >= 555) & (mods < 570)
        or_hi = h.where(in_or).groupby(day).transform("max")
        or_lo = l.where(in_or).groupby(day).transform("min")
        d["orb_up"], d["orb_dn"] = (c > or_hi) & ~in_or, (c < or_lo) & ~in_or
    else:
        d["orb_up"], d["orb_dn"] = False, False

    body = (c - o).abs()
    uw, lw = h - np.maximum(o, c), np.minimum(o, c) - l
    po, pc = o.shift(), c.shift()
    d["bull_pat"] = ((pc < po) & (c > o) & (c >= po) & (o <= pc)) | ((lw >= 2 * body) & (uw <= body) & (c >= o))
    d["bear_pat"] = ((pc > po) & (c < o) & (o >= pc) & (c <= po)) | ((uw >= 2 * body) & (lw <= body) & (o >= c))

    d["htf"] = htf.reindex(d.index, method="ffill").fillna(0) if len(htf) else 0
    return d


def add_signals(d: pd.DataFrame, min_score: int, nse: bool) -> pd.DataFrame:
    has_vol = d.attrs.get("has_vol", False)
    d = d.copy()
    d.attrs["has_vol"] = has_vol
    trend_up = d["ema20"] > d["ema45"]
    expansion = (d["vol_ratio"] >= 1.2) if has_vol else (d["range_x"] >= 1.3)

    bull = (
        ((d["ema20"] > d["ema25"]) & (d["ema25"] > d["ema45"]) & (d["close"] > d["ema45"])) * 20
        + ((d["close"] >= d["vwap"]) & (d["ema9"] >= d["vwap"])) * 10
        + ((d["rsi"] >= 55) & (d["macd_hist"] > 0)) * 15
        + ((d["adx"] >= 22) & trend_up) * 10
        + (d["st"] == 1) * 15
        + d["brk_up"] * 10 + d["orb_up"] * 5
        + (expansion & trend_up) * 5 + d["bull_pat"] * 5
        + (d["htf"] == 1) * 15
    )
    bear = (
        ((d["ema20"] < d["ema25"]) & (d["ema25"] < d["ema45"]) & (d["close"] < d["ema45"])) * 20
        + ((d["close"] <= d["vwap"]) & (d["ema9"] <= d["vwap"])) * 10
        + ((d["rsi"] <= 45) & (d["macd_hist"] < 0)) * 15
        + ((d["adx"] >= 22) & ~trend_up) * 10
        + (d["st"] == -1) * 15
        + d["brk_dn"] * 10 + d["orb_dn"] * 5
        + (expansion & ~trend_up) * 5 + d["bear_pat"] * 5
        + (d["htf"] == -1) * 15
    )
    d["score"] = np.minimum(100, np.maximum(bull, bear))
    d["dir"] = np.where(bull >= bear, 1, -1)

    mod = d.index.hour * 60 + d.index.minute
    session_ok = pd.Series(((mod >= 570) & (mod <= 885)) if nse else True, index=d.index)  # 9:30-14:45
    htf_ok = (d["htf"] == 0) | (d["htf"] == d["dir"])
    side_ok = pd.Series(np.where(d["dir"] == 1, d["close"] >= d["vwap"], d["close"] <= d["vwap"]), index=d.index)
    not_stretched = (d["close"] - d["ema20"]).abs() <= 1.5 * d["atr"]

    # CONFLUENCE: ye sab ek saath true ho tabhi signal
    ok = ((d["score"] >= min_score) & (d["adx"] >= 22) & d["bb_ok"] & htf_ok & (d["st"] == d["dir"])
          & side_ok & not_stretched & session_ok)
    d["signal"] = np.where(ok, d["dir"], 0)
    return d


# ================================================================== BACKTEST / LIVE SIMULATION
def simulate(d: pd.DataFrame, cfg: dict, max_hold: int = 48, rr_fixed: int = 0, max_daily_sl: int = 2) -> pd.DataFrame:
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    sig, atrs = d["signal"].to_numpy(), d["atr"].to_numpy()
    n, i, rows, sl_count = len(d), 50, [], {}

    while i < n - 1:
        dkey = d.index[i].date()
        if sig[i] == 0 or sl_count.get(dkey, 0) >= max_daily_sl:  # daily loss limit
            i += 1
            continue
        s, atr = int(sig[i]), atrs[i]
        entry = o[i + 1]
        swing = l[max(0, i - 4): i + 1].min() if s == 1 else h[max(0, i - 4): i + 1].max()
        risk = (entry - (swing - 0.1 * atr)) if s == 1 else ((swing + 0.1 * atr) - entry)
        risk = max(min(max(risk, atr), 2 * atr), entry * 0.0012)  # SL: structure, 1x-2x ATR ke beech
        score, adx = d["score"].iloc[i], d["adx"].iloc[i]
        rr = rr_fixed or (3 if (score >= 88 and adx >= 28) else 2)
        sl, tgt = entry - s * risk, entry + s * risk * rr

        outcome, R, exit_i, cur_sl, be = "OPEN", 0.0, None, sl, False
        end = min(n, i + 1 + max_hold)
        for j in range(i + 1, end):
            hit_sl = l[j] <= cur_sl if s == 1 else h[j] >= cur_sl
            hit_tp = h[j] >= tgt if s == 1 else l[j] <= tgt
            if hit_sl:  # same candle me dono -> SL pehle (conservative)
                outcome, R, exit_i = ("BE EXIT", 0.0, j) if be else ("SL HIT", -1.0, j)
                break
            if hit_tp:
                outcome, R, exit_i = "TARGET HIT", float(rr), j
                break
            if not be and ((h[j] >= entry + risk) if s == 1 else (l[j] <= entry - risk)):
                be, cur_sl = True, entry  # 1R milte hi SL = entry (capital safe)
        else:
            if end - (i + 1) == max_hold:
                outcome, exit_i = "TIMEOUT", end - 1
                R = round((c[exit_i] - entry) * s / risk, 2)

        if outcome == "SL HIT":
            sl_count[dkey] = sl_count.get(dkey, 0) + 1
        step = cfg["step"]
        atm = int(round(entry / step) * step)
        contract = f"{atm} {'CE' if s == 1 else 'PE'}" if cfg["type"] == "OPTION" else ("LONG" if s == 1 else "SHORT")
        rows.append({
            "time": d.index[i + 1], "dir": "BULLISH" if s == 1 else "BEARISH", "contract": contract,
            "entry": round(entry, 2), "sl": round(sl, 2), "target": round(tgt, 2), "rr": f"1:{rr}",
            "risk_unit": round(risk, 4), "score": int(score), "outcome": outcome, "R": round(R, 2),
            "closed": d.index[exit_i] if exit_i is not None else pd.NaT,
        })
        if exit_i is None:
            break
        i = exit_i + 1
    return pd.DataFrame(rows)


def stats(tr: pd.DataFrame) -> dict:
    if tr is None or not len(tr):
        return {}
    cl = tr[tr["outcome"].isin(CLOSED)]
    if not len(cl):
        return {}
    rr_avg = cl["rr"].str[2:].astype(float).mean()
    gain, loss = cl[cl["R"] > 0]["R"].sum(), abs(cl[cl["R"] < 0]["R"].sum())
    return {
        "n": len(cl),
        "tgt": round((cl["outcome"] == "TARGET HIT").mean() * 100, 1),
        "sl": round((cl["outcome"] == "SL HIT").mean() * 100, 1),
        "be": round((cl["outcome"] == "BE EXIT").mean() * 100, 1),
        "exp": round(cl["R"].mean(), 2),
        "pf": round(gain / loss, 2) if loss > 0 else float("inf"),
        "bev": round(100 / (1 + rr_avg), 1),
        "net": round(cl["R"].sum(), 1),
    }


# ================================================================== UI
st.markdown(
    '<div class="hero"><h1>📈 RakeshTRD — AI Confluence Terminal</h1>'
    "<p>1:2 / 1:3 trades • Supertrend + EMA + VWAP + ADX + Donchian + ORB + 1h trend • breakeven protection</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Controls")
    asset = st.selectbox("Market", list(ASSETS.keys()))
    tf = st.selectbox("Timeframe", TIMEFRAMES, index=2)
    level = st.select_slider("Signal Strictness", options=list(LEVELS.keys()), value="Mid",
                             help="Low = zyada trades | High = kam par strong trades")
    rr_label = st.selectbox("Target RR", ["Auto (1:2–1:3)", "1:2", "1:3"])
    rr_fixed = 0 if rr_label.startswith("Auto") else int(rr_label[-1])
    st.subheader("💰 Capital Protection")
    capital = st.number_input("Capital (₹ / $)", min_value=1000.0, value=100000.0, step=5000.0)
    risk_pct = st.slider("Risk per trade (%)", 0.25, 2.0, 1.0, 0.25)
    max_sl = st.slider("Daily SL limit (trades)", 1, 4, 2, help="Itne SL ke baad us din koi naya signal nahi")
    st.caption("Chart har 60 sec me auto-refresh hota hai.")


@st.fragment(run_every=60)
def dashboard(asset, tf, level, rr_fixed, capital, risk_pct, max_sl):
    cfg, min_score = ASSETS[asset], LEVELS[level]
    raw, source = load_ohlcv(asset, tf)
    if raw.empty or len(raw) < 100:
        st.error("Live data nahi mila (market band ho sakta hai ya data source down hai). Thodi der baad try karo.")
        return

    base = add_indicators(raw, load_htf(cfg["yf"]), cfg["nse"])
    base.attrs["has_vol"] = raw["volume"].sum() > 0
    d = add_signals(base, min_score, cfg["nse"])
    trades = simulate(d, cfg, rr_fixed=rr_fixed, max_daily_sl=max_sl)
    s_now = stats(trades)
    tgt_txt = f"{s_now['tgt']}% T / {s_now['sl']}% SL (n={s_now['n']})" if s_now else "n/a"

    live, prev, last = float(d["close"].iloc[-1]), float(d["close"].iloc[-2]), d.iloc[-1]
    m = st.columns(5)
    m[0].metric(asset, f"{live:,.2f}", f"{live - prev:+.2f} ({(live / prev - 1) * 100:+.2f}%)")
    m[1].metric("Trend (1h)", {1: "🟢 Up", -1: "🔴 Down", 0: "—"}[int(last["htf"])])
    m[2].metric("Supertrend", "🟢 Buy" if last["st"] == 1 else "🔴 Sell")
    m[3].metric("ADX", f"{last['adx']:.1f}")
    m[4].metric("Live Score", f"{int(last['score'])}/100")
    st.caption(f"Data source: {source} • sirf closed candles • signal entry = agli candle ka open")

    # ---------- active signal
    active = trades[trades["outcome"] == "OPEN"].tail(1) if len(trades) else trades
    if len(active):
        a = active.iloc[0]
        cls, icon = ("bull", "🟢") if a["dir"] == "BULLISH" else ("bear", "🔴")
        risk_amt = capital * risk_pct / 100
        units = int(risk_amt / a["risk_unit"]) if a["risk_unit"] else 0
        st.markdown(
            f"""<div class="sig {cls}"><div class="tag">ACTIVE SIGNAL • {a['time'].strftime('%d %b, %I:%M %p IST')}</div>
<div class="big">{icon} {a['dir']} — {asset} {a['contract']}</div>
<div class="grid">
<div class="cell"><small>Entry (underlying)</small><b>{a['entry']:,}</b></div>
<div class="cell"><small>Stop Loss</small><b>{a['sl']:,}</b></div>
<div class="cell"><small>Target</small><b>{a['target']:,}</b></div>
<div class="cell"><small>Risk:Reward</small><b>{a['rr']}</b></div>
<div class="cell"><small>Score</small><b>{a['score']}</b></div>
<div class="cell"><small>Max loss (SL par)</small><b>{risk_amt:,.0f}</b></div>
<div class="cell"><small>Position (underlying units)</small><b>{units:,}</b></div>
<div class="cell"><small>Backtest ({level})</small><b>{tgt_txt}</b></div></div>
<div class="note" style="margin-top:8px">Trade ke 1R profit me jate hi SL ko entry par le aao (breakeven). Options me lots = units ÷ lot size, premium SL alag check karo.</div></div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sig none"><div class="tag">NO ACTIVE SIGNAL</div>'
            '<div class="big">⏸️ Wait — confluence poora nahi</div>'
            '<div class="note">Sideways market, kam score, ya trend/filters match nahi. Force trade mat karo.</div></div>',
            unsafe_allow_html=True,
        )

    with st.expander("✅ Live Confluence Checklist (abhi ki candle)"):
        dr = int(last["dir"])
        ema_ok = (last["ema20"] > last["ema25"] > last["ema45"]) if dr == 1 else (last["ema20"] < last["ema25"] < last["ema45"])
        mom_ok = (last["rsi"] >= 55 and last["macd_hist"] > 0) if dr == 1 else (last["rsi"] <= 45 and last["macd_hist"] < 0)
        checks = {
            f"Direction: {'BUY' if dr == 1 else 'SELL'}": True,
            "EMA 20/25/45 stack": bool(ema_ok),
            "VWAP sahi side": bool(dr * (last["close"] - last["vwap"]) >= 0),
            "Supertrend same direction": bool(last["st"] == dr),
            "ADX ≥ 22 (trend hai)": bool(last["adx"] >= 22),
            "1h trend match": bool(last["htf"] == dr),
            "RSI + MACD momentum": bool(mom_ok),
            "Market choppy nahi (BB width)": bool(last["bb_ok"]),
            "Price stretched nahi (≤1.5 ATR)": bool(abs(last["close"] - last["ema20"]) <= 1.5 * last["atr"]),
            f"Score ≥ {min_score}": bool(last["score"] >= min_score),
        }
        for k, v in checks.items():
            st.write(("✅ " if v else "❌ ") + k)

    # ---------- chart
    v = d.tail(150)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=v.index, open=v["open"], high=v["high"], low=v["low"], close=v["close"],
                                 increasing_line_color="#10b981", decreasing_line_color="#ef4444", name=asset), 1, 1)
    fig.add_trace(go.Scatter(x=v.index, y=v["ema20"], name="EMA20", line=dict(width=1.2, color="#38bdf8")), 1, 1)
    fig.add_trace(go.Scatter(x=v.index, y=v["ema45"], name="EMA45", line=dict(width=1.4, color="#f59e0b")), 1, 1)
    fig.add_trace(go.Scatter(x=v.index, y=v["vwap"], name="VWAP", line=dict(width=1.2, dash="dot", color="#a78bfa")), 1, 1)
    fig.add_trace(go.Scatter(x=v.index, y=v["rsi"], name="RSI", line=dict(color="#22d3ee", width=1.3)), 2, 1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ef4444", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#10b981", row=2, col=1)
    if len(trades):
        t = trades[trades["time"] >= v.index[0]]
        for dr_, sym, col in (("BULLISH", "triangle-up", "#10b981"), ("BEARISH", "triangle-down", "#ef4444")):
            tt = t[t["dir"] == dr_]
            fig.add_trace(go.Scatter(x=tt["time"], y=tt["entry"], mode="markers", name=f"{dr_} entry",
                                     marker=dict(symbol=sym, size=13, color=col, line=dict(width=1, color="white"))), 1, 1)
    if len(active):
        a = active.iloc[0]
        for y, col, nm in ((a["entry"], "#e5e7eb", "Entry"), (a["sl"], "#ef4444", "SL"), (a["target"], "#10b981", "Target")):
            fig.add_hline(y=y, line_dash="dash", line_color=col, annotation_text=nm, row=1, col=1)
    fig.update_layout(template="plotly_dark", height=560, xaxis_rangeslider_visible=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=8, r=8, t=10, b=8), legend=dict(orientation="h", y=1.04))
    st.plotly_chart(fig, use_container_width=True)

    # ---------- honest report
    st.subheader("📊 Backtest Report (loaded data par)")
    s = stats(trades)
    if s:
        k = st.columns(5)
        k[0].metric("Closed Trades", s["n"])
        k[1].metric("Target Hit %", f"{s['tgt']}%", f"Breakeven ≈ {s['bev']}%", delta_color="off")
        k[2].metric("SL Hit %", f"{s['sl']}%")
        k[3].metric("Expectancy (R)", s["exp"])
        k[4].metric("Net (R)", s["net"])
        st.caption(f"Breakeven-exit trades: {s['be']}% (capital bacha, na profit na loss) • Profit factor: {s['pf']}")
        ok = s["exp"] > 0 and s["n"] >= 20
        st.caption("✅ Edge dikh raha hai" if ok else "⚠️ Edge abhi prove nahi hua (sample kam ya expectancy negative) — is par paisa mat lagao.")
    else:
        st.info("Abhi tak koi closed trade nahi — strictness Low karke dekho.")

    st.subheader("🎯 Low vs Mid vs High — measured accuracy")
    rows = []
    for nm, sc in LEVELS.items():
        dd = add_signals(base, sc, cfg["nse"])
        s_ = stats(simulate(dd, cfg, rr_fixed=rr_fixed, max_daily_sl=max_sl))
        rows.append({"Level": nm, "Trades": s_.get("n", 0), "Target %": s_.get("tgt", "-"), "SL %": s_.get("sl", "-"),
                     "BE %": s_.get("be", "-"), "Expectancy (R)": s_.get("exp", "-"), "Net (R)": s_.get("net", "-")})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("20 se kam trades = sample chhota. Jis level me Expectancy positive aur trades ≥ 20 ho, wahi use karo.")

    st.subheader("🧾 7-Day Trade History")
    if len(trades):
        h7 = trades[trades["time"] >= datetime.now(IST) - timedelta(days=7)].iloc[::-1].copy()
        h7["time"] = h7["time"].dt.strftime("%d %b %I:%M %p")
        h7["closed"] = h7["closed"].dt.strftime("%d %b %I:%M %p").fillna("-")
        st.dataframe(h7.drop(columns=["risk_unit"]), use_container_width=True, hide_index=True)
    st.caption("⚠️ Educational tool hai, financial advice nahi. Pehle paper trade karo; backtest future ki guarantee nahi.")


dashboard(asset, tf, level, rr_fixed, capital, risk_pct, max_sl)
