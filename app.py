from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

try:
    from broker_feed import fetch_ltp  # optional
except ImportError:
    fetch_ltp = None

IST = ZoneInfo("Asia/Kolkata")
TIMEFRAMES = ["5m", "10m", "15m", "30m", "45m"]

ASSETS = {
    "Nifty": {"yf": "^NSEI", "type": "OPTION", "step": 50, "nse": True,
              "exchange": "NSE", "tsym": "Nifty 50", "token": "99926000"},
    "Sensex": {"yf": "^BSESN", "type": "OPTION", "step": 100, "nse": True,
               "exchange": "BSE", "tsym": "SENSEX", "token": "99919000"},
    "Bitcoin": {"yf": "BTC-USD", "type": "FUTURE", "step": 100, "nse": False,
                "exchange": "CRYPTO_FUT", "tsym": "BTC-FUT", "token": None},
    "ETH": {"yf": "ETH-USD", "type": "FUTURE", "step": 10, "nse": False,
            "exchange": "CRYPTO_FUT", "tsym": "ETH-FUT", "token": None},
}

st.set_page_config(page_title="RakeshTRD AI Terminal", page_icon="📈", layout="wide")

# ------------------------------------------------------------------ STYLE
st.markdown(
    """
<style>
.stApp {background: radial-gradient(circle at top left,#0b1220 0%,#0a0f1c 45%,#05080f 100%); color:#e6edf7;}
.block-container {padding-top:1.2rem; max-width:1300px;}
h1,h2,h3 {letter-spacing:.3px;}
.hero {padding:18px 24px; border-radius:18px; margin-bottom:14px;
  background:linear-gradient(120deg,#0ea5e9 0%,#6366f1 55%,#a855f7 100%);
  box-shadow:0 10px 30px rgba(99,102,241,.35);}
.hero h1 {margin:0; color:#fff; font-size:1.7rem;}
.hero p {margin:2px 0 0; color:#e0e7ff; font-size:.9rem;}
div[data-testid="stMetric"] {background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.08);
  padding:12px 14px; border-radius:14px;}
div[data-testid="stMetricLabel"] {opacity:.7;}
.sig {padding:20px 24px; border-radius:18px; margin:6px 0 14px; border:1px solid rgba(255,255,255,.12);}
.sig.bull {background:linear-gradient(135deg,rgba(16,185,129,.28),rgba(5,46,35,.6)); box-shadow:0 0 30px rgba(16,185,129,.25);}
.sig.bear {background:linear-gradient(135deg,rgba(239,68,68,.28),rgba(60,10,10,.6)); box-shadow:0 0 30px rgba(239,68,68,.25);}
.sig.none {background:rgba(255,255,255,.04);}
.sig .tag {font-size:.75rem; letter-spacing:2px; opacity:.8;}
.sig .big {font-size:1.9rem; font-weight:800; margin:2px 0 10px;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(120px,1fr)); gap:10px;}
.cell {background:rgba(0,0,0,.28); border-radius:12px; padding:10px 12px;}
.cell small {opacity:.65; display:block;}
.cell b {font-size:1.15rem;}
.note {font-size:.78rem; opacity:.65;}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ DATA
def _prep(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    d = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna().copy()
    idx = pd.to_datetime(d.index)
    d.index = idx.tz_localize("UTC").tz_convert(IST) if idx.tz is None else idx.tz_convert(IST)
    return d.sort_index()


@st.cache_data(ttl=60, show_spinner=False)
def load_ohlcv(symbol: str, tf: str, nse: bool) -> pd.DataFrame:
    mins = int(tf[:-1])
    base, period = ("5m", "10d") if mins in (5, 10) else ("15m", "30d")
    try:
        d = _prep(yf.download(symbol, period=period, interval=base, progress=False))
    except Exception:
        return pd.DataFrame()
    if d.empty:
        return d
    if mins not in (5, 15):
        d = (
            d.resample(f"{mins}min", offset="15min" if nse else "0min")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna(subset=["close"])
        )
    # sirf closed candles (repaint nahi hoga)
    if len(d) and d.index[-1] + timedelta(minutes=mins) > datetime.now(IST):
        d = d.iloc[:-1]
    return d


@st.cache_data(ttl=600, show_spinner=False)
def load_htf(symbol: str) -> pd.Series:
    try:
        d = _prep(yf.download(symbol, period="60d", interval="1h", progress=False))
    except Exception:
        return pd.Series(dtype=float)
    if d.empty:
        return pd.Series(dtype=float)
    e20 = d["close"].ewm(span=20, adjust=False).mean()
    e50 = d["close"].ewm(span=50, adjust=False).mean()
    return pd.Series(np.where(e20 > e50, 1, -1), index=d.index).shift(1)


# ------------------------------------------------------------------ INDICATORS
def add_indicators(d: pd.DataFrame, htf: pd.Series) -> pd.DataFrame:
    d = d.copy()
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    has_vol = d["volume"].sum() > 0
    d.attrs["has_vol"] = has_vol

    for s in (9, 20, 25, 45):
        d[f"ema{s}"] = c.ewm(span=s, adjust=False).mean()

    tp = (h + l + c) / 3
    w = d["volume"] if has_vol else pd.Series(1.0, index=d.index)
    day = d.index.date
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
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0)

    d["vol_ratio"] = d["volume"] / d["volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
    d["range_x"] = (h - l) / atr.replace(0, np.nan)

    body = (c - o).abs()
    uw, lw = h - np.maximum(o, c), np.minimum(o, c) - l
    po, pc = o.shift(), c.shift()
    d["bull_pat"] = ((pc < po) & (c > o) & (c >= po) & (o <= pc)) | ((lw >= 2 * body) & (uw <= body) & (c >= o))
    d["bear_pat"] = ((pc > po) & (c < o) & (o >= pc) & (c <= po)) | ((uw >= 2 * body) & (lw <= body) & (o >= c))

    d["htf"] = htf.reindex(d.index, method="ffill").fillna(0) if len(htf) else 0
    return d


def add_signals(d: pd.DataFrame, min_score: int, nse: bool) -> pd.DataFrame:
    d = d.copy()
    trend_up = d["ema20"] > d["ema45"]
    expansion = (d["vol_ratio"] >= 1.2) if d.attrs.get("has_vol") else (d["range_x"] >= 1.3)

    bull = (
        ((d["ema20"] > d["ema25"]) & (d["ema25"] > d["ema45"]) & (d["close"] > d["ema45"])) * 25
        + ((d["close"] >= d["vwap"]) & (d["ema9"] >= d["vwap"])) * 15
        + ((d["rsi"] >= 55) & (d["macd_hist"] > 0)) * 20
        + ((d["adx"] >= 22) & trend_up) * 15
        + (expansion & trend_up) * 10
        + d["bull_pat"] * 10
        + (d["htf"] == 1) * 15
    )
    bear = (
        ((d["ema20"] < d["ema25"]) & (d["ema25"] < d["ema45"]) & (d["close"] < d["ema45"])) * 25
        + ((d["close"] <= d["vwap"]) & (d["ema9"] <= d["vwap"])) * 15
        + ((d["rsi"] <= 45) & (d["macd_hist"] < 0)) * 20
        + ((d["adx"] >= 22) & ~trend_up) * 15
        + (expansion & ~trend_up) * 10
        + d["bear_pat"] * 10
        + (d["htf"] == -1) * 15
    )
    d["score"] = np.minimum(100, np.maximum(bull, bear))
    d["dir"] = np.where(bull >= bear, 1, -1)

    mod = d.index.hour * 60 + d.index.minute
    session_ok = ((mod >= 570) & (mod <= 885)) if nse else True  # 9:30 - 14:45
    htf_ok = (d["htf"] == 0) | (d["htf"] == d["dir"])
    d["signal"] = np.where((d["score"] >= min_score) & (d["adx"] >= 19) & htf_ok & session_ok, d["dir"], 0)
    return d


# ------------------------------------------------------------------ SIMULATION (honest backtest)
def simulate(d: pd.DataFrame, cfg: dict, max_hold: int = 48) -> pd.DataFrame:
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    sig, atrs = d["signal"].to_numpy(), d["atr"].to_numpy()
    n, i, rows = len(d), 50, []

    while i < n - 1:
        if sig[i] == 0:
            i += 1
            continue
        s = int(sig[i])
        entry = o[i + 1]  # next candle open
        risk = max(atrs[i] * 1.2, entry * 0.0015)
        score, adx = d["score"].iloc[i], d["adx"].iloc[i]
        vr = d["vol_ratio"].iloc[i] if d.attrs.get("has_vol") else d["range_x"].iloc[i]
        rr = 6 if (score >= 90 and adx >= 28) else 5 if (score >= 84 or (vr == vr and vr >= 1.5)) else 4
        sl, tgt = entry - s * risk, entry + s * risk * rr

        outcome, R, exit_i = "OPEN", 0.0, None
        end = min(n, i + 1 + max_hold)
        for j in range(i + 1, end):
            hit_sl = l[j] <= sl if s == 1 else h[j] >= sl
            hit_tp = h[j] >= tgt if s == 1 else l[j] <= tgt
            if hit_sl:  # same candle me dono -> SL pehle (conservative)
                outcome, R, exit_i = "SL HIT", -1.0, j
                break
            if hit_tp:
                outcome, R, exit_i = "TARGET HIT", float(rr), j
                break
        else:
            if end - (i + 1) == max_hold:
                outcome, exit_i = "TIMEOUT", end - 1
                R = round((c[exit_i] - entry) * s / risk, 2)

        step = cfg["step"]
        atm = int(round(entry / step) * step)
        if cfg["type"] == "OPTION":
            contract = f"{atm} {'CE' if s == 1 else 'PE'}"
        else:
            contract = "LONG" if s == 1 else "SHORT"
        rows.append(
            {
                "time": d.index[i + 1], "dir": "BULLISH" if s == 1 else "BEARISH", "contract": contract,
                "entry": round(entry, 2), "sl": round(sl, 2), "target": round(tgt, 2),
                "rr": f"1:{rr}", "score": int(score), "outcome": outcome, "R": round(R, 2),
                "closed": d.index[exit_i] if exit_i is not None else pd.NaT,
            }
        )
        if exit_i is None:
            break
        i = exit_i + 1
    return pd.DataFrame(rows)


def stats(tr: pd.DataFrame) -> dict:
    cl = tr[tr["outcome"].isin(["TARGET HIT", "SL HIT", "TIMEOUT"])] if len(tr) else tr
    if cl is None or len(cl) == 0:
        return {}
    wins, losses = cl[cl["R"] > 0]["R"], cl[cl["R"] <= 0]["R"]
    avg_rr = cl[cl["outcome"] != "SL HIT"]["rr"].str[2:].astype(float).mean() if (cl["outcome"] == "TARGET HIT").any() else 4.0
    return {
        "n": len(cl),
        "win": round(len(wins) / len(cl) * 100, 1),
        "exp": round(cl["R"].mean(), 2),
        "pf": round(wins.sum() / abs(losses.sum()), 2) if losses.sum() != 0 else float("inf"),
        "be": round(100 / (1 + avg_rr), 1),
        "net": round(cl["R"].sum(), 1),
    }


# ------------------------------------------------------------------ UI
st.markdown(
    '<div class="hero"><h1>📈 RakeshTRD — AI Multi-Asset Terminal</h1>'
    "<p>Rule-based 1:4 / 1:5 / 1:6 signals • closed-candle only • honest backtest stats</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Controls")
    asset = st.selectbox("Market", list(ASSETS.keys()))
    tf = st.selectbox("Timeframe", TIMEFRAMES, index=2)
    min_score = st.slider("Min signal score", 65, 95, 78, help="Zyada = kam lekin strong signals")
    st.caption("Chart har 60 sec me auto-refresh hota hai.")


@st.fragment(run_every=60)
def dashboard(asset: str, tf: str, min_score: int):
    cfg = ASSETS[asset]
    raw = load_ohlcv(cfg["yf"], tf, cfg["nse"])
    if raw.empty or len(raw) < 80:
        st.error("Live data nahi mila (market band ho sakta hai ya yfinance down hai). Thodi der baad try karo.")
        return

    d = add_signals(add_indicators(raw, load_htf(cfg["yf"])), min_score, cfg["nse"])
    d.attrs["has_vol"] = raw["volume"].sum() > 0
    trades = simulate(d, cfg)

    live = float(d["close"].iloc[-1])
    if fetch_ltp is not None and cfg["token"]:
        try:
            v = float(fetch_ltp(cfg["exchange"], cfg["tsym"], cfg["token"]))
            live = v if v > 0 else live
        except Exception:
            pass
    prev = float(d["close"].iloc[-2])
    last = d.iloc[-1]

    m = st.columns(5)
    m[0].metric(f"{asset}", f"{live:,.2f}", f"{live - prev:+.2f} ({(live / prev - 1) * 100:+.2f}%)")
    m[1].metric("Trend (1h)", {1: "🟢 Up", -1: "🔴 Down", 0: "—"}[int(last["htf"])])
    m[2].metric("ADX", f"{last['adx']:.1f}")
    m[3].metric("RSI", f"{last['rsi']:.1f}")
    m[4].metric("Live Score", f"{int(last['score'])}/100")

    # ---------- active signal card
    active = trades[trades["outcome"] == "OPEN"].tail(1) if len(trades) else trades
    if len(active):
        a = active.iloc[0]
        cls = "bull" if a["dir"] == "BULLISH" else "bear"
        icon = "🟢" if cls == "bull" else "🔴"
        st.markdown(
            f"""<div class="sig {cls}"><div class="tag">ACTIVE SIGNAL • {a['time'].strftime('%d %b, %I:%M %p IST')}</div>
<div class="big">{icon} {a['dir']} — {asset} {a['contract']}</div>
<div class="grid">
<div class="cell"><small>Entry (underlying)</small><b>{a['entry']:,}</b></div>
<div class="cell"><small>Stop Loss</small><b>{a['sl']:,}</b></div>
<div class="cell"><small>Target</small><b>{a['target']:,}</b></div>
<div class="cell"><small>Risk:Reward</small><b>{a['rr']}</b></div>
<div class="cell"><small>Signal Score</small><b>{a['score']}</b></div></div>
<div class="note" style="margin-top:8px">Levels underlying/futures price par hain. Option premium alag chalta hai — strike sirf ATM suggestion hai.</div></div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sig none"><div class="tag">NO ACTIVE SIGNAL</div>'
            '<div class="big">⏸️ Wait — setup abhi ready nahi</div>'
            '<div class="note">Sideways market, kam score, ya higher-timeframe trend se match nahi. Force trade mat karo.</div></div>',
            unsafe_allow_html=True,
        )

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
        for dr, sym, col in (("BULLISH", "triangle-up", "#10b981"), ("BEARISH", "triangle-down", "#ef4444")):
            tt = t[t["dir"] == dr]
            fig.add_trace(go.Scatter(x=tt["time"], y=tt["entry"], mode="markers", name=f"{dr} entry",
                                     marker=dict(symbol=sym, size=13, color=col, line=dict(width=1, color="white"))), 1, 1)
    if len(active):
        a = active.iloc[0]
        for y, col, nm in ((a["entry"], "#e5e7eb", "Entry"), (a["sl"], "#ef4444", "SL"), (a["target"], "#10b981", "Target")):
            fig.add_hline(y=y, line_dash="dash", line_color=col, annotation_text=nm, row=1, col=1)
    fig.update_layout(template="plotly_dark", height=560, xaxis_rangeslider_visible=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=8, r=8, t=10, b=8), legend=dict(orientation="h", y=1.04))
    st.plotly_chart(fig, use_container_width=True)

    # ---------- honest stats
    st.subheader("📊 Backtest Report (loaded data par)")
    s = stats(trades)
    if s:
        k = st.columns(5)
        k[0].metric("Closed Trades", s["n"])
        k[1].metric("Win Rate", f"{s['win']}%", f"Breakeven {s['be']}%", delta_color="off")
        k[2].metric("Expectancy (R)", s["exp"])
        k[3].metric("Profit Factor", s["pf"])
        k[4].metric("Net (R)", s["net"])
        verdict = "✅ Edge dikh raha hai" if s["exp"] > 0 and s["n"] >= 15 else "⚠️ Abhi edge prove nahi hua (sample kam ya expectancy negative)"
        st.caption(f"{verdict}. 1:4 RR me sirf ~20% win rate par breakeven hota hai, par losing streaks lambi hoti hain.")
    else:
        st.info("Abhi tak koi closed trade nahi — score slider kam karke dekho.")

    st.subheader("🧾 7-Day Trade History")
    if len(trades):
        cut = datetime.now(IST) - timedelta(days=7)
        h7 = trades[trades["time"] >= cut].iloc[::-1].copy()
        h7["time"] = h7["time"].dt.strftime("%d %b %I:%M %p")
        h7["closed"] = h7["closed"].dt.strftime("%d %b %I:%M %p").fillna("-")
        st.dataframe(h7, use_container_width=True, hide_index=True)
    st.caption("⚠️ Educational tool hai, financial advice nahi. Pehle paper trade karo; past backtest future guarantee nahi.")


dashboard(asset, tf, min_score)
