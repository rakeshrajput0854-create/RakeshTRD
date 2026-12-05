from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from plotly.subplots import make_subplots
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

IST = ZoneInfo("Asia/Kolkata")
TIMEFRAMES = ["5m", "10m", "15m", "30m", "45m"]
LEVELS = {"Low": 4, "Mid": 5, "High": 6}  # SMC checklist me kitne points (6 me se) chahiye
HORIZON = 24  # AI label: itne candles me T1 mila ya SL

ASSETS = {
    "Bitcoin": {"yf": "BTC-USD", "tv": "BINANCE:BTCUSDT", "type": "FUTURE", "step": 100, "nse": False},
    "ETH": {"yf": "ETH-USD", "tv": "BINANCE:ETHUSDT", "type": "FUTURE", "step": 10, "nse": False},
    "Nifty": {"yf": "^NSEI", "tv": "NSE:NIFTY", "type": "OPTION", "step": 50, "nse": True},
    "Sensex": {"yf": "^BSESN", "tv": "BSE:SENSEX", "type": "OPTION", "step": 100, "nse": True},
}
TV_INTERVAL = {"5m": "5", "10m": "5", "15m": "15", "30m": "30", "45m": "45"}

FEATS = ["rsi", "adx", "atr_pct", "d_ema20", "d_ema100", "bb_pos", "macd_n", "st", "htf", "range_x",
         "ret1", "ret3", "hour", "buy_score", "sell_score", "vol_f"]

st.set_page_config(page_title="Rakesh AI SMC Terminal", page_icon="📈", layout="wide")

st.markdown(
    """
<style>
.stApp {background:#0b0e14; color:#e6edf7;}
.block-container {padding-top:1rem; max-width:1300px;}
.hero {padding:16px 22px; border-radius:16px; margin-bottom:12px;
  background:linear-gradient(120deg,#1d4ed8 0%,#6366f1 55%,#a855f7 100%); box-shadow:0 10px 30px rgba(99,102,241,.3);}
.hero h1 {margin:0; color:#fff; font-size:1.6rem;} .hero p {margin:2px 0 0; color:#e0e7ff; font-size:.88rem;}
div[data-testid="stMetric"] {background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.08); padding:10px 12px; border-radius:12px;}
.sig {padding:18px 22px; border-radius:16px; margin:6px 0 12px; border:1px solid rgba(255,255,255,.12);}
.sig.bull {background:linear-gradient(135deg,rgba(16,185,129,.28),rgba(5,46,35,.6)); box-shadow:0 0 28px rgba(16,185,129,.22);}
.sig.bear {background:linear-gradient(135deg,rgba(239,68,68,.28),rgba(60,10,10,.6)); box-shadow:0 0 28px rgba(239,68,68,.22);}
.sig.none {background:rgba(255,255,255,.04);}
.sig .tag {font-size:.72rem; letter-spacing:2px; opacity:.8;} .sig .big {font-size:1.7rem; font-weight:800; margin:2px 0 10px;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(115px,1fr)); gap:9px;}
.cell {background:rgba(0,0,0,.3); border-radius:11px; padding:9px 11px;} .cell small {opacity:.65; display:block;} .cell b {font-size:1.05rem;}
.note {font-size:.76rem; opacity:.65;}
table.tvt {border-collapse:collapse; width:100%; font-size:.92rem;}
table.tvt th {background:#1d4ed8; color:#fff; padding:7px; text-align:center;}
table.tvt td {background:#2a2e39; border:1px solid #434651; padding:6px 10px; text-align:center;}
table.tvt td.g {background:#2e7d4f;} table.tvt td.r {background:#b94a48;} table.tvt td.b {background:#1d4ed8; font-weight:700;}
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


@st.cache_data(ttl=60, show_spinner=False)
def load_ohlcv(asset: str, tf: str) -> pd.DataFrame:
    cfg, mins = ASSETS[asset], int(tf[:-1])
    base_m, days = (5, 30) if mins in (5, 10) else (15, 59)
    try:
        d = _prep(yf.download(cfg["yf"], period=f"{days}d", interval=f"{base_m}m", progress=False))
    except Exception:
        return pd.DataFrame()
    if d.empty:
        return d
    if mins not in (5, 15):
        d = (d.resample(f"{mins}min", offset="15min" if cfg["nse"] else "0min")
             .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
             .dropna(subset=["close"]))
    if len(d) and d.index[-1] + timedelta(minutes=mins) > datetime.now(IST):
        d = d.iloc[:-1]  # sirf closed candles
    return d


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


# ================================================================== SMC FEATURES (6-point setup)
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


def _recent(s: pd.Series, n: int) -> pd.Series:
    return s.astype(float).rolling(n, min_periods=1).max() > 0


def add_features(d: pd.DataFrame, htf: pd.Series, nse: bool) -> pd.DataFrame:
    d = d.copy()
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    has_vol = d["volume"].sum() > 0
    day = d.index.date

    for s in (9, 20, 100):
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
    pdi, mdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr, 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0)

    # Bollinger (20,2)
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["bb_up"], d["bb_lo"] = ma + 2 * sd, ma - 2 * sd
    d["bb_w"] = 4 * sd / ma
    d["bb_ok"] = d["bb_w"] > d["bb_w"].rolling(100, min_periods=30).quantile(0.25)  # chop filter
    d["bb_pos"] = ((c - ma) / (2 * sd.replace(0, np.nan))).fillna(0)

    # Market structure: confirmed swing high / low (3 left, 3 right, no look-ahead)
    sh = h.shift(3).where(h.shift(3) == h.rolling(7).max()).ffill()
    sl_ = l.shift(3).where(l.shift(3) == l.rolling(7).min()).ffill()
    lvl_hi, lvl_lo = sh.shift(1), sl_.shift(1)

    bos_dn = (c < lvl_lo) & (c.shift() >= lvl_lo.shift())          # structure break neeche
    bos_up = (c > lvl_hi) & (c.shift() <= lvl_hi.shift())          # structure break upar
    sweep_hi = (h > lvl_hi) & (c < lvl_hi)                         # liquidity sweep upar (sell)
    sweep_lo = (l < lvl_lo) & (c > lvl_lo)                         # liquidity sweep neeche (buy)
    fvg_dn = (l.shift(2) - h) > 0.2 * atr                          # bearish imbalance
    fvg_up = (l - h.shift(2)) > 0.2 * atr                          # bullish imbalance
    rej_dn = _recent(h >= d["bb_up"], 4) & (c < d["bb_up"]) & (c < o)
    rej_up = _recent(l <= d["bb_lo"], 4) & (c > d["bb_lo"]) & (c > o)

    htf_s = htf.reindex(d.index, method="ffill").fillna(0) if len(htf) else pd.Series(0, index=d.index)
    d["htf"] = htf_s
    slope = d["ema100"] - d["ema100"].shift(5)

    sell_pts = pd.concat([
        (c < d["ema100"]) & (slope < 0) & (htf_s != 1),            # 1 Trend
        rej_dn,                                                      # 2 Bollinger rejection
        _recent(bos_dn, 6),                                          # 3 BOS
        _recent(sweep_hi, 6),                                        # 4 Liquidity sweep
        _recent(fvg_dn, 6),                                          # 5 FVG
        (d["rsi"] < 50) & (d["macd_hist"] < 0) & (d["adx"] >= 20),  # 6 Momentum
    ], axis=1)
    buy_pts = pd.concat([
        (c > d["ema100"]) & (slope > 0) & (htf_s != -1),
        rej_up, _recent(bos_up, 6), _recent(sweep_lo, 6), _recent(fvg_up, 6),
        (d["rsi"] > 50) & (d["macd_hist"] > 0) & (d["adx"] >= 20),
    ], axis=1)
    for k, name in enumerate(["trend", "bb", "bos", "sweep", "fvg", "mom"]):
        d[f"sell_{name}"], d[f"buy_{name}"] = sell_pts.iloc[:, k].to_numpy(), buy_pts.iloc[:, k].to_numpy()
    d["sell_score"], d["buy_score"] = sell_pts.sum(axis=1).astype(int), buy_pts.sum(axis=1).astype(int)

    # AI features
    d["atr_pct"] = atr / c
    d["d_ema20"], d["d_ema100"] = (c - d["ema20"]) / atr, (c - d["ema100"]) / atr
    d["macd_n"] = d["macd_hist"] / atr
    d["range_x"] = ((h - l) / atr).fillna(1)
    d["ret1"], d["ret3"] = (c - c.shift()) / atr, (c - c.shift(3)) / atr
    d["hour"] = d.index.hour + d.index.minute / 60
    d["vol_f"] = (d["volume"] / d["volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)).fillna(1) if has_vol else 1.0
    return d


# ================================================================== AI LAYER (walk-forward, no leakage)
def make_labels(d: pd.DataFrame):
    o, h, l = d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy()
    atr = d["atr"].to_numpy()
    n = len(d)
    yl, ys = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n - 1 - HORIZON):
        e = o[i + 1]
        risk = max(1.2 * atr[i], e * 0.0012)
        rl = rs = 0.0
        for j in range(i + 1, i + 1 + HORIZON):  # long
            if l[j] <= e - risk:
                break
            if h[j] >= e + risk:
                rl = 1.0
                break
        for j in range(i + 1, i + 1 + HORIZON):  # short
            if h[j] >= e + risk:
                break
            if l[j] <= e - risk:
                rs = 1.0
                break
        yl[i], ys[i] = rl, rs
    return yl, ys


def ai_predict(d: pd.DataFrame):
    X = d[FEATS].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy()
    yl, ys = make_labels(d)
    n, K = len(d), 5
    b = np.linspace(0, n, K + 1).astype(int)
    pl, ps = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(2, K):
        tr_end = b[k] - HORIZON  # purge: label overlap nahi
        for y, out in ((yl, pl), (ys, ps)):
            idx = np.arange(0, max(tr_end, 0))
            idx = idx[~np.isnan(y[idx])]
            if len(idx) < 300 or len(np.unique(y[idx])) < 2:
                continue
            m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                               min_samples_leaf=40, l2_regularization=1.0, random_state=7)
            m.fit(X[idx], y[idx])
            out[b[k]:b[k + 1]] = m.predict_proba(X[b[k]:b[k + 1]])[:, 1]
    d = d.copy()
    d["p_long"], d["p_short"] = pl, ps
    info = {}
    for nm, y, p in (("long", yl, pl), ("short", ys, ps)):
        mk = ~np.isnan(p) & ~np.isnan(y)
        info[nm] = {"auc": float(roc_auc_score(y[mk], p[mk])) if mk.sum() > 100 and len(np.unique(y[mk])) > 1 else float("nan"),
                    "base": float(np.nanmean(y[mk])) if mk.sum() else float("nan"), "n": int(mk.sum())}
    return d, info


@st.cache_data(show_spinner="🤖 AI model train ho raha hai (naye candle par hi)...")
def compute_all(asset: str, tf: str, last_ts: str, _raw: pd.DataFrame, _htf: pd.Series):
    base = add_features(_raw, _htf, ASSETS[asset]["nse"])
    return ai_predict(base)


# ================================================================== SIGNALS + SIMULATION
def add_signals(d: pd.DataFrame, min_score: int, nse: bool, ai_on: bool, ai_thr: float) -> pd.DataFrame:
    d = d.copy()
    buy, sell = d["buy_score"].to_numpy(), d["sell_score"].to_numpy()
    dirn = np.where(buy > sell, 1, np.where(sell > buy, -1, 0))
    score = np.maximum(buy, sell)
    dr = pd.Series(dirn, index=d.index)
    htf_ok = (d["htf"] == 0) | (d["htf"] == dr)
    mod = d.index.hour * 60 + d.index.minute
    session_ok = pd.Series(((mod >= 570) & (mod <= 885)) if nse else True, index=d.index)  # 9:30-14:45
    ok = (dr != 0) & (score >= min_score) & htf_ok & d["bb_ok"] & session_ok & (d["adx"] >= 18)
    d["ai_p"] = np.where(dirn == 1, d["p_long"], np.where(dirn == -1, d["p_short"], np.nan))
    if ai_on:
        ok = ok & (d["ai_p"] >= ai_thr)  # NaN = False
    d["dir"], d["score"] = dirn, score
    d["signal"] = np.where(ok, dirn, 0)
    return d


def simulate(d: pd.DataFrame, cfg: dict, max_hold: int = 60, max_daily_sl: int = 2) -> pd.DataFrame:
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    sig, atrs, n = d["signal"].to_numpy(), d["atr"].to_numpy(), len(d)
    TR, FR = (1.0, 2.0, 3.0), 1 / 3
    i, rows, sl_count = 120, [], {}

    while i < n - 1:
        dkey = d.index[i].date()
        if sig[i] == 0 or sl_count.get(dkey, 0) >= max_daily_sl:
            i += 1
            continue
        s, atr, entry = int(sig[i]), atrs[i], o[i + 1]
        swing = l[max(0, i - 4): i + 1].min() if s == 1 else h[max(0, i - 4): i + 1].max()
        risk = (entry - (swing - 0.1 * atr)) if s == 1 else ((swing + 0.1 * atr) - entry)
        risk = max(min(max(risk, atr), 2.2 * atr), entry * 0.0012)
        tg = [entry + s * risk * k for k in TR]
        cur_sl, hits, R, outcome, exit_i = entry - s * risk, [False] * 3, 0.0, "OPEN", None
        end = min(n, i + 1 + max_hold)

        for j in range(i + 1, end):
            if (l[j] <= cur_sl) if s == 1 else (h[j] >= cur_sl):  # SL pehle (conservative)
                rem = 1 - FR * sum(hits)
                R += rem * (cur_sl - entry) * s / risk
                outcome = "SL HIT" if not hits[0] else ("T1 + BE" if not hits[1] else "T2 + T1 stop")
                exit_i = j
                break
            for k in range(3):
                if not hits[k] and ((h[j] >= tg[k]) if s == 1 else (l[j] <= tg[k])):
                    hits[k] = True
                    R += FR * TR[k]
                    if k == 0:
                        cur_sl = entry          # T1 ke baad SL = entry (capital safe)
                    elif k == 1:
                        cur_sl = tg[0]          # T2 ke baad SL = T1
            if all(hits):
                outcome, exit_i = "T3 HIT", j
                break
        else:
            if end - (i + 1) == max_hold:
                exit_i = end - 1
                R += (1 - FR * sum(hits)) * (c[exit_i] - entry) * s / risk
                outcome = "TIMEOUT"

        if outcome == "SL HIT":
            sl_count[dkey] = sl_count.get(dkey, 0) + 1
        atm = int(round(entry / cfg["step"]) * cfg["step"])
        contract = f"{atm} {'CE' if s == 1 else 'PE'}" if cfg["type"] == "OPTION" else ("LONG" if s == 1 else "SHORT")
        ai_p = d["ai_p"].iloc[i]
        rows.append({
            "time": d.index[i + 1], "dir": "BULLISH" if s == 1 else "BEARISH", "contract": contract,
            "tag": "VIP" if d["score"].iloc[i] >= 5 else "STD", "score": int(d["score"].iloc[i]),
            "ai_p": None if ai_p != ai_p else round(float(ai_p), 3),
            "entry": round(entry, 2), "sl": round(entry - s * risk, 2),
            "t1": round(tg[0], 2), "t2": round(tg[1], 2), "t3": round(tg[2], 2),
            "risk_unit": risk, "outcome": outcome, "R": round(R, 2),
            "h1": hits[0], "h2": hits[1], "h3": hits[2],
            "closed": d.index[exit_i] if exit_i is not None else pd.NaT,
        })
        if exit_i is None:
            break
        i = exit_i + 1
    return pd.DataFrame(rows)


def stats(tr: pd.DataFrame) -> dict:
    if tr is None or not len(tr):
        return {}
    cl = tr[tr["outcome"] != "OPEN"]
    if not len(cl):
        return {}
    gain, loss = cl[cl["R"] > 0]["R"].sum(), abs(cl[cl["R"] < 0]["R"].sum())
    cum = cl["R"].cumsum()
    return {
        "n": len(cl), "t1": int(cl["h1"].sum()), "t2": int(cl["h2"].sum()), "t3": int(cl["h3"].sum()),
        "sl": int((cl["outcome"] == "SL HIT").sum()), "win": int((cl["R"] > 0).sum()),
        "exp": round(cl["R"].mean(), 2), "net": round(cl["R"].sum(), 1),
        "pf": round(gain / loss, 2) if loss > 0 else float("inf"),
        "dd": round((cum - cum.cummax()).min(), 1),
    }


def tv_table(s: dict) -> str:
    n = s["n"]
    pct = lambda x: f"{x / n * 100:.1f}%"
    rows = [("Total trades", n, "100%", ""), ("T1 reached", s["t1"], pct(s["t1"]), "g"), ("T2 reached", s["t2"], pct(s["t2"]), "g"),
            ("T3 reached", s["t3"], pct(s["t3"]), "g"), ("SL Hit (full loss)", s["sl"], pct(s["sl"]), "r")]
    body = "".join(f"<tr><td>{a}</td><td class='{c}'>{b}</td><td class='{c}'>{p}</td></tr>" for a, b, p, c in rows)
    body += f"<tr><td class='b'>Profit trades</td><td class='b'>{s['win']}</td><td class='b'>{pct(s['win'])}</td></tr>"
    return f"<table class='tvt'><tr><th colspan=3>Rakesh AI SMC v1</th></tr>{body}</table>"


def tv_widget(symbol: str, interval: str):
    html = f"""<div class="tradingview-widget-container" style="height:560px"><div id="tv" style="height:560px"></div>
<script src="https://s3.tradingview.com/tv.js"></script>
<script>new TradingView.widget({{"autosize":true,"symbol":"{symbol}","interval":"{interval}","timezone":"Asia/Kolkata",
"theme":"dark","style":"1","locale":"en","enable_publishing":false,"allow_symbol_change":true,"container_id":"tv"}});</script></div>"""
    components.html(html, height=570)


def ask_claude(prompt: str) -> str:
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=st.secrets["anthropic_key"])
        r = client.messages.create(model="claude-sonnet-5-5", max_tokens=600, messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
    except Exception as e:
        return f"AI Analyst abhi available nahi ({type(e).__name__}). Secrets me anthropic_key aur requirements me anthropic add karo."


# ===== UI =====
st.markdown('<div class="hero"><h1>📈 Rakesh AI SMC Terminal</h1>'
            "<p>SMC 6-point setup • T1/T2/T3 • breakeven protection • walk-forward AI filter • TradingView chart</p></div>",
            unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Controls")
    asset = st.selectbox("Market", list(ASSETS.keys()))
    tf = st.selectbox("Timeframe", TIMEFRAMES, index=2)
    level = st.select_slider("Setup Strictness (SMC points)", options=list(LEVELS.keys()), value="Mid",
                             help="Low=4/6, Mid=5/6 (VIP), High=6/6")
    st.subheader("🤖 AI Filter")
    ai_on = st.toggle("AI probability filter", value=True)
    ai_thr = st.slider("AI min probability (T1)", 0.40, 0.75, 0.50, 0.01)
    st.subheader("💰 Capital Protection")
    capital = st.number_input("Capital", min_value=1000.0, value=100000.0, step=5000.0)
    risk_pct = st.slider("Risk per trade (%)", 0.25, 2.0, 1.0, 0.25)
    max_sl = st.slider("Daily SL limit", 1, 4, 2)
    st.caption("Chart har 60 sec me refresh hota hai.")


@st.fragment(run_every=60)
def dashboard(asset, tf, level, ai_on, ai_thr, capital, risk_pct, max_sl):
    cfg, mins = ASSETS[asset], int(tf[:-1])
    raw = load_ohlcv(asset, tf)
    if raw.empty or len(raw) < 400:
        st.error("Data nahi mila ya kam hai (market band ho sakta hai). Thodi der baad try karo.")
        return
    base, info = compute_all(asset, tf, str(raw.index[-1]), raw, load_htf(cfg["yf"]))
    d = add_signals(base, LEVELS[level], cfg["nse"], ai_on, ai_thr)
    trades = simulate(d, cfg, max_daily_sl=max_sl)
    s = stats(trades)
    last = d.iloc[-1]
    live, prev = float(last["close"]), float(d["close"].iloc[-2])

    m = st.columns(5)
    m[0].metric(asset, f"{live:,.2f}", f"{live - prev:+.2f} ({(live / prev - 1) * 100:+.2f}%)")
    m[1].metric("SMC Score", f"B {int(last['buy_score'])}/6 • S {int(last['sell_score'])}/6")
    m[2].metric("1h Trend", {1: "🟢 Up", -1: "🔴 Down", 0: "—"}[int(last["htf"])])
    m[3].metric("ADX", f"{last['adx']:.1f}")
    pl, ps = last["p_long"], last["p_short"]
    m[4].metric("AI P(T1) L/S", "—" if pl != pl else f"{pl * 100:.0f}% / {ps * 100:.0f}%")

    t_chart, t_tv, t_rep, t_hist = st.tabs(["📈 AI Chart", "📺 TradingView", "📊 Report", "🧾 History"])

    with t_chart:
        active = trades[trades["outcome"] == "OPEN"].tail(1) if len(trades) else trades
        if len(active):
            a = active.iloc[0]
            cls, icon = ("bull", "🟢") if a["dir"] == "BULLISH" else ("bear", "🔴")
            risk_amt = capital * risk_pct / 100
            units = int(risk_amt / a["risk_unit"]) if a["risk_unit"] else 0
            aip = "—" if a["ai_p"] is None else f"{a['ai_p'] * 100:.0f}%"
            st.markdown(
                f"""<div class="sig {cls}"><div class="tag">ACTIVE • {a['time'].strftime('%d %b, %I:%M %p IST')}</div>
<div class="big">{icon} {a['tag']} {'BUY' if cls == 'bull' else 'SELL'} SETUP ({a['score']}/6) — {asset} {a['contract']}</div>
<div class="grid"><div class="cell"><small>Entry</small><b>{a['entry']:,}</b></div>
<div class="cell"><small>Stop Loss</small><b>{a['sl']:,}</b></div>
<div class="cell"><small>T1 (1R)</small><b>{a['t1']:,}</b></div>
<div class="cell"><small>T2 (2R)</small><b>{a['t2']:,}</b></div>
<div class="cell"><small>T3 (3R)</small><b>{a['t3']:,}</b></div>
<div class="cell"><small>AI P(T1)</small><b>{aip}</b></div>
<div class="cell"><small>Max loss</small><b>{risk_amt:,.0f}</b></div>
<div class="cell"><small>Units</small><b>{units:,}</b></div></div>
<div class="note" style="margin-top:8px"><b>Plan:</b> 1/3 position T1 par book karo → SL entry par → 1/3 T2 par → SL T1 par → baaki T3. Options me lots = units ÷ lot size.</div></div>""",
                unsafe_allow_html=True)
        else:
            st.markdown('<div class="sig none"><div class="tag">NO ACTIVE SETUP</div><div class="big">⏸️ Wait — setup poora nahi</div>'
                        '<div class="note">SMC points, AI probability ya trend filter match nahi. Force trade mat karo.</div></div>',
                        unsafe_allow_html=True)

        v = d.tail(160)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.02)
        fig.add_trace(go.Scatter(x=v.index, y=v["bb_up"], line=dict(width=0.8, color="rgba(45,212,191,.8)"), name="BB up", showlegend=False), 1, 1)
        fig.add_trace(go.Scatter(x=v.index, y=v["bb_lo"], line=dict(width=0.8, color="rgba(168,85,247,.8)"), fill="tonexty",
                                 fillcolor="rgba(168,85,247,.10)", name="BB low", showlegend=False), 1, 1)
        fig.add_trace(go.Candlestick(x=v.index, open=v["open"], high=v["high"], low=v["low"], close=v["close"],
                                     increasing_line_color="#26a69a", decreasing_line_color="#ef5350", name=asset), 1, 1)
        fig.add_trace(go.Scatter(x=v.index, y=v["ema100"], name="EMA100", line=dict(width=2, color="#2962ff")), 1, 1)
        fig.add_trace(go.Scatter(x=v.index, y=v["rsi"], name="RSI", line=dict(color="#22d3ee", width=1.2)), 2, 1)
        fig.add_hline(y=70, line_dash="dot", line_color="#ef5350", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#26a69a", row=2, col=1)
        if len(trades):
            t = trades[trades["time"] >= v.index[0]]
            for dr_, sym, col, txt, pos in (("BULLISH", "triangle-up", "#26a69a", "BUY", "bottom center"),
                                            ("BEARISH", "triangle-down", "#ef5350", "SELL", "top center")):
                tt = t[t["dir"] == dr_]
                fig.add_trace(go.Scatter(x=tt["time"], y=tt["entry"], mode="markers+text", text=[txt] * len(tt), textposition=pos,
                                         textfont=dict(color=col), name=txt,
                                         marker=dict(symbol=sym, size=14, color=col)), 1, 1)
            lt = trades.iloc[-1]
            if lt["time"] >= v.index[0]:
                x0 = lt["time"]
                x1 = (lt["closed"] if lt["closed"] == lt["closed"] else x0 + timedelta(minutes=mins * 12)) + timedelta(minutes=mins)
                fig.add_shape(type="rect", x0=x0, x1=x1, y0=lt["entry"], y1=lt["sl"], fillcolor="rgba(239,83,80,.20)",
                              line=dict(color="#ef5350", width=1), row=1, col=1)
                fig.add_shape(type="rect", x0=x0, x1=x1, y0=lt["entry"], y1=lt["t3"], fillcolor="rgba(38,166,154,.15)",
                              line=dict(color="#26a69a", width=1), row=1, col=1)
                for y in (lt["t1"], lt["t2"]):
                    fig.add_shape(type="line", x0=x0, x1=x1, y0=y, y1=y, line=dict(color="#ffa726", dash="dot", width=2), row=1, col=1)
                fig.add_annotation(x=x0, y=lt["sl"], xanchor="left", yanchor="top", showarrow=False, align="left",
                                   bgcolor="#ef5350" if lt["dir"] == "BEARISH" else "#26a69a", font=dict(color="white", size=11),
                                   text=(f"{lt['tag']} {'SELL' if lt['dir'] == 'BEARISH' else 'BUY'} SETUP ({lt['score']}/6)<br>"
                                         f"Entry: {lt['entry']}<br>SL: {lt['sl']}<br>T1: {lt['t1']}<br>T2: {lt['t2']}<br>T3: {lt['t3']}"),
                                   row=1, col=1)
        fig.update_layout(template="plotly_dark", height=620, xaxis_rangeslider_visible=False, paper_bgcolor="#0b0e14",
                          plot_bgcolor="#0b0e14", margin=dict(l=6, r=6, t=8, b=6), legend=dict(orientation="h", y=1.03))
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("✅ Live SMC Checklist (abhi ki candle)"):
            side = "buy" if last["buy_score"] >= last["sell_score"] else "sell"
            names = {"trend": "Trend (EMA100 + 1h)", "bb": "Bollinger rejection", "bos": "Structure break (BOS)",
                     "sweep": "Liquidity sweep", "fvg": "Imbalance (FVG)", "mom": "Momentum (RSI/MACD/ADX)"}
            st.write(f"**Side: {side.upper()}**")
            for k, nm in names.items():
                st.write(("✅ " if last[f"{side}_{k}"] else "❌ ") + nm)

        st.markdown("**🤖 AI Analyst (Claude)**")
        if st.button("Is setup ko explain karo"):
            side = "BUY" if last["buy_score"] >= last["sell_score"] else "SELL"
            st.session_state["ai_note"] = ask_claude(
                f"Tum ek risk-conscious trading analyst ho. Hinglish me 5-6 line me batao. Market {asset} {tf}, price {live:.2f}, "
                f"side {side}, SMC score buy {int(last['buy_score'])}/6 sell {int(last['sell_score'])}/6, ADX {last['adx']:.1f}, "
                f"RSI {last['rsi']:.1f}, 1h trend {int(last['htf'])}, AI P(T1) long {pl:.2f} short {ps:.2f}. "
                "Kya strong hai, kya risky hai, aur SL kahan invalid karega. Profit ya no-loss ka koi wada mat karna.")
        if st.session_state.get("ai_note"):
            st.info(st.session_state["ai_note"])

    with t_tv:
        tv_widget(cfg["tv"], TV_INTERVAL[tf])
        st.caption("Ye asli TradingView chart hai (free widget). TradingView ka data/indicator code seedha app me nahi aa sakta; "
                   "signals upar wale AI Chart tab me hain.")

    with t_rep:
        if s:
            c1, c2 = st.columns([1, 1.2])
            with c1:
                st.markdown(tv_table(s), unsafe_allow_html=True)
            with c2:
                k = st.columns(2)
                k[0].metric("Expectancy (R/trade)", s["exp"])
                k[1].metric("Net R", s["net"])
                k[0].metric("Profit Factor", s["pf"])
                k[1].metric("Max Drawdown (R)", s["dd"])
                st.caption("SL Hit tabhi gina jata hai jab T1 se pehle SL laga. T1 ke baad SL entry par hota hai, isliye % 100 se zyada nahi banta.")
            cl = trades[trades["outcome"] != "OPEN"]
            eq = go.Figure(go.Scatter(x=cl["time"], y=cl["R"].cumsum(), mode="lines+markers", line=dict(color="#6366f1")))
            eq.update_layout(template="plotly_dark", height=260, title="Equity curve (R)", paper_bgcolor="#0b0e14",
                             plot_bgcolor="#0b0e14", margin=dict(l=6, r=6, t=34, b=6))
            st.plotly_chart(eq, use_container_width=True)
            ok = s["exp"] > 0 and s["n"] >= 20
            st.caption("✅ Edge dikh raha hai" if ok else "⚠️ Edge prove nahi hua (trades < 20 ya expectancy negative). Is par asli paisa mat lagao.")
        else:
            st.info("Abhi tak koi closed trade nahi — strictness Low karo ya AI filter band karke dekho.")

        st.markdown("**🤖 AI Model Skill (out-of-sample)**")
        sk = pd.DataFrame([{"Side": k.upper(), "Samples": v_["n"], "Base hit-rate": f"{v_['base'] * 100:.1f}%" if v_["n"] else "-",
                            "AUC": "-" if v_["auc"] != v_["auc"] else round(v_["auc"], 3)} for k, v_ in info.items()])
        st.dataframe(sk, hide_index=True, use_container_width=True)
        st.caption("AUC 0.50 = AI ko koi edge nahi (random). 0.55+ = halka edge, 0.60+ = achha. Ye model sirf purane data se seekh kar "
                   "agle hisse ko predict karta hai, isliye number imaandaar hai.")

    with t_hist:
        if len(trades):
            h7 = trades[trades["time"] >= datetime.now(IST) - timedelta(days=7)].iloc[::-1].copy()
            h7["time"] = h7["time"].dt.strftime("%d %b %I:%M %p")
            h7["closed"] = h7["closed"].dt.strftime("%d %b %I:%M %p").fillna("-")
            st.dataframe(h7[["time", "tag", "dir", "contract", "score", "ai_p", "entry", "sl", "t1", "t2", "t3", "outcome", "R", "closed"]],
                         use_container_width=True, hide_index=True)
        else:
            st.info("Pichle 7 din me koi trade nahi.")
    st.caption("⚠️ Educational tool. Koi bhi system loss ki guarantee nahi deta. Pehle paper trade karo.")


dashboard(asset, tf, level, ai_on, ai_thr, capital, risk_pct, max_sl)
