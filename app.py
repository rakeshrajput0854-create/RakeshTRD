import json
import math
import traceback
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

IST = ZoneInfo("Asia/Kolkata")
DB_FILE = "rakesh_trades.json"
VALID_MIN = 240       # trade kitni der valid (minutes)
HORIZON = 24          # AI label horizon (candles)
LEVELS = {"Low": 4, "Mid": 5, "High": 6}
IND = ("nse", "nse_eq", "bse")   # Indian exchanges (greeks IV se calculate, 15:30 close)
IV_RICH = 1.25         # ATM IV / realized vol isse upar = option mehenga
SUSTAIN_MIN = 20       # breakout follow-through check (minutes)
APP_VER = "v8"           # code badalne par ise badlo: purana cache apne aap invalid ho jata hai
TFS = ["5m", "10m", "15m", "30m"]
DEDUP_MIN = 15         # same direction ke trade itne min ke andar dobara count nahi hote (sab TF milakar)
PAUSE_MIN = 8          # itne live closed trade ke baad negative expectancy wala setup auto-pause
STALE_MIN = 4          # data itne min se zyada late ho to entry mat lo
BIG_MOVE_ATR = 2.0     # 1 ghante me itni ATR move = "bada move"
# Setup modes: strict -> loose. Auto mode inme se target trades/din ke hisaab se chunta hai
CONFIGS = [
    dict(name="Quality",   min_score=5, ai_thr=0.52, families=("smc",),                        htf_strict=True),
    dict(name="Strict+",   min_score=5, ai_thr=0.50, families=("smc", "breakout"),             htf_strict=True),
    dict(name="Balanced",  min_score=4, ai_thr=0.50, families=("smc", "breakout", "pullback"), htf_strict=True),
    dict(name="Balanced+", min_score=4, ai_thr=0.48, families=("smc", "breakout", "pullback"), htf_strict=True),
    dict(name="Active",    min_score=4, ai_thr=0.46, families=("smc", "breakout", "pullback"), htf_strict=False),
    dict(name="Active+",   min_score=3, ai_thr=0.45, families=("smc", "breakout", "pullback"), htf_strict=False),
    dict(name="Max",       min_score=3, ai_thr=0.0,  families=("smc", "breakout", "pullback"), htf_strict=False),
]

MARKETS = {
    "Nifty": dict(yf="^NSEI", kind="nse", chain="NIFTY", nse=True, lot=0),
    "Bank Nifty": dict(yf="^NSEBANK", kind="nse", chain="BANKNIFTY", nse=True, lot=0),
    "Fin Nifty": dict(yf="NIFTY_FIN_SERVICE.NS", kind="nse", chain="FINNIFTY", nse=True, lot=0),
    "Midcap Nifty": dict(yf="NIFTY_MID_SELECT.NS", kind="nse", chain="MIDCPNIFTY", nse=True, lot=0),
    "Sensex": dict(yf="^BSESN", kind="bse", chain="1", nse=True, lot=0),
    "NSE Stock": dict(yf="", kind="nse_eq", chain="", nse=True, lot=0),
    "Bitcoin": dict(yf="BTC-USD", kind="delta", chain="BTC", nse=False, lot=0),
    "ETH": dict(yf="ETH-USD", kind="delta", chain="ETH", nse=False, lot=0),
}
FEATS = ["rsi", "adx", "atr_pct", "d_ema20", "d_ema100", "bb_pos", "macd_n", "st", "htf", "range_x",
         "ret1", "ret3", "hour", "buy_score", "sell_score", "vol_f"]

st.set_page_config(page_title="Rakesh TRD", page_icon="📈", layout="centered")
st.markdown(
    """
<style>
.stApp {background:#0b0e14; color:#e6edf7;}
.block-container {padding-top:1rem; max-width:820px;}
h1.t {text-align:center; margin:0 0 10px; font-weight:800; letter-spacing:1px;
  background:linear-gradient(90deg,#38bdf8,#a78bfa); -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
.bt {font-size:.74rem; letter-spacing:2px; opacity:.6; margin-bottom:4px;}
.px {font-size:2.3rem; font-weight:800; line-height:1.1;}
.up {color:#26a69a;} .dn {color:#ef5350;} .mut {opacity:.65; font-size:.8rem;}
.tiles {display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin:8px 0;}
.tile {background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.08); border-radius:12px; padding:8px 10px;}
.tile small {opacity:.6; display:block; font-size:.7rem;} .tile b {font-size:1rem;}
.card {border-radius:16px; padding:14px 16px; margin:10px 0; border:1px solid rgba(255,255,255,.12);}
.card.c {background:linear-gradient(135deg,rgba(16,185,129,.22),rgba(5,46,35,.55));}
.card.p {background:linear-gradient(135deg,rgba(239,68,68,.22),rgba(60,10,10,.55));}
.card.w {background:rgba(255,255,255,.04);}
.card .nm {font-size:1.05rem; font-weight:800;}
.card .buy {font-size:1.6rem; font-weight:800; margin:2px 0 6px;}
.row {display:grid; grid-template-columns:repeat(4,1fr); gap:6px; margin-top:6px;}
.cell {background:rgba(0,0,0,.3); border-radius:10px; padding:6px 8px; text-align:center;}
.cell small {opacity:.6; display:block; font-size:.66rem;} .cell b {font-size:.92rem;}
.chip {display:inline-block; padding:2px 10px; border-radius:20px; font-size:.75rem; font-weight:700; margin-left:6px;}
.chip.g {background:#14532d;} .chip.r {background:#7f1d1d;} .chip.y {background:#713f12;} .chip.b {background:#1e3a8a;}
.vt {font-size:.82rem; opacity:.85; margin-top:6px;}
</style>
""",
    unsafe_allow_html=True,
)


# ================================================================== LIVE RATE + CANDLES
def _prep(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    d = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna().copy()
    idx = pd.to_datetime(d.index)
    d.index = idx.tz_localize("UTC").tz_convert(IST) if idx.tz is None else idx.tz_convert(IST)
    return d.sort_index()


@st.cache_data(ttl=5, show_spinner=False)
def live_quote(sym: str):
    try:
        t = yf.Ticker(sym)
        m = t.history(period="1d", interval="1m")
        if m.empty:
            m = t.history(period="5d", interval="5m")
        dd = t.history(period="5d", interval="1d")
        last, ts = float(m["Close"].iloc[-1]), m.index[-1]
        prev = float(dd["Close"].iloc[-2]) if (len(dd) >= 2 and dd.index[-1].date() == ts.date()) else float(dd["Close"].iloc[-1])
        return dict(price=last, prev=prev, high=float(m["High"].max()), low=float(m["Low"].min()), ts=ts.tz_convert(IST) if ts.tzinfo else ts)
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def load_ohlcv(market: str, tf: str) -> pd.DataFrame:
    cfg, mins = MARKETS[market], int(tf[:-1])
    base_m, days = (5, 30) if mins in (5, 10) else (15, 59)
    try:
        d = _prep(yf.download(cfg["yf"], period=f"{days}d", interval=f"{base_m}m", progress=False))
    except Exception:
        return pd.DataFrame()
    if d.empty:
        return d
    if mins not in (5, 15):
        d = (d.resample(f"{mins}min", offset="15min" if cfg["nse"] else "0min")
             .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["close"]))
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
    e20, e50 = d["close"].ewm(span=20, adjust=False).mean(), d["close"].ewm(span=50, adjust=False).mean()
    return pd.Series(np.where(e20 > e50, 1, -1), index=d.index).shift(1)


def market_open(cfg: dict) -> bool:
    if not cfg["nse"]:
        return True
    n = datetime.now(IST)
    return n.weekday() < 5 and (9, 15) <= (n.hour, n.minute) <= (15, 30)


# ================================================================== INDICATORS + SMC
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
    d["adx"] = (100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).ewm(alpha=1 / 14, adjust=False).mean().fillna(0)

    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["bb_up"], d["bb_lo"] = ma + 2 * sd, ma - 2 * sd
    d["bb_w"] = 4 * sd / ma
    d["bb_ok"] = d["bb_w"] > d["bb_w"].rolling(100, min_periods=30).quantile(0.25)
    d["bb_pos"] = ((c - ma) / (2 * sd.replace(0, np.nan))).fillna(0)

    sh = h.shift(3).where(h.shift(3) == h.rolling(7).max()).ffill()
    sl_ = l.shift(3).where(l.shift(3) == l.rolling(7).min()).ffill()
    lvl_hi, lvl_lo = sh.shift(1), sl_.shift(1)
    bos_dn = (c < lvl_lo) & (c.shift() >= lvl_lo.shift())
    bos_up = (c > lvl_hi) & (c.shift() <= lvl_hi.shift())
    sweep_hi, sweep_lo = (h > lvl_hi) & (c < lvl_hi), (l < lvl_lo) & (c > lvl_lo)
    fvg_dn, fvg_up = (l.shift(2) - h) > 0.2 * atr, (l - h.shift(2)) > 0.2 * atr
    rej_dn = _recent(h >= d["bb_up"], 4) & (c < d["bb_up"]) & (c < o)
    rej_up = _recent(l <= d["bb_lo"], 4) & (c > d["bb_lo"]) & (c > o)
    htf_s = htf.reindex(d.index, method="ffill").fillna(0) if len(htf) else pd.Series(0, index=d.index)
    d["htf"] = htf_s
    slope = d["ema100"] - d["ema100"].shift(5)
    sell_pts = pd.concat([(c < d["ema100"]) & (slope < 0) & (htf_s != 1), rej_dn, _recent(bos_dn, 6), _recent(sweep_hi, 6),
                          _recent(fvg_dn, 6), (d["rsi"] < 50) & (d["macd_hist"] < 0) & (d["adx"] >= 20)], axis=1)
    buy_pts = pd.concat([(c > d["ema100"]) & (slope > 0) & (htf_s != -1), rej_up, _recent(bos_up, 6), _recent(sweep_lo, 6),
                         _recent(fvg_up, 6), (d["rsi"] > 50) & (d["macd_hist"] > 0) & (d["adx"] >= 20)], axis=1)
    for k, name in enumerate(["trend", "bb", "bos", "sweep", "fvg", "mom"]):
        d[f"sell_{name}"], d[f"buy_{name}"] = sell_pts.iloc[:, k].to_numpy(), buy_pts.iloc[:, k].to_numpy()
    d["sell_score"], d["buy_score"] = sell_pts.sum(axis=1).astype(int), buy_pts.sum(axis=1).astype(int)

    # --- extra setup families: BREAKOUT (Donchian) + TREND PULLBACK (EMA20 bounce)
    don_hi, don_lo = h.rolling(20).max().shift(1), l.rolling(20).min().shift(1)
    expn = _recent(((h - l) / atr.replace(0, np.nan)) >= 1.0, 2)
    near = (c - d["ema20"]).abs() <= 1.8 * atr
    d["bo_buy"] = _recent(c > don_hi, 2) & (d["st"] == 1) & (c > d["vwap"]) & expn & near & (d["htf"] != -1)
    d["bo_sell"] = _recent(c < don_lo, 2) & (d["st"] == -1) & (c < d["vwap"]) & expn & near & (d["htf"] != 1)
    d["pb_buy"] = (d["st"] == 1) & (d["ema9"] > d["ema20"]) & _recent(l <= d["ema20"], 3) & (c > d["ema20"]) & (c > o) & (d["adx"] >= 20) & (d["htf"] != -1)
    d["pb_sell"] = (d["st"] == -1) & (d["ema9"] < d["ema20"]) & _recent(h >= d["ema20"], 3) & (c < d["ema20"]) & (c < o) & (d["adx"] >= 20) & (d["htf"] != 1)

    d["atr_pct"] = atr / c
    d["d_ema20"], d["d_ema100"] = (c - d["ema20"]) / atr, (c - d["ema100"]) / atr
    d["macd_n"] = d["macd_hist"] / atr
    d["range_x"] = ((h - l) / atr).fillna(1)
    d["ret1"], d["ret3"] = (c - c.shift()) / atr, (c - c.shift(3)) / atr
    d["hour"] = d.index.hour + d.index.minute / 60
    d["vol_f"] = (d["volume"] / d["volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)).fillna(1) if has_vol else 1.0
    return d


# ================================================================== AI (walk-forward)
def make_labels(d: pd.DataFrame):
    o, h, l, atr = d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["atr"].to_numpy()
    n = len(d)
    yl, ys = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n - 1 - HORIZON):
        e = o[i + 1]
        risk = max(1.2 * atr[i], e * 0.0012)
        rl = rs = 0.0
        for j in range(i + 1, i + 1 + HORIZON):
            if l[j] <= e - risk:
                break
            if h[j] >= e + risk:
                rl = 1.0
                break
        for j in range(i + 1, i + 1 + HORIZON):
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
        tr_end = b[k] - HORIZON
        for y, out in ((yl, pl), (ys, ps)):
            idx = np.arange(0, max(tr_end, 0))
            idx = idx[~np.isnan(y[idx])]
            if len(idx) < 200 or len(np.unique(y[idx])) < 2:
                continue
            m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=40,
                                               l2_regularization=1.0, random_state=7)
            m.fit(X[idx], y[idx])
            out[b[k]:b[k + 1]] = m.predict_proba(X[b[k]:b[k + 1]])[:, 1]
    d = d.copy()
    d["p_long"], d["p_short"] = pl, ps
    info = {}
    for nm, y, p in (("long", yl, pl), ("short", ys, ps)):
        mk = ~np.isnan(p) & ~np.isnan(y)
        info[nm] = {"auc": float(roc_auc_score(y[mk], p[mk])) if mk.sum() > 100 and len(np.unique(y[mk])) > 1 else float("nan"),
                    "n": int(mk.sum())}
    return d, info


@st.cache_data(show_spinner=False)
def feat_cached(market: str, tf: str, last_ts: str, _raw, _htf):
    return add_features(_raw, _htf, MARKETS[market]["nse"])


@st.cache_data(show_spinner="🤖 AI model train ho raha hai...")
def ai_cached(market: str, tf: str, last_ts: str, _raw, _htf):
    return ai_predict(feat_cached(market, tf, last_ts, _raw, _htf))


# ================================================================== SIGNALS + BACKTEST
def add_signals(d: pd.DataFrame, nse: bool, cf: dict) -> pd.DataFrame:
    d = d.copy()
    n = len(d)
    for col in ("bo_buy", "bo_sell", "pb_buy", "pb_sell"):
        if col not in d:
            d[col] = False
    for col in ("p_long", "p_short"):
        if col not in d:
            d[col] = np.nan
    buy, sell = d["buy_score"].to_numpy(), d["sell_score"].to_numpy()
    dirn, setup = np.zeros(n, dtype=int), np.array([""] * n, dtype=object)

    def put(m, name):
        take = (dirn == 0) & (m != 0)
        dirn[take] = m[take]
        setup[take] = name
    fam = cf["families"]
    if "smc" in fam:
        put(np.where((buy >= cf["min_score"]) & (buy > sell), 1, np.where((sell >= cf["min_score"]) & (sell > buy), -1, 0)), "SMC")
    if "breakout" in fam:
        bb_, bs_ = d["bo_buy"].to_numpy(), d["bo_sell"].to_numpy()
        put(np.where(bb_ & ~bs_, 1, np.where(bs_ & ~bb_, -1, 0)), "BREAKOUT")
    if "pullback" in fam:
        pb_, ps_ = d["pb_buy"].to_numpy(), d["pb_sell"].to_numpy()
        put(np.where(pb_ & ~ps_, 1, np.where(ps_ & ~pb_, -1, 0)), "PULLBACK")
    score = np.where(dirn == 1, buy, np.where(dirn == -1, sell, np.maximum(buy, sell)))
    dr = pd.Series(dirn, index=d.index)
    htf_ok = ((d["htf"] == 0) | (d["htf"] == dr)) if cf["htf_strict"] else pd.Series(True, index=d.index)
    mod = d.index.hour * 60 + d.index.minute
    session_ok = pd.Series(((mod >= 570) & (mod <= 900)) if nse else True, index=d.index)       # NSE/BSE: 9:30–15:00
    ok = (dr != 0) & htf_ok & d["bb_ok"] & session_ok & (d["adx"] >= 18)
    d["ai_p"] = np.where(dirn == 1, d["p_long"], np.where(dirn == -1, d["p_short"], np.nan))
    if cf.get("ai_on", True) and d["ai_p"].notna().any():
        ok = ok & (d["ai_p"] >= cf["ai_thr"])
    d["dir"], d["score"], d["setup"] = dirn, score, setup
    d["signal"] = np.where(ok, dirn, 0)
    return d


def simulate(d: pd.DataFrame, mins: int, max_daily_sl: int = 2) -> pd.DataFrame:
    max_hold = max(4, VALID_MIN // mins)
    sustain_bars = max(1, round(SUSTAIN_MIN / mins))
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
            if (l[j] <= cur_sl) if s == 1 else (h[j] >= cur_sl):
                R += (1 - FR * sum(hits)) * (cur_sl - entry) * s / risk
                outcome = "SL HIT" if not hits[0] else ("T1 + BE" if not hits[1] else "T2 + T1 stop")
                exit_i = j
                break
            for k in range(3):
                if not hits[k] and ((h[j] >= tg[k]) if s == 1 else (l[j] <= tg[k])):
                    hits[k] = True
                    R += FR * TR[k]
                    cur_sl = entry if k == 0 else (tg[0] if k == 1 else cur_sl)
            if all(hits):
                outcome, exit_i = "T3 HIT", j
                break
            if j - i == sustain_bars and not hits[0] and s * (c[j] - entry) <= 0:   # breakout sustain nahi hua
                R += s * (c[j] - entry) / risk
                outcome, exit_i = "NO FOLLOW-THRU", j
                break
        else:
            if end - (i + 1) == max_hold:
                exit_i = end - 1
                R += (1 - FR * sum(hits)) * (c[exit_i] - entry) * s / risk
                outcome = "TIMEOUT"
        if outcome == "SL HIT":
            sl_count[dkey] = sl_count.get(dkey, 0) + 1
        ai_p = d["ai_p"].iloc[i]
        rows.append({"time": d.index[i + 1], "dir": "BULLISH" if s == 1 else "BEARISH", "score": int(d["score"].iloc[i]),
                     "ai_p": None if ai_p != ai_p else round(float(ai_p), 3), "entry": round(entry, 2),
                     "sl": round(entry - s * risk, 2), "t1": round(tg[0], 2), "t2": round(tg[1], 2), "t3": round(tg[2], 2),
                     "risk_unit": float(risk), "outcome": outcome, "R": round(R, 2), "h1": hits[0], "h2": hits[1], "h3": hits[2],
                     "setup": d["setup"].iloc[i], "closed": d.index[exit_i] if exit_i is not None else pd.NaT})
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
    cum = cl["R"].cumsum()
    return {"n": len(cl), "t1": round(cl["h1"].mean() * 100, 1), "t2": round(cl["h2"].mean() * 100, 1),
            "sl": round((cl["outcome"] == "SL HIT").mean() * 100, 1), "exp": round(cl["R"].mean(), 2),
            "net": round(cl["R"].sum(), 1), "dd": round((cum - cum.cummax()).min(), 1)}


def live_buckets(rows: list, market: str) -> dict:
    """Sirf real-time (live) diye gaye aur band ho chuke trades: (tf, setup) -> (trades, expectancy R, win%)."""
    acc = {}
    for r in rows:
        if r.get("asset") == market and r.get("live") and r.get("final"):
            acc.setdefault((r["tf"], r.get("setup", "")), []).append(float(r.get("R", 0)))
    return {k: (len(v), float(np.mean(v)), float(np.mean([x > 0 for x in v]) * 100)) for k, v in acc.items()}


def merge_trades(sims: dict, max_sl: int) -> pd.DataFrame:
    """Sab timeframe ke trades ek list me: duplicate (same dir, 15 min ke andar) hataye + din ka SL limit lagaya."""
    parts = []
    for tf, sdf in sims.items():
        if len(sdf):
            x = sdf.copy()
            x["tf"] = tf
            parts.append(x)
    if not parts:
        return pd.DataFrame()
    allr = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
    acc = []
    for _, r in allr.iterrows():
        t = r["time"]
        if any(a["dir"] == r["dir"] and abs((a["time"] - t).total_seconds()) < DEDUP_MIN * 60 for a in acc):
            continue
        sl_today = sum(1 for a in acc if a["time"].date() == t.date() and a["outcome"] == "SL HIT" and pd.notna(a["closed"]) and a["closed"] <= t)
        if sl_today >= max_sl:
            continue
        acc.append(r.to_dict())
    return pd.DataFrame(acc)


@st.cache_data(show_spinner=False)
def calibrate(market: str, key: str, _bases: dict, target: float, ai_on: bool, max_sl: int) -> dict:
    """Har mode ka last-10-din ka backtest. Auto: target trades/din poora karne wala sabse strict mode."""
    nse = MARKETS[market]["nse"]
    end = max(b.index[-1] for b in _bases.values())
    start = end - timedelta(days=10)
    ref = _bases.get("5m", next(iter(_bases.values())))
    days = max(1, len({t.date() for t in ref.index if t >= start}))
    res = []
    for i, cf in enumerate(CONFIGS):
        sims = {tf: simulate(add_signals(b, nse, {**cf, "ai_on": ai_on}), int(tf[:-1]), max_sl) for tf, b in _bases.items()}
        m = merge_trades(sims, max_sl)
        m = m[m["time"] >= start] if len(m) else m
        s_ = stats(m)
        res.append(dict(i=i, name=cf["name"], n=len(m), per_day=round(len(m) / days, 1), t1=s_.get("t1"), sl=s_.get("sl"), exp=s_.get("exp")))
    meets = [r for r in res if r["per_day"] >= target]
    pick = meets[0]["i"] if meets else max(res, key=lambda r: r["per_day"])["i"]
    return dict(table=res, pick=pick, met=bool(meets), days=days)


# ================================================================== OPTION CHAIN + GREEKS
def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _npdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def bs_greeks(S, K, T, iv, cp, r=0.065):
    if not (S > 0 and K > 0 and T > 0 and iv > 0):
        return (np.nan,) * 4
    sq = iv * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * iv * iv) * T) / sq
    d2 = d1 - sq
    gamma = _npdf(d1) / (S * sq)
    vega = S * _npdf(d1) * math.sqrt(T) / 100
    if cp == "CE":
        delta = _ncdf(d1)
        theta = (-S * _npdf(d1) * iv / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * _ncdf(d2)) / 365
    else:
        delta = _ncdf(d1) - 1
        theta = (-S * _npdf(d1) * iv / (2 * math.sqrt(T)) + r * K * math.exp(-r * T) * _ncdf(-d2)) / 365
    return delta, gamma, theta, vega


def _f(x, default=np.nan):
    try:
        v = float(x)
        return v if v == v else default
    except Exception:
        return default


NSE_H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
         "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/option-chain"}


def parse_nse(js: dict):
    recs = js["records"]
    spot, rows = float(recs["underlyingValue"]), []
    for it in recs["data"]:
        for typ in ("CE", "PE"):
            o = it.get(typ)
            if not o:
                continue
            rows.append(dict(expiry=pd.to_datetime(it["expiryDate"], format="%d-%b-%Y"), strike=float(it["strikePrice"]), type=typ,
                             ltp=_f(o.get("lastPrice"), 0), bid=_f(o.get("bidprice"), 0), ask=_f(o.get("askPrice"), 0),
                             oi=_f(o.get("openInterest"), 0), oi_chg=_f(o.get("changeinOpenInterest"), 0),
                             volume=_f(o.get("totalTradedVolume"), 0), iv=_f(o.get("impliedVolatility"), 0),
                             delta=np.nan, gamma=np.nan, theta=np.nan, vega=np.nan))
    return pd.DataFrame(rows), spot


def parse_delta(js: dict):
    rows, spot, lot_v = [], np.nan, np.nan
    for t in js.get("result", []):
        try:
            p = t["symbol"].split("-")
            if p[0] not in ("C", "P"):
                continue
            g, q = t.get("greeks") or {}, t.get("quotes") or {}
            iv = _f(q.get("mark_iv"), 0)
            iv = iv * 100 if 0 < iv < 3 else iv
            spot = _f(t.get("spot_price"), spot)
            cv = _f(t.get("contract_value"))
            lot_v = cv if cv == cv else lot_v
            rows.append(dict(expiry=pd.to_datetime(p[3], format="%d%m%y"), strike=float(p[2]), type="CE" if p[0] == "C" else "PE",
                             ltp=_f(t.get("mark_price"), 0), bid=_f(q.get("best_bid"), 0), ask=_f(q.get("best_ask"), 0),
                             oi=_f(t.get("oi"), 0), oi_chg=0.0, volume=_f(t.get("volume"), 0), iv=iv,
                             delta=_f(g.get("delta")), gamma=_f(g.get("gamma")), theta=_f(g.get("theta")), vega=_f(g.get("vega"))))
        except Exception:
            continue
    out = pd.DataFrame(rows)
    out.attrs["lot"] = None if lot_v != lot_v else lot_v
    return out, spot


@st.cache_resource(ttl=600)
def nse_session():
    s = requests.Session()
    try:
        s.get("https://www.nseindia.com/option-chain", headers=NSE_H, timeout=8)
    except Exception:
        pass
    return s


def _n(x):
    try:
        return float(str(x).replace(",", "").strip())
    except Exception:
        return np.nan


def parse_bse(js: dict, expiry_str: str):
    exp = pd.to_datetime(expiry_str, format="%d %b %Y")
    rows, spot = [], np.nan
    for r in js.get("Table", []):
        K = _n(r.get("Strike_Price1"))
        if K != K:
            continue
        u = _n(r.get("UlaValue"))
        spot = u if (spot != spot and u == u) else spot
        for typ, p in (("CE", "C_"), ("PE", "")):
            g = lambda k: _n(r.get(p + k))
            nz = lambda x: 0.0 if x != x else x
            rows.append(dict(expiry=exp, strike=K, type=typ, ltp=nz(g("Last_Trd_Price")), bid=nz(g("BidPrice")), ask=nz(g("OfferPrice")),
                             oi=nz(g("Open_Interest")), oi_chg=nz(g("Absolute_Change_OI")), volume=nz(g("Vol_Traded")), iv=nz(g("IV")),
                             delta=np.nan, gamma=np.nan, theta=np.nan, vega=np.nan))
    return pd.DataFrame(rows), spot


@st.cache_resource(ttl=600)
def bse_session():
    s = requests.Session()
    s.headers.update({"User-Agent": NSE_H["User-Agent"], "Accept": "application/json, text/plain, */*",
                      "Origin": "https://www.bseindia.com", "Referer": "https://www.bseindia.com/"})
    try:
        s.get("https://www.bseindia.com/", timeout=8)
    except Exception:
        pass
    return s


@st.cache_data(ttl=5, show_spinner=False)
def get_chain(market: str):
    cfg = MARKETS[market]
    try:
        if cfg["kind"] in ("nse", "nse_eq"):
            s = nse_session()
            path = "option-chain-indices" if cfg["kind"] == "nse" else "option-chain-equities"
            r = s.get(f"https://www.nseindia.com/api/{path}", params={"symbol": cfg["chain"]}, headers=NSE_H, timeout=10)
            df, spot = parse_nse(r.json())
            src = "NSE (delay ho sakta hai)"
        elif cfg["kind"] == "bse":
            sb = bse_session()
            base_u = "https://api.bseindia.com/BseIndiaAPI/api"
            ex = sb.get(f"{base_u}/ddlExpiry_IV/w", params={"ProductType": "IO", "scrip_cd": cfg["chain"]}, timeout=10).json()
            frames, spot = [], np.nan
            for e in [x["ExpiryDate"] for x in ex.get("Table1", [])][:3]:
                js = sb.get(f"{base_u}/DerivOptionChain_IV/w", params={"Expiry": e, "scrip_cd": cfg["chain"], "strprice": 0}, timeout=10).json()
                f_, sp_ = parse_bse(js, e)
                frames.append(f_)
                spot = sp_ if sp_ == sp_ else spot
            df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            src = "BSE (delay ho sakta hai)"
        else:
            r = requests.get("https://api.india.delta.exchange/v2/tickers",
                             params={"contract_types": "call_options,put_options", "underlying_asset_symbols": cfg["chain"]}, timeout=10)
            df, spot = parse_delta(r.json())
            src = "Delta Exchange India"
        if df.empty:
            return dict(ok=False, err="Option chain khali aaya.")
        return dict(ok=True, df=df, spot=spot, src=src, kind=cfg["kind"], ts=datetime.now(IST), lot=df.attrs.get("lot"))
    except Exception as e:
        return dict(ok=False, err=f"Live option chain nahi mila ({type(e).__name__}). NSE cloud servers ko block kar sakta hai.")


def prep_expiry(ch: dict, expiry: pd.Timestamp, spot: float) -> pd.DataFrame:
    df = ch["df"][ch["df"]["expiry"] == expiry].copy()
    close_h = (15, 30) if ch["kind"] in IND else (17, 30)
    exp_dt = expiry.to_pydatetime().replace(hour=close_h[0], minute=close_h[1], tzinfo=IST)
    T = max((exp_dt - datetime.now(IST)).total_seconds() / (365 * 86400), 1e-6)
    df.attrs["T"], df.attrs["spot"], df.attrs["kind"] = T, spot, ch["kind"]
    if ch["kind"] in IND:
        g = [bs_greeks(spot, r.strike, T, r.iv / 100, r.type) for r in df.itertuples()]
        df[["delta", "gamma", "theta", "vega"]] = np.array(g, dtype=float)
    df["px"] = np.where(df["ask"] > 0, df["ask"], df["ltp"])
    df["spread"] = np.where((df["ask"] > 0) & (df["bid"] > 0), (df["ask"] - df["bid"]) / df["ltp"].replace(0, np.nan), np.nan)
    return df


def pick_expiry(ch: dict, kind: str) -> list:
    exps = sorted(ch["df"]["expiry"].unique())
    return [pd.Timestamp(e) for e in exps][:6]


def default_expiry_idx(exps: list, kind: str) -> int:
    close_h = (15, 30) if kind in IND else (17, 30)
    for i, e in enumerate(exps):
        dt = e.to_pydatetime().replace(hour=close_h[0], minute=close_h[1], tzinfo=IST)
        if (dt - datetime.now(IST)).total_seconds() > 36 * 3600:  # expiry-day decay se bacho
            return i
    return 0


def chain_summary(df: pd.DataFrame, spot: float, atr) -> dict:
    ce, pe = df[df["type"] == "CE"], df[df["type"] == "PE"]
    pcr = pe["oi"].sum() / max(ce["oi"].sum(), 1)
    res_k = float(ce.loc[ce["oi"].idxmax(), "strike"]) if len(ce) else np.nan
    sup_k = float(pe.loc[pe["oi"].idxmax(), "strike"]) if len(pe) else np.nan
    ks = sorted(df["strike"].unique())
    pain = {k: sum(max(0, k - r.strike) * r.oi if r.type == "CE" else max(0, r.strike - k) * r.oi for r in df.itertuples()) for k in ks}
    mp = min(pain, key=pain.get) if pain else np.nan
    atm = df.iloc[(df["strike"] - spot).abs().argsort()[:2]]
    has_chg = bool((df["oi_chg"] != 0).any())
    ce_res_chg = float(ce.loc[ce["strike"] == res_k, "oi_chg"].iloc[0]) if len(ce) else 0.0
    pe_sup_chg = float(pe.loc[pe["strike"] == sup_k, "oi_chg"].iloc[0]) if len(pe) else 0.0
    ce_chg_all, pe_chg_all = float(ce["oi_chg"].sum()), float(pe["oi_chg"].sum())
    ce_chg_above = float(ce.loc[ce["strike"] > spot, "oi_chg"].sum())
    near_res = atr is not None and abs(res_k - spot) <= 1.5 * atr   # "resistance ke paas" = 1.5 x live ATR ke andar
    near_sup = atr is not None and abs(spot - sup_k) <= 1.5 * atr
    setup, note = "NEUTRAL", "OI se clear direction nahi."
    if has_chg and near_res and ce_res_chg < 0 and pe_chg_all > 0:
        setup, note = "SHORT_COVERING", "Resistance par Call OI ghat raha hai + Put OI badh raha hai → sellers position kaat rahe hain. CALL (CE) buy setup."
    elif has_chg and near_sup and pe_sup_chg < 0 and ce_chg_above > 0:
        setup, note = "LONG_UNWINDING", "Support par Put OI ghat raha hai + upar fresh Call OI add ho raha hai → PUT (PE) buy setup."
    elif has_chg and 0.95 <= pcr <= 1.05 and ce_chg_all > 0 and pe_chg_all > 0:
        setup, note = "RANGE", "PCR 0.95–1.05 aur dono taraf OI badh raha hai → range-bound. Option buying avoid (theta khayega)."
    elif pcr >= 1.1:
        setup, note = "BULLISH_OI", f"PCR {pcr:.2f} ≥ 1.1 → OI bullish."
    elif pcr <= 0.7:
        setup, note = "BEARISH_OI", f"PCR {pcr:.2f} ≤ 0.7 → OI bearish."
    dir_oi = {"SHORT_COVERING": 1.0, "LONG_UNWINDING": -1.0, "BULLISH_OI": 0.5, "BEARISH_OI": -0.5}.get(setup, 0.0)
    return dict(pcr=float(pcr), support=sup_k, resistance=res_k, max_pain=mp, atm_iv=float(atm["iv"].mean()), has_chg=has_chg,
                ce_res_chg=ce_res_chg, pe_sup_chg=pe_sup_chg, setup=setup, note=note, dir_oi=dir_oi,
                days=float(df.attrs.get("T", 0) * 365))


def spread_idea(df: pd.DataFrame, summ: dict):
    """Range-bound idea (sirf dikhane ke liye): Bear Call Spread + Bull Put Spread, live bid/ask se."""
    ks = np.sort(df["strike"].unique())
    if len(ks) < 2:
        return None
    step = float(np.median(np.diff(ks)))
    def leg(k, typ, col):
        r = df[(df["strike"] == k) & (df["type"] == typ)]
        return float(r[col].iloc[0]) if len(r) else np.nan
    kc, kp = summ["resistance"], summ["support"]
    bcs = leg(kc, "CE", "bid") - leg(kc + step, "CE", "ask")
    bps = leg(kp, "PE", "bid") - leg(kp - step, "PE", "ask")
    return dict(step=step, kc=kc, kp=kp, bcs=bcs, bps=bps)


def prem_at(row, spot, level, mins, day_min):
    dS = level - spot
    p = row["px"] + row["delta"] * dS + 0.5 * row["gamma"] * dS * dS - abs(row["theta"]) * (mins / day_min)
    return max(p, 0.05 * row["px"])


def rank_options(df: pd.DataFrame, spot: float, side: int, lv: dict, hold_min: float, top: int = 3) -> list:
    typ = "CE" if side == 1 else "PE"
    day_min = 375.0 if df.attrs.get("kind") in IND else 1440.0
    days = df.attrs.get("T", 1.0) * 365
    ks = np.sort(df["strike"].unique())
    step = float(np.median(np.diff(ks))) if len(ks) > 1 else 1.0
    c = df[(df["type"] == typ) & (df["px"] > 0) & (df["iv"] > 0) & df["delta"].notna() & df["gamma"].notna() & (df["oi"] > 0)].copy()
    c["spread_f"] = c["spread"].fillna(0.05)
    c = c[c["spread_f"] <= 0.12]
    near_exp = days <= 2.0                                  # expiry day ya uske ek din pehle: theta bahut high
    lo, hi = (0.60 if near_exp else 0.55), 0.70            # guide: ITM, delta 0.55–0.70 (expiry ke paas ≥0.60)
    sel = c[(c["delta"].abs() >= lo) & (c["delta"].abs() <= hi)]
    if sel.empty:
        sel = c[(c["delta"].abs() >= lo - 0.05) & (c["delta"].abs() <= hi + 0.05)]
    if sel.empty:
        return []
    c = sel
    recs = []
    for _, r in c.iterrows():
        recs.append({k: prem_at(r, spot, lv[k], hold_min * f, day_min) for k, f in (("entry", 0), ("sl", .5), ("t1", .5), ("t2", 1.0), ("t3", 1.5))})
    P = pd.DataFrame(recs, index=c.index)
    c["roi1"] = P["t1"] / c["px"] - 1
    c["loss"] = (1 - P["sl"] / c["px"]).clip(lower=0.05)
    c["rr"] = c["roi1"] / c["loss"]
    c["theta_b"] = c["theta"].abs() / c["px"]
    c["be"] = np.sqrt(2 * c["theta"].abs() / c["gamma"].clip(lower=1e-12))
    c["itm"] = ((spot - c["strike"]) if typ == "CE" else (c["strike"] - spot)) / step
    rk = lambda x: x.rank(pct=True)
    s_delta = 1 - ((c["delta"].abs() - 0.625).abs() / 0.075).clip(upper=1)           # 0.60–0.65 sweet spot
    s_liq = 0.5 * rk(np.log1p(c["oi"])) + 0.3 * rk(np.log1p(c["volume"])) + 0.2 * (1 - rk(c["spread_f"]))
    c["score"] = 100 * (0.35 * s_delta + 0.25 * (1 - rk(c["theta_b"])) + 0.15 * rk(c["gamma"]) + 0.15 * s_liq + 0.10 * rk(c["rr"]))
    out = []
    for idx, r in c.sort_values("score", ascending=False).head(top).iterrows():
        out.append(dict(strike=float(r["strike"]), type=typ, expiry=str(r["expiry"].date()), px=float(r["px"]), ltp=float(r["ltp"]),
                        delta=float(r["delta"]), gamma=float(r["gamma"]), theta=float(r["theta"]), vega=float(r["vega"]), iv=float(r["iv"]),
                        oi=float(r["oi"]), oi_chg=float(r["oi_chg"]), volume=float(r["volume"]),
                        spread=None if r["spread"] != r["spread"] else float(r["spread"]), score=float(r["score"]), be=float(r["be"]),
                        itm=float(r["itm"]), days=float(days), **{f"p_{k}": float(P.loc[idx, k]) for k in P.columns}))
    return out


# ================================================================== TREND / VOTES
def votes_from_row(r) -> list:
    v = []

    def add(n, val, x):
        v.append({"Indicator": n, "Value": val, "Vote": int(x)})
    e9, e20, e100 = r["ema9"], r["ema20"], r["ema100"]
    add("EMA 9/20/100", f"{e9:,.0f}/{e20:,.0f}/{e100:,.0f}", 1 if e9 > e20 > e100 else -1 if e9 < e20 < e100 else 0)
    add("VWAP", f"{r['close']:,.0f} vs {r['vwap']:,.0f}", 1 if r["close"] > r["vwap"] else -1)
    add("Supertrend", "Buy" if r["st"] == 1 else "Sell", r["st"])
    add("RSI", f"{r['rsi']:.0f}", 1 if r["rsi"] >= 55 else -1 if r["rsi"] <= 45 else 0)
    add("MACD", f"{r['macd_hist']:+.2f}", 1 if r["macd_hist"] > 0 else -1)
    add("Bollinger", f"{r['bb_pos']:+.2f}", -1 if r["bb_pos"] > 0.9 else 1 if r["bb_pos"] < -0.9 else 0)
    add("SMC (BOS/Sweep/FVG)", f"B{int(r['buy_score'])}/S{int(r['sell_score'])}", np.sign(r["buy_score"] - r["sell_score"]))
    add("1h Trend", {1: "Up", -1: "Down", 0: "—"}[int(r["htf"])], r["htf"])
    return v


def tally(v: list):
    b, s = sum(1 for x in v if x["Vote"] > 0), sum(1 for x in v if x["Vote"] < 0)
    return b, s, (b - s) / max(1, b + s)


def tf_trend(market: str) -> float:
    cfg, vals = MARKETS[market], []
    htf = load_htf(cfg["yf"])
    for tf in ("5m", "15m", "30m"):
        raw = load_ohlcv(market, tf)
        if raw.empty or len(raw) < 150:
            continue
        f = feat_cached(market, tf, f"{raw.index[-1]}|{APP_VER}", raw, htf)
        vals.append(tally(votes_from_row(f.iloc[-1]))[2])
    return float(np.mean(vals)) if vals else 0.0


# ================================================================== TRADE TRACKING (history DB)
def _py(o):
    return o.item() if hasattr(o, "item") else str(o)


def db_load() -> list:
    try:
        with open(DB_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def db_save(rows: list):
    try:
        with open(DB_FILE, "w", encoding="utf-8") as f:
            json.dump(rows, f, default=_py)
    except Exception:
        pass


def evaluate(rec: dict, c5: pd.DataFrame) -> dict:
    s = 1 if rec["dir"] == "BULLISH" else -1
    entry, sl = rec["entry"], rec["sl"]
    risk = abs(entry - sl)
    tg, TR, FR = [rec["t1"], rec["t2"], rec["t3"]], (1.0, 2.0, 3.0), 1 / 3
    t0, t_end = pd.Timestamp(rec["time"]), pd.Timestamp(rec["valid_till"])
    seg = c5[c5.index >= t0]
    cur_sl, hits, R, prev_close, sus_done = sl, [False] * 3, 0.0, entry, False

    def out(status, outcome, final, closed=None):
        return dict(status=status, outcome=outcome, final=final, R=round(R, 2), h1=hits[0], h2=hits[1], h3=hits[2],
                    closed=None if closed is None else pd.Timestamp(closed).isoformat())
    for ts, row in seg.iterrows():
        if ts >= t_end:
            R += (1 - FR * sum(hits)) * (prev_close - entry) * s / risk
            return out("TIMEOUT", "TIMEOUT", True, ts)
        hi, lo = row["high"], row["low"]
        if (lo <= cur_sl) if s == 1 else (hi >= cur_sl):
            R += (1 - FR * sum(hits)) * (cur_sl - entry) * s / risk
            lab = "SL HIT" if not hits[0] else ("T1 HIT (BE)" if not hits[1] else "T2 HIT")
            return out(lab, lab, True, ts)
        for k in range(3):
            if not hits[k] and ((hi >= tg[k]) if s == 1 else (lo <= tg[k])):
                hits[k] = True
                R += FR * TR[k]
                cur_sl = entry if k == 0 else (tg[0] if k == 1 else cur_sl)
        if all(hits):
            return out("T3 HIT", "T3 HIT", True, ts)
        if not sus_done and not hits[0] and ts + timedelta(minutes=5) >= t0 + timedelta(minutes=SUSTAIN_MIN):
            sus_done = True
            if s * (row["close"] - entry) <= 0:                      # 20 min me breakout sustain nahi hua → exit
                R += s * (row["close"] - entry) / risk
                return out("EXIT 20m (no follow-thru)", "NO FOLLOW-THRU", True, ts)
        prev_close = row["close"]
    lab = "ACTIVE" + (" · T1 ✔" if hits[0] and not hits[1] else " · T1 ✔ T2 ✔" if hits[1] else "")
    return out(lab, "ACTIVE", False)


def new_record(market, tf, mins, r, opts, live=False):
    t = pd.Timestamp(r["time"])
    vt = t + timedelta(minutes=VALID_MIN)
    if MARKETS[market]["nse"]:
        vt = min(vt, t.replace(hour=15, minute=15, second=0))
        if vt <= t:
            vt = t + timedelta(minutes=2 * mins)
    return dict(id=f"{market}|{tf}|{t.isoformat()}", asset=market, tf=tf, time=t.isoformat(), dir=r["dir"], score=int(r["score"]),
                setup=r.get("setup", ""), ai_p=r["ai_p"], entry=float(r["entry"]), sl=float(r["sl"]), t1=float(r["t1"]), t2=float(r["t2"]), t3=float(r["t3"]),
                risk_unit=float(r["risk_unit"]), entry_till=(t + timedelta(minutes=2 * mins)).isoformat(), valid_till=vt.isoformat(),
                opts=opts, live=bool(live), status="ACTIVE", outcome="ACTIVE", final=False, R=0.0, h1=False, h2=False, h3=False, closed=None)


def fmt_t(x) -> str:
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return "-"
    try:
        return pd.Timestamp(x).tz_convert(IST).strftime("%d %b %I:%M %p")
    except Exception:
        return "-"


def big_moves(b: pd.DataFrame, merged: pd.DataFrame, days: int = 7) -> pd.DataFrame:
    """Bade bull/bear moves (1 ghante me >= 2x ATR) aur kya unme trade mila."""
    c, atr = b["close"], b["atr"]
    up, dn = (c - c.shift(4)) >= BIG_MOVE_ATR * atr, (c.shift(4) - c) >= BIG_MOVE_ATR * atr
    start = b.index[-1] - timedelta(days=days)
    ev, last_t = [], None
    for p in np.where((up | dn).to_numpy())[0]:
        if p < 4:
            continue
        t = b.index[p]
        if t < start or b.index[p - 4].date() != t.date() or (last_t is not None and (t - last_t) < timedelta(hours=1)):
            continue
        last_t = t
        d_ = "BULLISH" if bool(up.iloc[p]) else "BEARISH"
        cov = False
        if len(merged):
            m = merged[(merged["dir"] == d_) & (merged["time"] >= t - timedelta(minutes=90)) & (merged["time"] <= t + timedelta(minutes=60))]
            cov = len(m) > 0
        ev.append(dict(time=t, dir=d_, covered=cov))
    return pd.DataFrame(ev)


# ================================================================== UI HELPERS
def option_card(o: dict, side: int, nm: str, lot: float, risk_amt: float, tag: str = "") -> str:
    cls = "c" if side == 1 else "p"
    ex = pd.Timestamp(o["expiry"]).strftime("%d %b")
    loss_u = max(o["px"] - o["p_sl"], 1e-9)
    lots = int(risk_amt / (loss_u * lot)) if lot else None
    lots_txt = f"<b>{lots}</b>" if lots is not None else "lot size Advanced me daalo"
    itm_txt = f"ITM {o['itm']:.1f} step" if o.get("itm", 0) > 0.05 else f"OTM {abs(o.get('itm', 0)):.1f} step" if o.get("itm", 0) < -0.05 else "ATM"
    spread = "-" if o["spread"] is None else f"{o['spread'] * 100:.1f}%"
    return f"""<div class="card {cls}"><div class="nm">{nm} {o['strike']:,.0f} {o['type']} · {ex} {tag}</div>
<div class="buy">BUY ≈ {o['px']:,.2f} <span class="mut">(abhi LTP {o['ltp']:,.2f})</span></div>
<div class="row"><div class="cell"><small>SL</small><b>{o['p_sl']:,.2f}</b></div><div class="cell"><small>T1</small><b>{o['p_t1']:,.2f}</b></div>
<div class="cell"><small>T2</small><b>{o['p_t2']:,.2f}</b></div><div class="cell"><small>T3</small><b>{o['p_t3']:,.2f}</b></div></div>
<div class="row"><div class="cell"><small>Delta</small><b>{o['delta']:+.2f}</b></div><div class="cell"><small>Gamma</small><b>{o['gamma']:.4f}</b></div>
<div class="cell"><small>Theta/din</small><b>{o['theta']:,.2f}</b></div><div class="cell"><small>Vega</small><b>{o['vega']:,.2f}</b></div></div>
<div class="row"><div class="cell"><small>IV</small><b>{o['iv']:.1f}%</b></div><div class="cell"><small>OI</small><b>{o['oi']:,.0f}</b></div>
<div class="cell"><small>OI chg</small><b>{o['oi_chg']:+,.0f}</b></div><div class="cell"><small>Spread</small><b>{spread}</b></div></div>
<div class="vt">Greek score <b>{o['score']:.0f}/100</b> · Breakeven move <b>{o.get('be', 0):,.1f} pts</b> (itna chalega to theta recover) · T1 par ≈ {(o['p_t1'] / o['px'] - 1) * 100:+.0f}% · SL par ≈ {(o['p_sl'] / o['px'] - 1) * 100:.0f}% · {itm_txt} · Lots (risk budget se): {lots_txt}</div></div>"""


# ================================================================== APP
st.markdown('<h1 class="t">Rakesh TRD</h1>', unsafe_allow_html=True)

with st.container(border=True):
    st.markdown('<div class="bt">1 · MARKET</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    market = c1.selectbox("Market", list(MARKETS.keys()), label_visibility="collapsed")
    if market == "NSE Stock":
        sym = st.text_input("NSE stock symbol (jaise RELIANCE, HDFCBANK, TCS)", value="RELIANCE").strip().upper()
        market = f"STOCK:{sym}"
        MARKETS[market] = dict(yf=f"{sym}.NS", kind="nse_eq", chain=sym, nse=True, lot=0)
    n_trades = c2.radio("Option cards", [1, 2, 3], horizontal=True, help="Trade ke liye kitne option-card dikhane hain")
    mode = st.radio("Trade mode", ["Auto", "Quality", "Balanced", "Active"], horizontal=True,
                    help="Auto = aapke target trades/din ke hisaab se sabse strict mode chunta hai. Active = zyada trades, kam strict.")
    target = st.slider("Target trades/din (Auto me)", 4, 12, 8) if mode == "Auto" else 8
    with st.expander("⚙️ Advanced"):
        ai_on = st.toggle("AI probability filter", value=True)
        pause_on = st.toggle("Losing setups auto-pause (live results se)", value=True)
        capital = st.number_input("Capital", min_value=1000.0, value=100000.0, step=5000.0)
        risk_pct = st.slider("Risk per trade (%)", 0.25, 2.0, 1.0, 0.25)
        max_sl = st.slider("Daily SL limit (sab TF milakar)", 1, 6, 3)
        lot = st.number_input("Lot / contract size (0 = chain se ya lots mat dikhao)", min_value=0.0, value=0.0,
                              key=f"lot_{market}", format="%.4f")
        if st.button("🧹 Cache saaf karo"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Cache saaf. Ab page refresh hoga.")


@st.fragment(run_every=5)
def app(*args):
    try:
        _app_body(*args)
    except Exception as e:
        st.error(f"Kuch gadbad hui: {type(e).__name__}. Advanced me 'Cache saaf karo' dabao. Phir bhi aaye to neeche ka text bhej do.")
        st.code(traceback.format_exc()[-1500:])


def _app_body(market, n_trades, mode, target, ai_on, capital, risk_pct, max_sl, lot, pause_on):
    cfg = MARKETS[market]
    risk_amt = capital * risk_pct / 100

    # ---------------------------------------------------- 2 · LIVE RATE
    q = live_quote(cfg["yf"])
    lag_q = ((datetime.now(IST) - q["ts"]).total_seconds() / 60) if q else None
    with st.container(border=True):
        st.markdown('<div class="bt">2 · LIVE RATE</div>', unsafe_allow_html=True)
        if q:
            chg, pct = q["price"] - q["prev"], (q["price"] / q["prev"] - 1) * 100
            cl = "up" if chg >= 0 else "dn"
            st.markdown(f"""<div class="px {cl}">{q['price']:,.2f}</div><div class="{cl}">{chg:+,.2f} ({pct:+.2f}%)
<span class="chip {'g' if market_open(cfg) else 'r'}">{'MARKET OPEN' if market_open(cfg) else 'MARKET CLOSED'}</span></div>
<div class="tiles"><div class="tile"><small>Day High</small><b>{q['high']:,.2f}</b></div><div class="tile"><small>Day Low</small><b>{q['low']:,.2f}</b></div>
<div class="tile"><small>Update</small><b>{q['ts'].strftime('%I:%M:%S %p')}{'' if (lag_q is None or not market_open(cfg)) else ' · ' + format(lag_q, '.0f') + ' min purana'}</b></div></div>""", unsafe_allow_html=True)
            if market_open(cfg) and lag_q is not None and lag_q > STALE_MIN:
                st.warning(f"Data {lag_q:.0f} min purana hai (free data me delay hota hai). Entry se pehle apne broker ka live rate zaroor dekho.")
        else:
            st.warning("Live rate nahi mila. Thodi der baad try karo.")

    # ---------------------------------------------------- chain + trend + live volatility
    ch = get_chain(market)
    trend = tf_trend(market)
    raw15 = load_ohlcv(market, "15m")
    atr15, rv = None, None
    if len(raw15) > 120:
        f15 = feat_cached(market, "15m", f"{raw15.index[-1]}|{APP_VER}", raw15, load_htf(cfg["yf"]))
        atr15 = float(f15["atr"].iloc[-1])
        lr = np.log(raw15["close"]).diff().dropna()
        bpd = len(raw15) / max(1, raw15.index.normalize().nunique())
        rv = float(lr.tail(int(5 * bpd)).std() * math.sqrt(bpd * (252 if cfg["nse"] else 365)) * 100)   # realized vol % (live candles se)
    chain_df, summ, spot, exps, ivr = None, None, (q["price"] if q else np.nan), [], None
    score_tr = None
    lot_eff = lot
    if ch.get("ok"):
        exps = pick_expiry(ch, ch["kind"])
        spot = ch["spot"] if ch["spot"] == ch["spot"] else spot
        lot_eff = lot if lot > 0 else (ch.get("lot") or 0)

    # ---------------------------------------------------- 3 · BEST OPTIONS
    with st.container(border=True):
        st.markdown('<div class="bt">3 · BEST OPTIONS — OI DIRECTION + GREEKS (LIVE)</div>', unsafe_allow_html=True)
        if not ch.get("ok"):
            st.warning(ch.get("err", "Option chain nahi mila."))
        else:
            ei = default_expiry_idx(exps, ch["kind"])
            exp_sel = st.selectbox("Expiry", exps, index=ei, format_func=lambda e: e.strftime("%d %b %Y"), key=f"exp_{market}")
            chain_df = prep_expiry(ch, exp_sel, spot)
            summ = chain_summary(chain_df, spot, atr15)
            ivr = (summ["atm_iv"] / rv) if rv else None
            names = {"SHORT_COVERING": "🟢 Short covering", "LONG_UNWINDING": "🔴 Long unwinding", "RANGE": "🟡 Range-bound",
                     "BULLISH_OI": "🟢 Bullish OI", "BEARISH_OI": "🔴 Bearish OI", "NEUTRAL": "⚪ Neutral"}
            score_tr = 0.5 * trend + 0.5 * summ["dir_oi"]
            if summ["setup"] == "RANGE":
                label = "🟡 Range-bound"
            else:
                label = "🟢 Bullish" if score_tr > 0.2 else "🔴 Bearish" if score_tr < -0.2 else "🟡 Sideways"
            fo = lambda x: f"{x:+,.0f}" if summ["has_chg"] else "n/a"
            iv_txt = f"{summ['atm_iv']:.1f}%" + ("" if ivr is None else f" ({ivr:.2f}× RV)")
            st.markdown(f"""<div class="tiles"><div class="tile"><small>Market Trend</small><b>{label}</b></div>
<div class="tile"><small>OI Setup</small><b>{names[summ['setup']]}</b></div><div class="tile"><small>PCR</small><b>{summ['pcr']:.2f}</b></div>
<div class="tile"><small>Support (max PE OI)</small><b>{summ['support']:,.0f}</b></div>
<div class="tile"><small>Resistance (max CE OI)</small><b>{summ['resistance']:,.0f}</b></div><div class="tile"><small>Max Pain</small><b>{summ['max_pain']:,.0f}</b></div>
<div class="tile"><small>ΔOI @ Resistance (CE)</small><b>{fo(summ['ce_res_chg'])}</b></div>
<div class="tile"><small>ΔOI @ Support (PE)</small><b>{fo(summ['pe_sup_chg'])}</b></div>
<div class="tile"><small>ATM IV (vs realized)</small><b>{iv_txt}</b></div></div>
<div class="vt">{summ['note']}</div>
<div class="mut">Source: {ch['src']} · {ch['ts'].strftime('%I:%M:%S %p')} · Expiry me {summ['days']:.1f} din</div>""", unsafe_allow_html=True)
            if not summ["has_chg"]:
                st.caption("Is source me ΔOI (change in OI) nahi aata — direction PCR + technicals se hai.")
            if summ["days"] <= 2:
                st.warning("Expiry ke aas-paas theta bahut high hai: sirf ITM (delta ≥ 0.60) lo. Gamma blast sirf breakout confirm hone par — "
                           f"{SUSTAIN_MIN} min me sustain na ho to exit.")
            if ivr is not None and ivr > IV_RICH:
                st.warning(f"IV mehenga hai (ATM IV = {ivr:.2f}× realized vol). Option buying avoid karo ya spread banao.")
            side = 1 if score_tr >= 0 else -1
            if summ["setup"] == "RANGE":
                st.info("Range-bound market — option buying avoid.")
                sp_ = spread_idea(chain_df, summ)
                if sp_:
                    fm = lambda x: "-" if x != x else f"{x:.2f}"
                    st.markdown(f"**Range idea (app trade nahi leta):** Bear Call Spread — {sp_['kc']:,.0f} CE sell + {sp_['kc'] + sp_['step']:,.0f} CE buy "
                                f"(net credit ≈ {fm(sp_['bcs'])}) · Bull Put Spread — {sp_['kp']:,.0f} PE sell + {sp_['kp'] - sp_['step']:,.0f} PE buy "
                                f"(net credit ≈ {fm(sp_['bps'])})")
            elif label.startswith("🟡"):
                st.info("Direction clear nahi — wait karo.")
            elif atr15 is None:
                st.info("Candle data kam hai, option levels nahi nikal sakte.")
            else:
                move = 1.2 * atr15
                lv = dict(entry=spot, sl=spot - side * move, t1=spot + side * move, t2=spot + 2 * move, t3=spot + 3 * move)
                top = rank_options(chain_df, spot, side, lv, hold_min=90)
                if not top:
                    st.info("Delta 0.55–0.70 wala liquid option abhi nahi mila.")
                for o in top:
                    st.markdown(option_card(o, side, market, lot_eff, risk_amt), unsafe_allow_html=True)
                if top:
                    st.caption("Strike filter: ITM, delta 0.55–0.70 (expiry ke paas ≥ 0.60). Levels = 1.2×live ATR move par live greeks se (estimate).")

    # ---------------------------------------------------- data (sab timeframe) + mode
    nse = cfg["nse"]
    htf = load_htf(cfg["yf"])
    bases, infos = {}, {}
    for tf_ in TFS:
        raw_ = load_ohlcv(market, tf_)
        if raw_.empty or len(raw_) < 300:
            continue
        try:
            bases[tf_], infos[tf_] = ai_cached(market, tf_, f"{raw_.index[-1]}|{APP_VER}", raw_, htf)
        except Exception as e:
            st.caption(f"⚠️ {tf_} timeframe skip hua ({type(e).__name__}).")
    if not bases:
        st.error("Data nahi mila (market band ho sakta hai). Thodi der baad try karo.")
        return
    key = "|".join(f"{k}:{v.index[-1]}" for k, v in bases.items()) + f"|{APP_VER}"
    try:
        cal = calibrate(market, key, bases, float(target), ai_on, max_sl)
    except Exception as e:
        st.caption(f"⚠️ Mode calibration skip hua ({type(e).__name__}) — Balanced mode lagaya.")
        cal = dict(table=[], pick=2, met=False, days=1)
    ci = cal["pick"] if mode == "Auto" else {"Quality": 0, "Balanced": 2, "Active": 4}[mode]
    cf = {**CONFIGS[ci], "ai_on": ai_on}
    sigd, sims = {}, {}
    for tf_, b_ in bases.items():
        try:
            sigd[tf_] = add_signals(b_, nse, cf)
            sims[tf_] = simulate(sigd[tf_], int(tf_[:-1]), max_sl)
        except Exception as e:
            st.caption(f"⚠️ {tf_} ke signal nahi ban paye ({type(e).__name__}).")
    if not sigd:
        st.error("Signals nahi ban paye. 'Cache saaf karo' dabao (Advanced me) ya thodi der baad try karo.")
        return
    merged = merge_trades(sims, max_sl)
    data_lag = None
    if market_open(cfg):
        refm = min(bases, key=lambda t_: int(t_[:-1]))
        data_lag = max(0.0, (datetime.now(IST) - (bases[refm].index[-1] + timedelta(minutes=2 * int(refm[:-1])))).total_seconds() / 60)

    # ---------------------------------------------------- 4 · PREDICTION
    with st.container(border=True):
        st.markdown('<div class="bt">4 · PREDICTION — ALL INDICATORS</div>', unsafe_allow_html=True)
        avail = [t_ for t_ in TFS if t_ in sigd]
        tf = st.radio("Timeframe", avail, index=avail.index("15m") if "15m" in avail else 0, horizontal=True, key="tf_sel")
        d, info = sigd[tf], infos[tf]
        last = d.iloc[-1]
        v = votes_from_row(last)
        if summ:
            v.append({"Indicator": "PCR (OI)", "Value": f"{summ['pcr']:.2f}", "Vote": 1 if summ["pcr"] >= 1.1 else -1 if summ["pcr"] <= 0.7 else 0})
            v.append({"Indicator": "OI setup (ΔOI)", "Value": summ["setup"].replace("_", " ").title(), "Vote": int(np.sign(summ["dir_oi"]))})
        pl, ps = last["p_long"], last["p_short"]
        if pl == pl:
            v.append({"Indicator": "AI model (T1 prob)", "Value": f"L {pl * 100:.0f}% / S {ps * 100:.0f}%",
                      "Vote": 1 if pl > ps + 0.03 else -1 if ps > pl + 0.03 else 0})
        b, s_, net = tally(v)
        if last["adx"] < 18 or abs(net) < 0.35:
            verdict, vc = "⏸️ WAIT — clear direction nahi", "w"
        elif net > 0:
            verdict, vc = f"🟢 BUY CALL (CE) — {b} vs {s_} indicators", "c"
        else:
            verdict, vc = f"🔴 BUY PUT (PE) — {s_} vs {b} indicators", "p"
        st.markdown(f'<div class="card {vc}"><div class="nm">{verdict}</div><div class="vt">ADX {last["adx"]:.0f} · '
                    f'SMC score B{int(last["buy_score"])}/S{int(last["sell_score"])} · sirf closed candle</div></div>', unsafe_allow_html=True)
        tbl = pd.DataFrame(v)
        tbl["Vote"] = tbl["Vote"].map({1: "🟢 Bull", -1: "🔴 Bear", 0: "⚪ Neutral"})
        st.dataframe(tbl, hide_index=True, width="stretch")
        with st.expander("📈 Chart"):
            vv = d.tail(120)
            fig = go.Figure(go.Candlestick(x=vv.index, open=vv["open"], high=vv["high"], low=vv["low"], close=vv["close"],
                                           increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))
            fig.add_trace(go.Scatter(x=vv.index, y=vv["ema20"], name="EMA20", line=dict(width=1.2, color="#38bdf8")))
            fig.add_trace(go.Scatter(x=vv.index, y=vv["ema100"], name="EMA100", line=dict(width=2, color="#2962ff")))
            fig.add_trace(go.Scatter(x=vv.index, y=vv["vwap"], name="VWAP", line=dict(width=1, dash="dot", color="#a78bfa")))
            fig.update_layout(template="plotly_dark", height=380, xaxis_rangeslider_visible=False, paper_bgcolor="#0b0e14",
                              plot_bgcolor="#0b0e14", margin=dict(l=4, r=4, t=6, b=4), showlegend=False)
            st.plotly_chart(fig, width="stretch")

    # ---------------------------------------------------- trade DB sync (sab TF ke trade, duplicate hata kar)
    rows = db_load()
    buckets = live_buckets(rows, market)
    paused = {k: v for k, v in buckets.items() if pause_on and v[0] >= PAUSE_MIN and v[1] < 0}
    ids = {r["id"] for r in rows}
    now = datetime.now(IST)
    cutoff = now - timedelta(days=7)
    if len(merged):
        for _, r in merged[merged["time"] >= cutoff].iterrows():
            tf_r = r["tf"]
            mins_r = int(tf_r[:-1])
            tr_ = pd.Timestamp(r["time"])
            rid = f"{market}|{tf_r}|{tr_.isoformat()}"
            if rid in ids:
                continue
            if any(x["asset"] == market and x["dir"] == r["dir"] and abs((pd.Timestamp(x["time"]) - tr_).total_seconds()) < DEDUP_MIN * 60 for x in rows):
                continue
            fresh = (now - tr_.to_pydatetime()).total_seconds() <= 3 * mins_r * 60
            if fresh and (tf_r, r.get("setup", "")) in paused:
                continue
            opts = None
            if fresh and chain_df is not None:
                side_r = 1 if r["dir"] == "BULLISH" else -1
                lv_r = dict(entry=r["entry"], sl=r["sl"], t1=r["t1"], t2=r["t2"], t3=r["t3"])
                opts = rank_options(chain_df, spot, side_r, lv_r, hold_min=mins_r * 6) or None
            rows.append(new_record(market, tf_r, mins_r, r, opts, live=fresh))
    c5 = load_ohlcv(market, "5m")
    for r in rows:
        if r["asset"] == market and not r.get("final") and len(c5):
            r.update(evaluate(r, c5))
    db_save(rows)
    mine = sorted([r for r in rows if r["asset"] == market], key=lambda r: r["time"])
    today_rows = [r for r in mine if pd.Timestamp(r["time"]).tz_convert(IST).date() == now.date()]
    n_active = sum(1 for r in mine if not r.get("final"))
    m10 = merged[merged["time"] >= now - timedelta(days=10)] if len(merged) else merged
    st10 = stats(m10)
    per_day = round(len(m10) / cal["days"], 1)
    ref15 = bases.get("15m", next(iter(bases.values())))
    moves = big_moves(ref15, merged)

    # ---------------------------------------------------- 5 · TRADE
    with st.container(border=True):
        st.markdown('<div class="bt">5 · TRADE — KAB, KITNE ME, KAHAN TAK</div>', unsafe_allow_html=True)
        exp_txt = "backtest me abhi trade nahi" if not st10 else f"T1 reach <b>{st10['t1']}%</b> · SL <b>{st10['sl']}%</b> · Expectancy <b>{st10['exp']}R</b>"
        st.markdown(f"""<div class="vt">Mode <b>{mode}</b> → <b>{CONFIGS[ci]['name']}</b> · last 10 din: <b>{per_day}</b> trade/din · {exp_txt}<br>
Aaj ab tak: <b>{len(today_rows)}</b> trade (target {target}/din) · Abhi active: <b>{n_active}</b> · Trade sab timeframe (5/10/15/30m) se aate hain</div>""", unsafe_allow_html=True)
        if mode == "Auto" and not cal["met"]:
            st.warning(f"Data me {target} trade/din banne layak signal nahi mile — sabse loose mode lagaya hai. Target kam karo ya Active mode dekho.")
        if st10 and st10["exp"] < 0:
            st.warning("Is mode ka last 10 din ka expectancy negative hai — frequency badhane se accuracy ghat rahi hai. Strict mode (Quality/Balanced) dekho.")
        if paused:
            st.caption("⏸️ Auto-pause (live result kharab): " + ", ".join(f"{k[0]}·{k[1]} ({v[0]} trade, {v[1]:+.2f}R)" for k, v in paused.items()))
        if len(moves):
            cov = int(moves["covered"].sum())
            st.caption(f"Pichle 7 din ke bade moves (1 ghante me ≥ {BIG_MOVE_ATR:g}×ATR): {len(moves)} · trade mila: {cov} ({cov / len(moves) * 100:.0f}%)")
            recent = moves[(moves["time"] >= now - timedelta(minutes=90)) & (~moves["covered"])]
            if len(recent):
                mv = recent.iloc[-1]
                st.warning(f"⚡ Bada {'BULL' if mv['dir'] == 'BULLISH' else 'BEAR'} move chal raha hai ({mv['time'].strftime('%I:%M %p')}) par trade nahi bana — "
                           "filters ne roka. Late entry (chase) mat karo, agle setup ka wait karo.")
        if not mine:
            st.markdown('<div class="card w"><div class="nm">⏳ Naya trade aane ka wait</div><div class="vt">Setup + AI + trend match hone par yahan trade aayega. '
                        'Tab tak koi trade mat lo.</div></div>', unsafe_allow_html=True)
        else:
            rec = mine[-1]
            side = 1 if rec["dir"] == "BULLISH" else -1
            final = rec.get("final")
            chip = "y" if not final else ("g" if rec["status"].startswith(("T1", "T2", "T3")) else "r" if rec["status"] == "SL HIT" else "b")
            spot_now = spot
            entry_ok = (not final) and now <= pd.Timestamp(rec["entry_till"]).to_pydatetime() and \
                abs(spot_now - rec["entry"]) <= 0.5 * abs(rec["entry"] - rec["sl"]) and not rec["h1"]
            t0 = pd.Timestamp(rec["time"]).to_pydatetime()
            no_follow = (not final) and (now - t0).total_seconds() >= SUSTAIN_MIN * 60 and not rec["h1"] and side * (spot_now - rec["entry"]) <= 0
            e_chip = ('<span class="chip r">EXIT: BREAKOUT SUSTAIN NAHI HUA</span>' if no_follow else
                      '<span class="chip g">ENTRY VALID</span>' if entry_ok else '<span class="chip r">ENTRY WINDOW NIKAL GAYA</span>' if not final else "")
            if not final:
                setup_r = rec.get("setup", "")
                htf_now = int(sigd[rec["tf"]].iloc[-1]["htf"]) if rec["tf"] in sigd else 0
                today_sl = sum(1 for r_ in today_rows if r_.get("status") == "SL HIT")
                sp0 = (rec.get("opts") or [{}])[0].get("spread")
                crit = [
                    ("Data fresh hai", data_lag is None or data_lag <= STALE_MIN),
                    ("Market open hai", market_open(cfg)),
                    ("Entry window valid hai", bool(entry_ok)),
                    (f"{SUSTAIN_MIN} min follow-through theek hai", not no_follow),
                    ("Din ki SL limit bachi hai", today_sl < max_sl),
                    ("Setup auto-pause me nahi hai", (rec["tf"], setup_r) not in paused),
                    ("Mode ka 10-din expectancy positive hai (15+ trade)", bool(st10) and st10["exp"] > 0 and st10["n"] >= 15),
                ]
                soft = [
                    ("1h trend ulta nahi hai", htf_now in (0, side)),
                    ("Option-chain trend ulta nahi hai", score_tr is None or score_tr * side >= 0),
                    ("Range-bound nahi hai", summ is None or summ["setup"] != "RANGE"),
                    ("IV mehenga nahi hai", ivr is None or ivr <= IV_RICH),
                    ("AI probability 50% ya zyada", rec.get("ai_p") is None or rec["ai_p"] >= 0.5),
                    ("Option spread kam hai", sp0 is None or sp0 <= 0.08),
                ]
                bad_c, bad_s = [n_ for n_, ok_ in crit if not ok_], [n_ for n_, ok_ in soft if not ok_]
                if bad_c:
                    gv, gc = "⛔ SKIP — abhi ye trade mat lo", "p"
                elif len(bad_s) >= 2:
                    gv, gc = "⚠️ CAUTION — size chhota rakho ya skip karo", "w"
                else:
                    gv, gc = "✅ GO — saari main shartein poori", "c"
                why = "" if not (bad_c or bad_s) else "<br>❌ " + " · ".join(bad_c + bad_s)
                st.markdown(f'<div class="card {gc}"><div class="nm">{gv}</div><div class="vt">{len(crit) + len(soft) - len(bad_c) - len(bad_s)}/{len(crit) + len(soft)} checks poore{why}</div></div>', unsafe_allow_html=True)
                with st.expander("Saari checks dekho"):
                    for n_, ok_ in crit + soft:
                        st.write(("✅ " if ok_ else "❌ ") + n_)
            cc = "c" if side == 1 else "p"
            st.markdown(f"""<div class="card {cc}"><div class="nm">{'🟢 BUY CALL (CE)' if side == 1 else '🔴 BUY PUT (PE)'} · {market} · {rec['tf']} · {rec.get('setup', '')}
<span class="chip {chip}">{rec['status']}</span>{e_chip}</div>
<div class="row"><div class="cell"><small>Spot Entry</small><b>{rec['entry']:,.2f}</b></div><div class="cell"><small>Spot SL</small><b>{rec['sl']:,.2f}</b></div>
<div class="cell"><small>Spot T1</small><b>{rec['t1']:,.2f}</b></div><div class="cell"><small>Spot T2</small><b>{rec['t2']:,.2f}</b></div></div>
<div class="vt">⏰ Entry window: <b>{fmt_t(rec['time'])}</b> se <b>{fmt_t(rec['entry_till'])}</b> tak<br>
✅ Trade valid: <b>{fmt_t(rec['time'])}</b> se <b>{fmt_t(rec['valid_till'])}</b> tak (ya SL/T2 hit hone tak) · Score {rec['score']}/6{'' if rec['ai_p'] is None else f' · AI {rec["ai_p"] * 100:.0f}%'}</div>
<div class="vt"><b>Plan:</b> T1 par 1/3 book → SL entry par · T2 par 1/3 book → SL T1 par · baaki T3 ya timeout.<br>
⏱ <b>Exit rule:</b> entry ke {SUSTAIN_MIN} min me breakout sustain na ho (price entry se T1 ki taraf na chale) to exit — theta se bacho.</div></div>""", unsafe_allow_html=True)
            if summ and ivr is not None and ivr > IV_RICH:
                st.warning(f"IV mehenga hai ({ivr:.2f}× realized vol) — option premium zyada hai, size chhota rakho.")
            opts = rec.get("opts")
            if opts:
                for k, o in enumerate(opts[:n_trades]):
                    st.markdown(option_card(o, side, market, lot_eff, risk_amt, tag=f"· Trade {k + 1}"), unsafe_allow_html=True)
                st.caption("Option levels trade banne ke waqt ke live greeks se nikle (delta-gamma-theta estimate). Asli premium thoda alag ho sakta hai.")
            else:
                st.info("Is trade ke time option chain snapshot nahi tha, isliye option premium levels nahi hain. Upar spot levels se kaam karo.")
        if today_rows:
            st.markdown("**Aaj ke sab trades**")
            th = pd.DataFrame(today_rows).sort_values("time", ascending=False)
            setup_col = th["setup"] if "setup" in th else pd.Series([""] * len(th), index=th.index)
            st.dataframe(pd.DataFrame({"Time": th["time"].map(fmt_t), "TF": th["tf"], "Setup": setup_col,
                                       "Side": th["dir"].map({"BULLISH": "CE", "BEARISH": "PE"}), "Entry": th["entry"], "SL": th["sl"],
                                       "T1": th["t1"], "Status": th["status"]}), hide_index=True, width="stretch")

    # ---------------------------------------------------- 6 · HISTORY
    with st.container(border=True):
        st.markdown('<div class="bt">6 · HISTORY (7 DIN)</div>', unsafe_allow_html=True)
        hist = [r for r in mine if pd.Timestamp(r["time"]) >= cutoff]
        if not hist:
            st.caption("Abhi koi trade history nahi.")
        else:
            h = pd.DataFrame(hist).sort_values("time", ascending=False)
            k = st.columns(4)
            k[0].metric("Trades", len(h))
            k[1].metric("T1 hit", int(h["h1"].sum()))
            k[2].metric("T2 hit", int(h["h2"].sum()))
            k[3].metric("SL hit", int((h["status"] == "SL HIT").sum()))
            setup_h = h["setup"] if "setup" in h else pd.Series([""] * len(h), index=h.index)
            show = pd.DataFrame({"Time": h["time"].map(fmt_t), "TF": h["tf"], "Setup": setup_h,
                                 "Side": h["dir"].map({"BULLISH": "CE", "BEARISH": "PE"}),
                                 "Entry": h["entry"], "SL": h["sl"], "T1": h["t1"], "T2": h["t2"], "Status": h["status"], "R": h["R"],
                                 "Closed": h["closed"].map(fmt_t)})
            st.dataframe(show, hide_index=True, width="stretch")
        st.markdown("**Live scorecard** (jo trade app ne real-time diye)")
        lv_ = [r_ for r_ in mine if r_.get("live") and r_.get("final")]
        if len(lv_) < 8:
            st.caption(f"Abhi sirf {len(lv_)} live trade band hue — sample kam hai. Pehle paper trade karo aur yahan result jama hone do.")
        if lv_:
            ld = pd.DataFrame(lv_)
            st.write(f"Live trades **{len(ld)}** · T1 tak pahunche **{ld['h1'].mean() * 100:.0f}%** · SL (pura) **{(ld['status'] == 'SL HIT').mean() * 100:.0f}%** · "
                     f"Expectancy **{ld['R'].mean():+.2f}R** · Net **{ld['R'].sum():+.1f}R**")
            bk = live_buckets(rows, market)
            if bk:
                st.dataframe(pd.DataFrame([{"TF": k[0], "Setup": k[1], "Trades": v[0], "Win %": round(v[2]), "Expectancy R": round(v[1], 2),
                                            "Status": "⏸️ PAUSED" if k in paused else "OK"} for k, v in sorted(bk.items())]),
                             hide_index=True, width="stretch")
        with st.expander("📊 Backtest: mode-wise trades/din vs accuracy (last 10 din)"):
            ct = pd.DataFrame(cal["table"]).rename(columns={"name": "Mode", "n": "Trades", "per_day": "Trade/din", "t1": "T1 reach %", "sl": "SL %", "exp": "Expectancy R"})
            st.dataframe(ct[["Mode", "Trades", "Trade/din", "T1 reach %", "SL %", "Expectancy R"]], hide_index=True, width="stretch")
            st.caption("Jitni zyada trade/din, utni accuracy aam taur par girti hai. Yahi table dekh kar mode chuno.")
            if len(m10):
                ps_ = m10[m10["outcome"] != "OPEN"].groupby("setup").agg(Trades=("R", "size"), Expectancy_R=("R", "mean"), T1_reach=("h1", "mean"))
                ps_["T1_reach"] = (ps_["T1_reach"] * 100).round(0)
                ps_["Expectancy_R"] = ps_["Expectancy_R"].round(2)
                st.markdown("**Setup-wise (SMC / Breakout / Pullback)**")
                st.dataframe(ps_.reset_index(), hide_index=True, width="stretch")
            if len(m10):
                cut3 = now - timedelta(days=3)
                for nm_, part in (("Pehle 7 din", m10[m10["time"] < cut3]), ("Aakhri 3 din", m10[m10["time"] >= cut3])):
                    s2 = stats(part)
                    st.write(f"{nm_}: " + (f"trades {s2['n']} · T1 reach {s2['t1']}% · SL {s2['sl']}% · Expectancy {s2['exp']}R" if s2 else "trade nahi"))
                st.caption("Dono hisso ka result alag ho to backtest par kam bharosa karo.")
            auc = [x["auc"] for x in info.values()]
            st.write(f"AI AUC ({tf}, out-of-sample): " + " / ".join("—" if a != a else f"{a:.3f}" for a in auc) + "  (0.50 = random)")
    st.caption("Option buying me SL lagna normal hai. Koi bhi system loss ki guarantee nahi deta — risk % se hi lots lo.")


app(market, n_trades, mode, target, ai_on, capital, risk_pct, max_sl, lot, pause_on)
