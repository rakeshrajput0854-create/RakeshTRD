from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from broker_feed import fetch_ltp, get_smartapi_client

st.set_page_config(page_title="RakeshTRD - Nifty & Sensex AI Terminal", layout="wide")

st.title("📊 RakeshTRD — AI Nifty & Sensex Option Terminal")
st.caption(f"Last Updated: {datetime.now().strftime('%d %b %Y, %I:%M:%S %p')} IST | Educational & Analytical Dashboard")

smart_api, broker_status = get_smartapi_client()


def get_index_analysis(ticker_symbol: str, step_size: int, exchange: str, symbol_name: str, token: str | None = None):
    df = yf.download(ticker_symbol, period="5d", interval="15m", progress=False)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].dropna()
    if len(close) < 22:
        return None

    ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
    ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    rsi = float(rsi_series.ffill().fillna(50).iloc[-1])

    spot = float(close.iloc[-1])
    if token:
        live_ltp = fetch_ltp(smart_api, exchange, symbol_name, token)
        if live_ltp is not None:
            spot = live_ltp

    prev_close = float(close.iloc[-2])
    change = spot - prev_close
    atm_strike = int(round(spot / step_size) * step_size)

    score = 0
    if spot > ema9 > ema21:
        score += 2
    elif spot < ema9 < ema21:
        score -= 2

    if rsi > 55:
        score += 1
    elif rsi < 45:
        score -= 1

    if score >= 2:
        bias = "BULLISH (Upar jane ke sanket)"
        trade_ideas = [
            {"Strike": f"{atm_strike} CE", "Type": "ATM Call", "Logic": "9 > 21 EMA + Strong RSI Momentum", "Confidence": "High"},
            {"Strike": f"{atm_strike + step_size} CE", "Type": "OTM Call", "Logic": "Breakout Continuation Setup", "Confidence": "Medium"},
        ]
    elif score <= -2:
        bias = "BEARISH (Niche jane ke sanket)"
        trade_ideas = [
            {"Strike": f"{atm_strike} PE", "Type": "ATM Put", "Logic": "Price < 9 & 21 EMA + Weak RSI", "Confidence": "High"},
            {"Strike": f"{atm_strike - step_size} PE", "Type": "OTM Put", "Logic": "Breakdown Momentum Setup", "Confidence": "Medium"},
        ]
    else:
        bias = "SIDEWAYS / RANGEBOUND"
        trade_ideas = [
            {"Strike": f"{atm_strike} CE / PE", "Type": "No Clear Trend", "Logic": "Wait for EMA Crossover or RSI > 55 / < 45", "Confidence": "Low"},
        ]

    return {
        "spot": round(spot, 2),
        "change": round(change, 2),
        "ema9": round(ema9, 2),
        "ema21": round(ema21, 2),
        "rsi": round(rsi, 2),
        "atm": atm_strike,
        "bias": bias,
        "trades": pd.DataFrame(trade_ideas),
        "chart_data": close.tail(40),
    }


nifty = get_index_analysis("^NSEI", 50, "NSE", "Nifty 50")
sensex = get_index_analysis("^BSESN", 100, "BSE", "SENSEX")

st.markdown("### 🔔 Live Market & Option Update")
u1, u2, u3 = st.columns(3)
with u1:
    st.info(f"**Broker Feed:** {broker_status} | **TF:** 15m (9/21 EMA + RSI 14)")
with u2:
    if nifty:
        st.success(f"**Nifty ATM:** {nifty['atm']} | **Bias:** {nifty['bias']}")
with u3:
    if sensex:
        st.success(f"**Sensex ATM:** {sensex['atm']} | **Bias:** {sensex['bias']}")

st.divider()

col_nifty, col_sensex = st.columns(2)

with col_nifty:
    st.subheader("🇮🇳 NIFTY 50 Live & Option Setup")
    if nifty:
        m1, m2, m3 = st.columns(3)
        m1.metric("Nifty Spot", f"₹{nifty['spot']}", f"{nifty['change']}")
        m2.metric("RSI (14)", f"{nifty['rsi']}")
        m3.metric("9 / 21 EMA", f"{nifty['ema9']} / {nifty['ema21']}")
        st.line_chart(nifty["chart_data"], height=220)
        st.markdown("#### 🎯 Nifty Potential Trade Options")
        st.dataframe(nifty["trades"], use_container_width=True, hide_index=True)
    else:
        st.warning("Nifty data load nahi ho paya.")

with col_sensex:
    st.subheader("📈 SENSEX Live & Option Setup")
    if sensex:
        s1, s2, s3 = st.columns(3)
        s1.metric("Sensex Spot", f"₹{sensex['spot']}", f"{sensex['change']}")
        s2.metric("RSI (14)", f"{sensex['rsi']}")
        s3.metric("9 / 21 EMA", f"{sensex['ema9']} / {sensex['ema21']}")
        st.line_chart(sensex["chart_data"], height=220)
        st.markdown("#### 🎯 Sensex Potential Trade Options")
        st.dataframe(sensex["trades"], use_container_width=True, hide_index=True)
    else:
        st.warning("Sensex data load nahi ho paya.")

if st.button("🔄 Refresh Live Data"):
    st.rerun()