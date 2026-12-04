import pyotp
import streamlit as st
from SmartApi import SmartConnect


@st.cache_resource(ttl=3600)
def get_smartapi_client():
    cfg = st.secrets.get("angel", {})
    api_key = cfg.get("api_key")
    client_code = cfg.get("client_code")
    mpin = cfg.get("mpin")
    totp_secret = cfg.get("totp_secret")

    if not all([api_key, client_code, mpin, totp_secret]):
        return None, "Fallback Mode (Secrets not configured)"

    try:
        smart_api = SmartConnect(api_key=api_key)
        totp = pyotp.TOTP(totp_secret).now()
        session = smart_api.generateSession(client_code, mpin, totp)
        if not session.get("status"):
            return None, f"Login failed: {session.get('message')}"
        return smart_api, "Angel SmartAPI Connected"
    except Exception as exc:
        return None, f"Connection error: {exc}"


def fetch_ltp(smart_api, exchange: str, symbol: str, token: str):
    if smart_api is None or not token:
        return None
    try:
        resp = smart_api.ltpData(exchange, symbol, str(token))
        if resp and resp.get("status") and resp.get("data"):
            return float(resp["data"]["ltp"])
    except Exception:
        pass
    return None