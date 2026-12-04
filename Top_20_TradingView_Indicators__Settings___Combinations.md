# Top 20 TradingView Indicators, Settings & Combinations

## 1. Trend Indicators
1. **Exponential Moving Average (EMA)**
   - **Settings:** Intraday/Scalping: `9` & `21` EMA | Trend/Swing: `50` & `200` EMA
   - **Method:** Recent candles ko zyada weight deta hai; `200 EMA` ke upar bullish bias aur `9/21` crossover short-term momentum ke liye.
2. **Supertrend**
   - **Settings:** `ATR Period: 10`, `Multiplier: 3` (scalping ke liye `7` aur `2`–`2.5`)
   - **Method:** Price ke niche Green = bullish, price ke upar Red = bearish aur trailing stop-loss.
3. **Ichimoku Cloud**
   - **Settings:** `Tenkan: 9`, `Kijun: 26`, `Senkou B: 52`, `Displacement: 26`
   - **Method:** Cloud ke upar uptrend, cloud ke andar sideways/no-trade zone.
4. **Parabolic SAR**
   - **Settings:** `Start: 0.02`, `Increment: 0.02`, `Maximum: 0.2`
   - **Method:** Dots price ke niche uptrend aur price ke upar shift hone par reversal signal.
5. **ADX (Average Directional Index)**
   - **Settings:** `ADX Smoothing: 14`, `DI Length: 14`
   - **Method:** Trend ki strength batata hai (`25+` strong trend, `20` se niche sideways).

## 2. Momentum Indicators
6. **RSI (Relative Strength Index)**
   - **Settings:** `Length: 14`, `Overbought: 70`, `Oversold: 30`
   - **Method:** Overbought/oversold zones aur divergence se reversal/momentum check.
7. **MACD**
   - **Settings:** `Fast: 12`, `Slow: 26`, `Signal: 9`
   - **Method:** MACD aur Signal line crossover + histogram momentum.
8. **Stochastic Oscillator**
   - **Settings:** `%K: 14`, `%K Smoothing: 3`, `%D Smoothing: 3`, `80 / 20`
   - **Method:** Range/sideways market mein fast overbought/oversold signals.
9. **CCI (Commodity Channel Index)**
   - **Settings:** `Length: 20` (`+100` / `-100`)
   - **Method:** `+100` ke upar strong up move aur `-100` ke niche strong down move.
10. **Williams %R**
    - **Settings:** `Length: 14` (`-20` / `-80`)
    - **Method:** `0` se `-20` overbought aur `-80` se `-100` oversold zone.

## 3. Volume & Institutional Indicators
11. **VWAP**
    - **Settings:** Session-based (`Daily Reset`)
    - **Method:** Intraday institutional average price; upar bullish, niche bearish bias.
12. **Volume Profile (VPVR / Fixed Range)**
    - **Settings:** `Row Size: 24` (ya auto), `Value Area: 70%`
    - **Method:** High-volume nodes aur `POC (Point of Control)` par strong support/resistance.
13. **OBV (On-Balance Volume)**
    - **Settings:** Default
    - **Method:** Volume accumulation/distribution aur price divergence.
14. **Chaikin Money Flow (CMF)**
    - **Settings:** `Length: 20`
    - **Method:** `0` ke upar buying pressure, `0` ke niche selling pressure.

## 4. Volatility Indicators
15. **Bollinger Bands**
    - **Settings:** `Length: 20`, `StdDev: 2`
    - **Method:** Band squeeze ke baad breakout aur mean reversion.
16. **ATR (Average True Range)**
    - **Settings:** `Length: 14`
    - **Method:** Volatility aur dynamic stop-loss (`1x`–`2x ATR`) ke liye.
17. **Keltner Channels**
    - **Settings:** `Length: 20`, `Multiplier: 2`
    - **Method:** ATR-based channel breakout aur trend continuation.

## 5. Smart Money & Price Action
18. **Smart Money Concepts (SMC — LuxAlgo)**
    - **Settings:** `Swing Length: 5` (intraday) / `10–50` (higher TF), `Order Blocks & FVG`
    - **Method:** Order blocks, FVG, BOS aur CHoCH levels.
19. **Pivot Points Standard**
    - **Settings:** `Type: Traditional`, `Timeframe: Auto`
    - **Method:** Previous day High/Low/Close se intraday support/resistance (`S1-S3`, `R1-R3`).
20. **CPR (Central Pivot Range)**
    - **Settings:** Daily (`TC`, `Pivot`, `BC`)
    - **Method:** Narrow CPR aane wale trending move ka sanket deta hai.

## Best Combinations
- **Intraday Momentum (5m/15m):** `VWAP` + `9 & 21 EMA` + `RSI (14)`
- **Breakout / Squeeze:** `Bollinger Bands (20, 2)` + `ADX (14)` + `Volume Profile`
- **Swing / Trend (1H/Daily):** `50 & 200 EMA` + `MACD (12, 26, 9)` + `ATR (14)`
- **Liquidity & Price Action:** `CPR / Pivot Points` + `FVG / Order Blocks` + `VWAP`