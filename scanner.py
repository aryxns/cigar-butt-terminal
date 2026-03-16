"""
Cigar Butt Stock Scanner Engine

Identifies deeply oversold stocks with potential catalysts for mean reversion.
Filters out value traps by checking for structural decline signals.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import traceback


# Universe: S&P 500 + some mid-caps known to have cigar butt potential
# We'll scan a broad universe and filter down
SCAN_UNIVERSE = [
    # Large caps that can get oversold
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA", "JPM", "V", "JNJ",
    "WMT", "PG", "MA", "UNH", "HD", "DIS", "BAC", "XOM", "CSCO", "VZ",
    "INTC", "PFE", "KO", "PEP", "MRK", "T", "ABT", "CVX", "CMCSA", "ADBE",
    "NKE", "CRM", "ORCL", "ACN", "COST", "TXN", "QCOM", "MDT", "HON", "UPS",
    "LMT", "AMGN", "IBM", "GE", "CAT", "BA", "MMM", "GS", "AXP", "BLK",
    # Mid-caps more likely to be cigar butts
    "VFC", "LEVI", "HBI", "GPS", "AAL", "UAL", "DAL",
    "F", "GM", "RIVN", "LCID", "SNAP", "PINS", "ETSY", "PYPL", "SQ", "HOOD",
    "SOFI", "UPST", "AFRM", "OPEN", "WISH", "SKLZ", "PLTR", "CRWD", "ZM", "DOCU",
    "TDOC", "PTON", "COIN", "RBLX", "U", "PATH", "DKNG", "CHWY",
    "W", "ABNB", "LYFT", "UBER", "DASH", "BILL", "FIVN", "ZI",
    "CLF", "X", "AA", "FCX", "MOS", "NUE", "STLD", "CF", "MP", "LAC",
    "BMY", "GILD", "BIIB", "REGN", "VRTX", "MRNA", "BNTX", "LLY", "AZN", "NVO",
    "BABA", "JD", "PDD", "BIDU", "NIO", "XPEV", "LI", "TME", "BILI", "IQ",
    "RIG", "OXY", "DVN", "FANG", "MPC", "VLO", "PSX", "EOG",
    "FDX", "DE", "ADM", "BG", "AGCO", "CNHI", "WFC", "C", "USB", "SCHW",
]


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI indicator."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_bollinger_position(prices: pd.Series, period: int = 20) -> float:
    """Where is current price relative to Bollinger Bands? 0 = lower band, 1 = upper band."""
    sma = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    if upper.iloc[-1] == lower.iloc[-1]:
        return 0.5
    position = (prices.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1])
    return float(position)


def compute_volume_spike(volumes: pd.Series, period: int = 20) -> float:
    """Ratio of recent volume to average volume. High ratio on down days = capitulation."""
    avg_vol = volumes.rolling(window=period).mean().iloc[-1]
    if avg_vol == 0:
        return 1.0
    return float(volumes.iloc[-1] / avg_vol)


def detect_capitulation(hist: pd.DataFrame) -> dict:
    """Detect if recent selling looks like capitulation (high volume + big drop)."""
    if len(hist) < 5:
        return {"detected": False, "score": 0}

    recent = hist.tail(10)
    down_days = recent[recent["Close"] < recent["Open"]]

    if len(down_days) == 0:
        return {"detected": False, "score": 0}

    avg_vol = hist["Volume"].rolling(20).mean().iloc[-1]
    high_vol_down = down_days[down_days["Volume"] > avg_vol * 1.5]

    score = min(len(high_vol_down) / 3.0, 1.0)  # normalize to 0-1
    return {
        "detected": score > 0.3,
        "score": round(score, 2),
        "high_volume_down_days": len(high_vol_down),
    }


def compute_rolling_vwap(hist: pd.DataFrame, window: int) -> list[float | None]:
    """Compute rolling VWAP over a given window. Returns list aligned to hist index."""
    tp = (hist["High"] + hist["Low"] + hist["Close"]) / 3
    tp_vol = tp * hist["Volume"]
    rolling_tp_vol = tp_vol.rolling(window=window, min_periods=window).sum()
    rolling_vol = hist["Volume"].rolling(window=window, min_periods=window).sum()
    vwap = rolling_tp_vol / rolling_vol
    return [round(float(v), 2) if not pd.isna(v) else None for v in vwap]


def find_support_resistance(hist: pd.DataFrame, n_levels: int = 5) -> dict:
    """
    Find support/resistance levels optimized for cigar butt / mean-reversion.

    Method:
    1. Volume-weighted price clustering (where most trading happened)
    2. Local swing lows (bounce levels = potential support)
    3. Local swing highs (resistance / prior breakdown levels)
    4. Key moving averages as dynamic S/R
    """
    closes = hist["Close"].values
    highs = hist["High"].values
    lows = hist["Low"].values
    volumes = hist["Volume"].values
    current = float(closes[-1])

    # --- Volume Profile: find price levels with highest volume ---
    price_min, price_max = float(np.min(lows)), float(np.max(highs))
    n_bins = 40
    bin_edges = np.linspace(price_min, price_max, n_bins + 1)
    vol_profile = np.zeros(n_bins)

    for i in range(len(closes)):
        # Distribute volume across the day's range
        day_low, day_high = float(lows[i]), float(highs[i])
        for b in range(n_bins):
            bin_lo, bin_hi = bin_edges[b], bin_edges[b + 1]
            if day_low <= bin_hi and day_high >= bin_lo:
                overlap = min(day_high, bin_hi) - max(day_low, bin_lo)
                day_range = day_high - day_low if day_high != day_low else 1
                vol_profile[b] += volumes[i] * (overlap / day_range)

    # Find volume nodes (peaks in volume profile)
    vol_levels = []
    for b in range(1, n_bins - 1):
        if vol_profile[b] > vol_profile[b - 1] and vol_profile[b] > vol_profile[b + 1]:
            price_level = (bin_edges[b] + bin_edges[b + 1]) / 2
            vol_levels.append({
                "price": round(price_level, 2),
                "volume": float(vol_profile[b]),
                "type": "support" if price_level < current else "resistance",
                "source": "volume_node",
            })

    # Sort by volume, take top ones
    vol_levels.sort(key=lambda x: x["volume"], reverse=True)
    vol_levels = vol_levels[:6]

    # --- Swing lows (support) and swing highs (resistance) ---
    swing_window = 5
    swing_supports = []
    swing_resistances = []

    for i in range(swing_window, len(closes) - swing_window):
        # Swing low
        if lows[i] == min(lows[i - swing_window:i + swing_window + 1]):
            swing_supports.append({
                "price": round(float(lows[i]), 2),
                "date": hist.index[i].strftime("%Y-%m-%d"),
                "type": "support",
                "source": "swing_low",
            })
        # Swing high
        if highs[i] == max(highs[i - swing_window:i + swing_window + 1]):
            swing_resistances.append({
                "price": round(float(highs[i]), 2),
                "date": hist.index[i].strftime("%Y-%m-%d"),
                "type": "resistance",
                "source": "swing_high",
            })

    # Cluster nearby levels (within 2% of each other)
    def cluster_levels(levels, threshold_pct=0.02):
        if not levels:
            return []
        sorted_lvls = sorted(levels, key=lambda x: x["price"])
        clusters = []
        current_cluster = [sorted_lvls[0]]

        for lvl in sorted_lvls[1:]:
            if abs(lvl["price"] - current_cluster[-1]["price"]) / current_cluster[-1]["price"] < threshold_pct:
                current_cluster.append(lvl)
            else:
                # Take the average of the cluster
                avg_price = sum(l["price"] for l in current_cluster) / len(current_cluster)
                clusters.append({
                    "price": round(avg_price, 2),
                    "type": current_cluster[0]["type"],
                    "source": current_cluster[0]["source"],
                    "touches": len(current_cluster),
                })
                current_cluster = [lvl]

        if current_cluster:
            avg_price = sum(l["price"] for l in current_cluster) / len(current_cluster)
            clusters.append({
                "price": round(avg_price, 2),
                "type": current_cluster[0]["type"],
                "source": current_cluster[0]["source"],
                "touches": len(current_cluster),
            })
        return clusters

    clustered_supports = cluster_levels(swing_supports)
    clustered_resistances = cluster_levels(swing_resistances)

    # --- Moving averages as dynamic S/R ---
    ma_levels = []
    for period, label in [(50, "SMA 50"), (200, "SMA 200")]:
        if len(closes) >= period:
            ma_val = float(pd.Series(closes).rolling(period).mean().iloc[-1])
            ma_levels.append({
                "price": round(ma_val, 2),
                "type": "support" if ma_val < current else "resistance",
                "source": label,
                "touches": 0,
            })

    # --- Fibonacci retracement from 52w high to recent low ---
    high_52w = float(np.max(highs))
    low_52w = float(np.min(lows))
    fib_range = high_52w - low_52w
    fib_levels = []
    if fib_range > 0:
        for ratio, label in [(0.236, "Fib 23.6%"), (0.382, "Fib 38.2%"), (0.5, "Fib 50%"), (0.618, "Fib 61.8%")]:
            fib_price = low_52w + fib_range * ratio
            fib_levels.append({
                "price": round(fib_price, 2),
                "type": "support" if fib_price < current else "resistance",
                "source": label,
                "touches": 0,
            })

    # Combine all levels, deduplicate, sort
    all_levels = vol_levels + clustered_supports + clustered_resistances + ma_levels + fib_levels

    # Filter out levels too far from current price (>40%)
    all_levels = [l for l in all_levels if abs(l["price"] - current) / current < 0.40]

    # Sort: supports descending (nearest first), resistances ascending
    supports = sorted([l for l in all_levels if l["type"] == "support"], key=lambda x: x["price"], reverse=True)[:n_levels]
    resistances = sorted([l for l in all_levels if l["type"] == "resistance"], key=lambda x: x["price"])[:n_levels]

    return {
        "supports": supports,
        "resistances": resistances,
    }


def get_chart_data(ticker: str) -> dict | None:
    """Get enriched chart data with VWAPs and S/R levels for a ticker."""
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="1y")

        if hist.empty or len(hist) < 30:
            return None

        current_price = float(hist["Close"].iloc[-1])

        # Price data
        prices = [round(float(p), 2) for p in hist["Close"]]
        dates = [d.strftime("%Y-%m-%d") for d in hist.index]
        highs = [round(float(p), 2) for p in hist["High"]]
        lows_list = [round(float(p), 2) for p in hist["Low"]]
        volumes = [int(v) for v in hist["Volume"]]

        # Rolling VWAPs
        vwap_7 = compute_rolling_vwap(hist, 7)
        vwap_30 = compute_rolling_vwap(hist, 30)
        vwap_90 = compute_rolling_vwap(hist, 90)
        vwap_365 = compute_rolling_vwap(hist, min(365, len(hist)))

        # Support & Resistance
        sr = find_support_resistance(hist)

        # SMA lines for chart
        sma_50 = [round(float(v), 2) if not pd.isna(v) else None
                  for v in hist["Close"].rolling(50).mean()]
        sma_200 = [round(float(v), 2) if not pd.isna(v) else None
                   for v in hist["Close"].rolling(200).mean()] if len(hist) >= 200 else []

        return {
            "ticker": ticker,
            "current_price": current_price,
            "dates": dates,
            "prices": prices,
            "highs": highs,
            "lows": lows_list,
            "volumes": volumes,
            "vwap_7": vwap_7,
            "vwap_30": vwap_30,
            "vwap_90": vwap_90,
            "vwap_365": vwap_365,
            "sma_50": sma_50,
            "sma_200": sma_200,
            "support_resistance": sr,
        }
    except Exception as e:
        traceback.print_exc()
        return None


def analyze_stock(ticker: str) -> dict | None:
    """Full cigar butt analysis for a single stock."""
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="1y")

        if hist.empty or len(hist) < 60:
            return None

        info = stock.info
        current_price = hist["Close"].iloc[-1]

        # --- OVERSOLD METRICS ---
        rsi_14 = compute_rsi(hist["Close"], 14)
        rsi_now = float(rsi_14.iloc[-1]) if not pd.isna(rsi_14.iloc[-1]) else 50

        # Price decline from 52-week high
        high_52w = hist["Close"].max()
        decline_from_high = float((current_price - high_52w) / high_52w * 100)

        # Bollinger band position
        bb_position = compute_bollinger_position(hist["Close"])

        # Volume analysis
        vol_spike = compute_volume_spike(hist["Volume"])
        capitulation = detect_capitulation(hist)

        # Price vs moving averages
        sma_50 = hist["Close"].rolling(50).mean().iloc[-1]
        sma_200 = hist["Close"].rolling(200).mean().iloc[-1] if len(hist) >= 200 else sma_50
        price_vs_sma50 = float((current_price - sma_50) / sma_50 * 100)
        price_vs_sma200 = float((current_price - sma_200) / sma_200 * 100) if len(hist) >= 200 else None

        # --- OVERSOLD SCORE (0-100, higher = more oversold) ---
        oversold_score = 0
        # RSI contribution (0-30 points)
        if rsi_now < 30:
            oversold_score += 30 * (1 - rsi_now / 30)
        elif rsi_now < 40:
            oversold_score += 15 * (1 - (rsi_now - 30) / 10)

        # Decline from high (0-30 points)
        if decline_from_high < -20:
            oversold_score += min(30, abs(decline_from_high) - 20)

        # Bollinger position (0-20 points)
        if bb_position < 0.2:
            oversold_score += 20 * (1 - bb_position / 0.2)

        # Capitulation bonus (0-20 points)
        oversold_score += capitulation["score"] * 20

        # --- FUNDAMENTAL HEALTH (filter value traps) ---
        market_cap = info.get("marketCap", 0)
        total_debt = info.get("totalDebt", 0)
        total_cash = info.get("totalCash", 0)
        revenue = info.get("totalRevenue", 0)
        profit_margins = info.get("profitMargins", 0)
        current_ratio = info.get("currentRatio", 0)
        pb_ratio = info.get("priceToBook", 0)
        pe_ratio = info.get("trailingPE", 0)
        forward_pe = info.get("forwardPE", 0)
        free_cashflow = info.get("freeCashflow", 0)
        revenue_growth = info.get("revenueGrowth", 0)
        earnings_growth = info.get("earningsGrowth", 0)

        # Structural risk score (0-100, higher = MORE risk of value trap)
        structural_risk = 0

        # Debt burden
        if market_cap and market_cap > 0:
            debt_to_mcap = total_debt / market_cap if total_debt else 0
            if debt_to_mcap > 1.0:
                structural_risk += 25
            elif debt_to_mcap > 0.5:
                structural_risk += 15

        # Negative cash flow
        if free_cashflow and free_cashflow < 0:
            structural_risk += 20

        # Shrinking revenue
        if revenue_growth and revenue_growth < -0.1:
            structural_risk += 20
        elif revenue_growth and revenue_growth < 0:
            structural_risk += 10

        # Terrible margins
        if profit_margins and profit_margins < -0.2:
            structural_risk += 15
        elif profit_margins and profit_margins < 0:
            structural_risk += 8

        # Low current ratio (liquidity risk)
        if current_ratio and current_ratio < 1.0:
            structural_risk += 10

        # No cash buffer
        if total_cash and market_cap and market_cap > 0:
            cash_ratio = total_cash / market_cap
            if cash_ratio < 0.02:
                structural_risk += 10

        # --- CATALYST DETECTION ---
        catalysts = []
        catalyst_score = 0

        # Earnings date proximity
        try:
            earnings_dates = stock.get_earnings_dates(limit=4)
            if earnings_dates is not None and len(earnings_dates) > 0:
                upcoming = earnings_dates.index[earnings_dates.index >= pd.Timestamp.now(tz=earnings_dates.index.tz)]
                if len(upcoming) > 0:
                    next_earnings = upcoming[-1] if hasattr(upcoming[-1], 'date') else upcoming[-1]
                    days_to_earnings = (next_earnings.tz_localize(None) - pd.Timestamp.now()).days if hasattr(next_earnings, 'tz_localize') else 30
                    if 0 < days_to_earnings <= 45:
                        catalysts.append({
                            "type": "earnings",
                            "description": f"Earnings in ~{days_to_earnings} days",
                            "date": str(next_earnings.date()) if hasattr(next_earnings, 'date') else str(next_earnings),
                            "impact": "high",
                            "planned": True,
                        })
                        catalyst_score += 25
        except Exception:
            pass

        # Forward PE much lower than trailing = analysts expect earnings growth
        if forward_pe and pe_ratio and forward_pe > 0 and pe_ratio > 0:
            if forward_pe < pe_ratio * 0.7:
                catalysts.append({
                    "type": "earnings_recovery",
                    "description": f"Forward PE ({forward_pe:.1f}) much lower than trailing ({pe_ratio:.1f}) - analysts expect recovery",
                    "impact": "high",
                    "planned": True,
                })
                catalyst_score += 20

        # Positive earnings growth expected despite price decline
        if earnings_growth and earnings_growth > 0.1 and decline_from_high < -20:
            catalysts.append({
                "type": "earnings_growth",
                "description": f"Earnings growing {earnings_growth*100:.0f}% despite {decline_from_high:.0f}% price drop",
                "impact": "high",
                "planned": True,
            })
            catalyst_score += 20

        # Revenue growth positive (business not broken)
        if revenue_growth and revenue_growth > 0.05:
            catalysts.append({
                "type": "revenue_growth",
                "description": f"Revenue still growing at {revenue_growth*100:.1f}%",
                "impact": "medium",
                "planned": True,
            })
            catalyst_score += 10

        # Price to book below 1 (asset value exceeds market cap)
        if pb_ratio and 0 < pb_ratio < 1.0:
            catalysts.append({
                "type": "asset_value",
                "description": f"P/B ratio {pb_ratio:.2f} - trading below book value",
                "impact": "medium",
                "planned": False,
            })
            catalyst_score += 15

        # Insider buying (check recommendations as proxy)
        try:
            recommendations = stock.recommendations
            if recommendations is not None and len(recommendations) > 0:
                recent_recs = recommendations.tail(5)
                if "To Grade" in recent_recs.columns:
                    upgrades = recent_recs[recent_recs["To Grade"].str.contains("Buy|Overweight|Outperform", case=False, na=False)]
                    if len(upgrades) > 0:
                        catalysts.append({
                            "type": "analyst_upgrade",
                            "description": f"{len(upgrades)} recent analyst upgrades",
                            "impact": "medium",
                            "planned": True,
                        })
                        catalyst_score += 15
                elif "strongBuy" in recent_recs.columns:
                    latest = recent_recs.iloc[-1]
                    buy_count = int(latest.get("strongBuy", 0) or 0) + int(latest.get("buy", 0) or 0)
                    sell_count = int(latest.get("strongSell", 0) or 0) + int(latest.get("sell", 0) or 0)
                    if buy_count > sell_count * 2 and buy_count > 3:
                        catalysts.append({
                            "type": "analyst_consensus",
                            "description": f"Analysts favor buy ({buy_count} buy vs {sell_count} sell)",
                            "impact": "medium",
                            "planned": True,
                        })
                        catalyst_score += 15
        except Exception:
            pass

        # Institutional holders (big money = incentive to pump back)
        try:
            inst_holders = info.get("heldPercentInstitutions", 0)
            if inst_holders and inst_holders > 0.7:
                catalysts.append({
                    "type": "institutional_support",
                    "description": f"{inst_holders*100:.0f}% institutional ownership - big players incentivized to recover price",
                    "impact": "medium",
                    "planned": False,
                })
                catalyst_score += 10
        except Exception:
            pass

        # Short interest (potential squeeze)
        try:
            short_ratio = info.get("shortRatio", 0)
            short_pct = info.get("shortPercentOfFloat", 0)
            if short_pct and short_pct > 0.1:
                catalysts.append({
                    "type": "short_squeeze_potential",
                    "description": f"{short_pct*100:.1f}% short interest (ratio: {short_ratio:.1f} days) - squeeze potential",
                    "impact": "high" if short_pct > 0.2 else "medium",
                    "planned": False,
                })
                catalyst_score += 15 if short_pct > 0.2 else 8
        except Exception:
            pass

        # Buyback program / dividends (floor support)
        div_yield = info.get("dividendYield", 0) or 0
        # yfinance sometimes returns yield as whole number (2.83) vs decimal (0.0283)
        if div_yield > 1:
            div_yield = div_yield / 100
        if div_yield and div_yield > 0.03:
            catalysts.append({
                "type": "dividend_support",
                "description": f"{div_yield*100:.1f}% dividend yield provides floor",
                "impact": "medium",
                "planned": True,
            })
            catalyst_score += 10

        # --- COMPOSITE CIGAR BUTT SCORE ---
        # High oversold + low structural risk + high catalyst = best cigar butt
        if structural_risk >= 70:
            # Likely a value trap, penalize heavily
            composite = oversold_score * 0.3 + catalyst_score * 0.2 - structural_risk * 0.5
        else:
            composite = (
                oversold_score * 0.40
                + catalyst_score * 0.35
                - structural_risk * 0.25
            )

        composite = max(0, min(100, composite))

        # Build the 30-day price history for sparkline
        recent_prices = hist["Close"].tail(60).tolist()
        recent_dates = [d.strftime("%Y-%m-%d") for d in hist.index[-60:]]

        return {
            "ticker": ticker,
            "name": info.get("shortName", ticker),
            "sector": info.get("sector", "Unknown"),
            "industry": info.get("industry", "Unknown"),
            "current_price": round(float(current_price), 2),
            "market_cap": market_cap,
            "market_cap_fmt": _format_market_cap(market_cap),

            # Scores
            "composite_score": round(composite, 1),
            "oversold_score": round(oversold_score, 1),
            "structural_risk": round(structural_risk, 1),
            "catalyst_score": round(catalyst_score, 1),

            # Oversold details
            "rsi_14": round(rsi_now, 1),
            "decline_from_high_pct": round(decline_from_high, 1),
            "high_52w": round(float(high_52w), 2),
            "bb_position": round(bb_position, 3),
            "price_vs_sma50": round(price_vs_sma50, 1),
            "price_vs_sma200": round(price_vs_sma200, 1) if price_vs_sma200 is not None else None,
            "volume_spike": round(vol_spike, 2),
            "capitulation": capitulation,

            # Fundamentals
            "pe_ratio": round(pe_ratio, 1) if pe_ratio else None,
            "forward_pe": round(forward_pe, 1) if forward_pe else None,
            "pb_ratio": round(pb_ratio, 2) if pb_ratio else None,
            "profit_margins": round(profit_margins * 100, 1) if profit_margins else None,
            "revenue_growth": round(revenue_growth * 100, 1) if revenue_growth else None,
            "earnings_growth": round(earnings_growth * 100, 1) if earnings_growth else None,
            "free_cashflow": free_cashflow,
            "free_cashflow_fmt": _format_market_cap(free_cashflow) if free_cashflow else "N/A",
            "current_ratio": round(current_ratio, 2) if current_ratio else None,
            "debt_to_equity": round(info.get("debtToEquity", 0) or 0, 1),
            "dividend_yield": round(div_yield * 100, 2) if div_yield else 0,

            # Catalysts
            "catalysts": catalysts,
            "catalyst_count": len(catalysts),
            "has_planned_catalyst": any(c.get("planned") for c in catalysts),

            # Chart data
            "price_history": recent_prices,
            "price_dates": recent_dates,
        }

    except Exception as e:
        traceback.print_exc()
        return None


def _format_market_cap(value):
    if not value:
        return "N/A"
    if value < 0:
        sign = "-"
        value = abs(value)
    else:
        sign = ""
    if value >= 1e12:
        return f"{sign}${value/1e12:.1f}T"
    elif value >= 1e9:
        return f"{sign}${value/1e9:.1f}B"
    elif value >= 1e6:
        return f"{sign}${value/1e6:.0f}M"
    else:
        return f"{sign}${value:,.0f}"


def run_scan(tickers: list[str] | None = None, max_workers: int = 8) -> list[dict]:
    """Scan universe for cigar butt candidates. Returns sorted list."""
    if tickers is None:
        tickers = SCAN_UNIVERSE

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(analyze_stock, t): t for t in tickers}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                result = future.result()
                if result is not None:
                    results.append(result)
            except Exception as e:
                print(f"Error scanning {ticker}: {e}")

    # Sort by composite score (higher = better cigar butt candidate)
    results.sort(key=lambda x: x["composite_score"], reverse=True)
    return results


# =====================================================================
# FLOW 3: OVERVALUED / CORRECTION CANDIDATE SCANNER
# =====================================================================

def detect_euphoria(hist: pd.DataFrame) -> dict:
    """Detect euphoric buying - high volume on up days near highs."""
    if len(hist) < 10:
        return {"detected": False, "score": 0}

    recent = hist.tail(10)
    up_days = recent[recent["Close"] > recent["Open"]]

    if len(up_days) == 0:
        return {"detected": False, "score": 0}

    avg_vol = hist["Volume"].rolling(20).mean().iloc[-1]
    high_vol_up = up_days[up_days["Volume"] > avg_vol * 1.5]

    score = min(len(high_vol_up) / 3.0, 1.0)
    return {
        "detected": score > 0.3,
        "score": round(score, 2),
        "high_volume_up_days": len(high_vol_up),
    }


def analyze_stock_overvalued(ticker: str) -> dict | None:
    """Analyze a stock for overvaluation and correction risk."""
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="1y")

        if hist.empty or len(hist) < 60:
            return None

        info = stock.info
        current_price = hist["Close"].iloc[-1]

        # --- OVERBOUGHT METRICS ---
        rsi_14 = compute_rsi(hist["Close"], 14)
        rsi_now = float(rsi_14.iloc[-1]) if not pd.isna(rsi_14.iloc[-1]) else 50

        # Price rise from 52-week low
        low_52w = hist["Close"].min()
        high_52w = hist["Close"].max()
        rise_from_low = float((current_price - low_52w) / low_52w * 100)
        distance_from_high = float((current_price - high_52w) / high_52w * 100)

        # Bollinger band position
        bb_position = compute_bollinger_position(hist["Close"])

        # Volume analysis
        vol_spike = compute_volume_spike(hist["Volume"])
        euphoria = detect_euphoria(hist)

        # Price vs moving averages
        sma_50 = hist["Close"].rolling(50).mean().iloc[-1]
        sma_200 = hist["Close"].rolling(200).mean().iloc[-1] if len(hist) >= 200 else sma_50
        price_vs_sma50 = float((current_price - sma_50) / sma_50 * 100)
        price_vs_sma200 = float((current_price - sma_200) / sma_200 * 100) if len(hist) >= 200 else None

        # --- OVERBOUGHT SCORE (0-100, higher = more overbought) ---
        overbought_score = 0

        # RSI contribution (0-30 points)
        if rsi_now > 70:
            overbought_score += 30 * ((rsi_now - 70) / 30)
        elif rsi_now > 60:
            overbought_score += 15 * ((rsi_now - 60) / 10)

        # Rise from low (0-25 points) - massive run-ups are stretched
        if rise_from_low > 100:
            overbought_score += min(25, (rise_from_low - 100) / 8)
        elif rise_from_low > 50:
            overbought_score += min(12, (rise_from_low - 50) / 8)

        # Bollinger position (0-20 points) - above upper band
        if bb_position > 0.8:
            overbought_score += 20 * ((bb_position - 0.8) / 0.2)

        # Above SMA50 significantly (0-15 points)
        if price_vs_sma50 > 15:
            overbought_score += min(15, (price_vs_sma50 - 15) / 3)

        # Euphoria bonus (0-10 points)
        overbought_score += euphoria["score"] * 10

        overbought_score = min(100, overbought_score)

        # --- OVERVALUATION SCORE (0-100, higher = more overvalued) ---
        market_cap = info.get("marketCap", 0)
        pe_ratio = info.get("trailingPE", 0) or 0
        forward_pe = info.get("forwardPE", 0) or 0
        ps_ratio = info.get("priceToSalesTrailing12Months", 0) or 0
        pb_ratio = info.get("priceToBook", 0) or 0
        peg_ratio = info.get("pegRatio", 0) or 0
        profit_margins = info.get("profitMargins", 0) or 0
        revenue_growth = info.get("revenueGrowth", 0) or 0
        earnings_growth = info.get("earningsGrowth", 0) or 0
        free_cashflow = info.get("freeCashflow", 0) or 0
        enterprise_to_revenue = info.get("enterpriseToRevenue", 0) or 0
        enterprise_to_ebitda = info.get("enterpriseToEbitda", 0) or 0

        overvaluation_score = 0

        # Extreme P/E (0-25 points)
        if pe_ratio > 60:
            overvaluation_score += min(25, (pe_ratio - 60) / 8)
        elif pe_ratio > 35:
            overvaluation_score += min(12, (pe_ratio - 35) / 5)

        # Forward PE higher than trailing = analysts expect earnings decline
        if forward_pe > 0 and pe_ratio > 0 and forward_pe > pe_ratio * 1.2:
            overvaluation_score += 15

        # P/S extreme (0-20 points)
        if ps_ratio > 20:
            overvaluation_score += min(20, (ps_ratio - 20) / 5)
        elif ps_ratio > 10:
            overvaluation_score += min(10, (ps_ratio - 10) / 3)

        # P/B extreme (0-15 points)
        if pb_ratio > 15:
            overvaluation_score += min(15, (pb_ratio - 15) / 5)
        elif pb_ratio > 8:
            overvaluation_score += min(8, (pb_ratio - 8) / 3)

        # PEG > 2 means you're overpaying for growth (0-10 points)
        if peg_ratio > 3:
            overvaluation_score += 10
        elif peg_ratio > 2:
            overvaluation_score += 5

        # Revenue growth decelerating while valuation high (0-15 points)
        if revenue_growth is not None and pe_ratio > 30:
            if revenue_growth < 0.05:
                overvaluation_score += 15  # barely growing but priced for growth
            elif revenue_growth < 0.15:
                overvaluation_score += 8

        overvaluation_score = min(100, overvaluation_score)

        # --- CORRECTION CATALYSTS (reasons it might come down) ---
        correction_signals = []
        correction_score = 0

        # Earnings date risk - high expectations could disappoint
        try:
            earnings_dates = stock.get_earnings_dates(limit=4)
            if earnings_dates is not None and len(earnings_dates) > 0:
                upcoming = earnings_dates.index[earnings_dates.index >= pd.Timestamp.now(tz=earnings_dates.index.tz)]
                if len(upcoming) > 0:
                    next_earnings = upcoming[-1]
                    days_to_earnings = (next_earnings.tz_localize(None) - pd.Timestamp.now()).days if hasattr(next_earnings, 'tz_localize') else 30
                    if 0 < days_to_earnings <= 45 and pe_ratio > 30:
                        correction_signals.append({
                            "type": "earnings_risk",
                            "description": f"Earnings in ~{days_to_earnings} days with elevated P/E ({pe_ratio:.0f}x) - high expectations to beat",
                            "impact": "high",
                        })
                        correction_score += 20
        except Exception:
            pass

        # Forward PE rising = analysts expect earnings decline
        if forward_pe > 0 and pe_ratio > 0 and forward_pe > pe_ratio * 1.2:
            correction_signals.append({
                "type": "earnings_deceleration",
                "description": f"Forward PE ({forward_pe:.1f}) > trailing ({pe_ratio:.1f}) - analysts expect earnings slowdown",
                "impact": "high",
            })
            correction_score += 20

        # Revenue growth decelerating
        if revenue_growth is not None and 0 < revenue_growth < 0.05 and pe_ratio > 25:
            correction_signals.append({
                "type": "growth_stall",
                "description": f"Revenue growth just {revenue_growth*100:.1f}% but P/E at {pe_ratio:.0f}x - growth premium at risk",
                "impact": "high",
            })
            correction_score += 15

        # Negative earnings growth with high valuation
        if earnings_growth and earnings_growth < -0.1 and pe_ratio > 20:
            correction_signals.append({
                "type": "earnings_decline",
                "description": f"Earnings declining {earnings_growth*100:.0f}% while valuation remains elevated",
                "impact": "high",
            })
            correction_score += 20

        # Margin compression
        if profit_margins and profit_margins < 0.05 and ps_ratio > 5:
            correction_signals.append({
                "type": "margin_pressure",
                "description": f"Thin margins ({profit_margins*100:.1f}%) with high P/S ({ps_ratio:.1f}x) - vulnerable to compression",
                "impact": "medium",
            })
            correction_score += 10

        # Analyst downgrades
        try:
            recommendations = stock.recommendations
            if recommendations is not None and len(recommendations) > 0:
                recent_recs = recommendations.tail(5)
                if "To Grade" in recent_recs.columns:
                    downgrades = recent_recs[recent_recs["To Grade"].str.contains("Sell|Underweight|Underperform|Reduce", case=False, na=False)]
                    if len(downgrades) > 0:
                        correction_signals.append({
                            "type": "analyst_downgrade",
                            "description": f"{len(downgrades)} recent analyst downgrades",
                            "impact": "medium",
                        })
                        correction_score += 15
                elif "strongBuy" in recent_recs.columns:
                    latest = recent_recs.iloc[-1]
                    buy_count = int(latest.get("strongBuy", 0) or 0) + int(latest.get("buy", 0) or 0)
                    sell_count = int(latest.get("strongSell", 0) or 0) + int(latest.get("sell", 0) or 0)
                    hold_count = int(latest.get("hold", 0) or 0)
                    total = buy_count + sell_count + hold_count
                    # Contrarian: if literally everyone says buy, it's crowded
                    if total > 5 and buy_count / total > 0.85:
                        correction_signals.append({
                            "type": "crowded_consensus",
                            "description": f"{buy_count}/{total} analysts say buy - contrarian red flag, no one left to upgrade",
                            "impact": "medium",
                        })
                        correction_score += 10
                    elif sell_count > buy_count:
                        correction_signals.append({
                            "type": "analyst_bearish",
                            "description": f"More sell ({sell_count}) than buy ({buy_count}) ratings",
                            "impact": "medium",
                        })
                        correction_score += 15
        except Exception:
            pass

        # Short interest building (smart money positioning)
        try:
            short_pct = info.get("shortPercentOfFloat", 0) or 0
            short_ratio = info.get("shortRatio", 0) or 0
            if short_pct > 0.05 and rise_from_low > 50:
                correction_signals.append({
                    "type": "short_interest",
                    "description": f"{short_pct*100:.1f}% short interest ({short_ratio:.1f} days to cover) despite price strength",
                    "impact": "medium",
                })
                correction_score += 10
        except Exception:
            pass

        # Insider selling
        try:
            insider_pct = info.get("heldPercentInsiders", 0) or 0
            if insider_pct < 0.02 and market_cap and market_cap > 1e9:
                correction_signals.append({
                    "type": "low_insider_ownership",
                    "description": f"Only {insider_pct*100:.1f}% insider ownership - limited skin in the game",
                    "impact": "low",
                })
                correction_score += 5
        except Exception:
            pass

        # Negative free cash flow with high valuation
        if free_cashflow and free_cashflow < 0 and market_cap and market_cap > 1e9:
            correction_signals.append({
                "type": "negative_fcf",
                "description": f"Negative free cash flow ({_format_market_cap(free_cashflow)}) - valuation not supported by cash generation",
                "impact": "high",
            })
            correction_score += 15

        correction_score = min(100, correction_score)

        # --- COMPOSITE CORRECTION RISK SCORE ---
        composite = (
            overbought_score * 0.30
            + overvaluation_score * 0.40
            + correction_score * 0.30
        )
        composite = max(0, min(100, composite))

        # Price history for chart
        recent_prices = hist["Close"].tail(60).tolist()
        recent_dates = [d.strftime("%Y-%m-%d") for d in hist.index[-60:]]

        current_ratio = info.get("currentRatio", 0) or 0
        div_yield = info.get("dividendYield", 0) or 0
        if div_yield > 1:
            div_yield = div_yield / 100

        return {
            "scan_type": "overvalued",
            "ticker": ticker,
            "name": info.get("shortName", ticker),
            "sector": info.get("sector", "Unknown"),
            "industry": info.get("industry", "Unknown"),
            "current_price": round(float(current_price), 2),
            "market_cap": market_cap,
            "market_cap_fmt": _format_market_cap(market_cap),

            # Scores
            "composite_score": round(composite, 1),
            "overbought_score": round(overbought_score, 1),
            "overvaluation_score": round(overvaluation_score, 1),
            "correction_score": round(correction_score, 1),

            # Technical
            "rsi_14": round(rsi_now, 1),
            "rise_from_low_pct": round(rise_from_low, 1),
            "distance_from_high_pct": round(distance_from_high, 1),
            "high_52w": round(float(high_52w), 2),
            "low_52w": round(float(low_52w), 2),
            "bb_position": round(bb_position, 3),
            "price_vs_sma50": round(price_vs_sma50, 1),
            "price_vs_sma200": round(price_vs_sma200, 1) if price_vs_sma200 is not None else None,
            "volume_spike": round(vol_spike, 2),
            "euphoria": euphoria,

            # Valuation
            "pe_ratio": round(pe_ratio, 1) if pe_ratio else None,
            "forward_pe": round(forward_pe, 1) if forward_pe else None,
            "ps_ratio": round(ps_ratio, 1) if ps_ratio else None,
            "pb_ratio": round(pb_ratio, 2) if pb_ratio else None,
            "peg_ratio": round(peg_ratio, 2) if peg_ratio else None,
            "ev_to_revenue": round(enterprise_to_revenue, 1) if enterprise_to_revenue else None,
            "ev_to_ebitda": round(enterprise_to_ebitda, 1) if enterprise_to_ebitda else None,
            "profit_margins": round(profit_margins * 100, 1) if profit_margins else None,
            "revenue_growth": round(revenue_growth * 100, 1) if revenue_growth else None,
            "earnings_growth": round(earnings_growth * 100, 1) if earnings_growth else None,
            "free_cashflow": free_cashflow,
            "free_cashflow_fmt": _format_market_cap(free_cashflow) if free_cashflow else "N/A",
            "current_ratio": round(current_ratio, 2) if current_ratio else None,
            "dividend_yield": round(div_yield * 100, 2) if div_yield else 0,

            # Correction signals
            "correction_signals": correction_signals,
            "signal_count": len(correction_signals),

            # Chart
            "price_history": recent_prices,
            "price_dates": recent_dates,
        }

    except Exception as e:
        traceback.print_exc()
        return None


def run_overvalued_scan(tickers: list[str] | None = None, max_workers: int = 8) -> list[dict]:
    """Scan universe for overvalued / correction candidates. Returns sorted list."""
    if tickers is None:
        tickers = SCAN_UNIVERSE

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(analyze_stock_overvalued, t): t for t in tickers}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                result = future.result()
                if result is not None:
                    results.append(result)
            except Exception as e:
                print(f"Error scanning {ticker}: {e}")

    results.sort(key=lambda x: x["composite_score"], reverse=True)
    return results


if __name__ == "__main__":
    print("Running cigar butt scan...")
    results = run_scan(tickers=["INTC", "PYPL", "PARA", "PFE", "NKE"])
    for r in results:
        print(f"\n{r['ticker']} ({r['name']}) - Score: {r['composite_score']}")
        print(f"  Oversold: {r['oversold_score']} | Risk: {r['structural_risk']} | Catalysts: {r['catalyst_score']}")
        print(f"  RSI: {r['rsi_14']} | Decline: {r['decline_from_high_pct']}% | P/B: {r['pb_ratio']}")
        for c in r['catalysts']:
            print(f"  -> [{c['type']}] {c['description']}")
