"""
News & Sentiment Analyzer for Cigar Butt Stocks

Fetches recent news and gauges whether a stock decline is:
- Structural (fundamental business deterioration)
- Temporary (overreaction, macro-driven, one-time event)

Also detects planned catalysts from news headlines.
"""

import feedparser
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
from datetime import datetime, timedelta
from urllib.parse import quote
import re
import json


# Keywords indicating structural decline (value trap signals)
STRUCTURAL_KEYWORDS = [
    "bankruptcy", "chapter 11", "delisting", "fraud", "sec investigation",
    "accounting irregularities", "restatement", "going concern",
    "secular decline", "obsolete", "disrupted", "market share loss",
    "downgrade to sell", "covenant breach", "debt default", "layoffs",
    "restructuring", "write-down", "impairment", "dividend cut",
    "dividend suspension", "ceo departure", "cfo resignation",
    "regulatory action", "patent expiration", "loss of contract",
]

# Keywords indicating temporary / reversible decline
TEMPORARY_KEYWORDS = [
    "beat expectations", "guidance raise", "upgrade", "buy rating",
    "insider buying", "share buyback", "repurchase", "dividend increase",
    "new product", "product launch", "partnership", "acquisition",
    "contract win", "fda approval", "breakthrough", "recovery",
    "turnaround", "restructuring complete", "cost cutting",
    "new ceo", "new management", "activist investor", "stake",
    "overreaction", "oversold", "undervalued", "deep value",
    "margin improvement", "efficiency", "demand recovery",
]

# Keywords for planned catalysts
CATALYST_KEYWORDS = {
    "earnings": ["earnings", "quarterly results", "revenue report", "guidance", "forecast"],
    "product_launch": ["launch", "new product", "unveil", "release", "rollout", "announce"],
    "management": ["new ceo", "new cfo", "hire", "appoint", "recruit", "executive"],
    "deal": ["acquisition", "merger", "partnership", "contract", "deal", "agreement"],
    "regulatory": ["fda", "approval", "clearance", "patent", "ruling", "regulation"],
    "financial": ["buyback", "repurchase", "dividend", "special dividend", "debt paydown"],
    "activist": ["activist", "stake", "board seat", "proxy", "campaign"],
}


def fetch_news_rss(ticker: str, company_name: str = "") -> list[dict]:
    """Fetch news from Google News RSS for a ticker."""
    articles = []

    search_terms = [ticker]
    if company_name:
        search_terms.append(company_name)

    for term in search_terms:
        try:
            url = f"https://news.google.com/rss/search?q={quote(term)}+stock&hl=en-US&gl=US&ceid=US:en"
            feed = feedparser.parse(url)

            for entry in feed.entries[:10]:
                pub_date = None
                if hasattr(entry, "published_parsed") and entry.published_parsed:
                    pub_date = datetime(*entry.published_parsed[:6]).strftime("%Y-%m-%d")

                articles.append({
                    "title": entry.title,
                    "link": entry.link,
                    "source": entry.get("source", {}).get("title", "Unknown") if hasattr(entry, "source") else "Unknown",
                    "date": pub_date or datetime.now().strftime("%Y-%m-%d"),
                    "ticker": ticker,
                })
        except Exception as e:
            print(f"RSS fetch error for {term}: {e}")

    # Deduplicate by title
    seen = set()
    unique = []
    for a in articles:
        key = a["title"].lower()[:60]
        if key not in seen:
            seen.add(key)
            unique.append(a)

    return unique[:15]


def analyze_sentiment(text: str) -> dict:
    """Analyze sentiment of a text using TextBlob."""
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity      # -1 to 1
    subjectivity = blob.sentiment.subjectivity  # 0 to 1

    if polarity > 0.1:
        label = "positive"
    elif polarity < -0.1:
        label = "negative"
    else:
        label = "neutral"

    return {
        "polarity": round(polarity, 3),
        "subjectivity": round(subjectivity, 3),
        "label": label,
    }


def classify_decline(articles: list[dict]) -> dict:
    """
    Classify whether the stock decline is structural or temporary
    based on news analysis.
    """
    structural_signals = 0
    temporary_signals = 0
    structural_matches = []
    temporary_matches = []

    for article in articles:
        title_lower = article["title"].lower()

        for kw in STRUCTURAL_KEYWORDS:
            if kw in title_lower:
                structural_signals += 1
                structural_matches.append({"keyword": kw, "headline": article["title"]})
                break

        for kw in TEMPORARY_KEYWORDS:
            if kw in title_lower:
                temporary_signals += 1
                temporary_matches.append({"keyword": kw, "headline": article["title"]})
                break

    total = structural_signals + temporary_signals
    if total == 0:
        classification = "uncertain"
        confidence = 0
    elif structural_signals > temporary_signals * 1.5:
        classification = "structural"
        confidence = min(structural_signals / (total + 1), 1.0)
    elif temporary_signals > structural_signals * 1.5:
        classification = "temporary"
        confidence = min(temporary_signals / (total + 1), 1.0)
    else:
        classification = "mixed"
        confidence = 0.3

    return {
        "classification": classification,
        "confidence": round(confidence, 2),
        "structural_signals": structural_signals,
        "temporary_signals": temporary_signals,
        "structural_matches": structural_matches[:5],
        "temporary_matches": temporary_matches[:5],
    }


def detect_catalysts_from_news(articles: list[dict]) -> list[dict]:
    """Detect planned catalyst events from news headlines."""
    catalysts = []
    seen_types = set()

    for article in articles:
        title_lower = article["title"].lower()

        for cat_type, keywords in CATALYST_KEYWORDS.items():
            if cat_type in seen_types:
                continue
            for kw in keywords:
                if kw in title_lower:
                    sentiment = analyze_sentiment(article["title"])
                    catalysts.append({
                        "type": cat_type,
                        "headline": article["title"],
                        "source": article.get("source", "Unknown"),
                        "date": article.get("date", ""),
                        "sentiment": sentiment["label"],
                        "polarity": sentiment["polarity"],
                        "planned": cat_type in ("earnings", "product_launch", "regulatory", "financial"),
                    })
                    seen_types.add(cat_type)
                    break

    return catalysts


def get_full_analysis(ticker: str, company_name: str = "") -> dict:
    """Complete news & sentiment analysis for a stock."""
    articles = fetch_news_rss(ticker, company_name)

    # Sentiment across all articles
    sentiments = [analyze_sentiment(a["title"]) for a in articles]
    avg_polarity = sum(s["polarity"] for s in sentiments) / len(sentiments) if sentiments else 0
    positive_count = sum(1 for s in sentiments if s["label"] == "positive")
    negative_count = sum(1 for s in sentiments if s["label"] == "negative")
    neutral_count = sum(1 for s in sentiments if s["label"] == "neutral")

    # Classify decline
    decline_analysis = classify_decline(articles)

    # Detect catalysts
    news_catalysts = detect_catalysts_from_news(articles)

    # Annotate articles with sentiment
    for i, article in enumerate(articles):
        if i < len(sentiments):
            article["sentiment"] = sentiments[i]

    return {
        "ticker": ticker,
        "article_count": len(articles),
        "articles": articles[:10],  # top 10
        "overall_sentiment": {
            "avg_polarity": round(avg_polarity, 3),
            "label": "positive" if avg_polarity > 0.05 else ("negative" if avg_polarity < -0.05 else "neutral"),
            "positive_pct": round(positive_count / len(sentiments) * 100, 1) if sentiments else 0,
            "negative_pct": round(negative_count / len(sentiments) * 100, 1) if sentiments else 0,
            "neutral_pct": round(neutral_count / len(sentiments) * 100, 1) if sentiments else 0,
        },
        "decline_classification": decline_analysis,
        "news_catalysts": news_catalysts,
        "has_planned_catalyst": any(c["planned"] for c in news_catalysts),
        "pump_incentive_score": _compute_pump_incentive(decline_analysis, avg_polarity, news_catalysts),
    }


def _compute_pump_incentive(decline: dict, avg_polarity: float, catalysts: list) -> float:
    """
    Score (0-100) for how likely the market is incentivized to pump the stock back up.
    Higher = more incentive/likelihood of recovery.
    """
    score = 50  # base

    # If decline is temporary, people want to buy the dip
    if decline["classification"] == "temporary":
        score += 20
    elif decline["classification"] == "structural":
        score -= 25
    elif decline["classification"] == "mixed":
        score += 5

    # Positive sentiment = people are already talking about recovery
    if avg_polarity > 0.1:
        score += 15
    elif avg_polarity > 0:
        score += 5
    elif avg_polarity < -0.1:
        score -= 10

    # Planned catalysts = something to bet on
    planned = [c for c in catalysts if c.get("planned")]
    score += min(len(planned) * 10, 20)

    # Activist involvement = strong pump incentive
    if any(c["type"] == "activist" for c in catalysts):
        score += 15

    return max(0, min(100, score))


# =====================================================================
# OVERVALUED MODE: Bullish narrative & fragility analysis
# =====================================================================

# Signs of bullishness people are pushing
BULLISH_NARRATIVE_KEYWORDS = [
    "price target raised", "price target", "upgrade", "buy rating", "outperform",
    "strong buy", "overweight", "bull case", "upside", "breakout",
    "momentum", "all-time high", "record high", "beat expectations",
    "blowout quarter", "growth story", "ai play", "ai revolution",
    "market leader", "dominant", "moat", "secular growth",
    "best in class", "conviction buy", "top pick", "must own",
    "accelerating growth", "expanding margins", "share gains",
    "institutional buying", "fund favorite", "hedge fund",
]

# Signs the bullish narrative is cracking
BEARISH_CRACK_KEYWORDS = [
    "overvalued", "bubble", "frothy", "expensive", "stretched",
    "downgrade", "sell rating", "underperform", "reduce",
    "price target cut", "lowered price target", "miss expectations",
    "disappointing", "slowing growth", "deceleration", "peak",
    "insider selling", "ceo sold", "executive sold", "dilution",
    "secondary offering", "share sale", "margin pressure",
    "competition", "losing share", "disruption risk",
    "regulatory risk", "antitrust", "investigation",
    "short seller", "short report", "bearish", "red flag",
    "valuation concern", "unsustainable", "correction",
    "pullback", "overbought", "exhaustion", "distribution",
]


def analyze_narrative(articles: list[dict]) -> dict:
    """
    Analyze the bullish/bearish narrative balance from news.
    Returns narrative strength, fragility, and matched signals.
    """
    bullish_signals = []
    bearish_signals = []

    for article in articles:
        title_lower = article["title"].lower()

        for kw in BULLISH_NARRATIVE_KEYWORDS:
            if kw in title_lower:
                bullish_signals.append({
                    "keyword": kw,
                    "headline": article["title"],
                    "source": article.get("source", "Unknown"),
                    "date": article.get("date", ""),
                })
                break

        for kw in BEARISH_CRACK_KEYWORDS:
            if kw in title_lower:
                bearish_signals.append({
                    "keyword": kw,
                    "headline": article["title"],
                    "source": article.get("source", "Unknown"),
                    "date": article.get("date", ""),
                })
                break

    bull_count = len(bullish_signals)
    bear_count = len(bearish_signals)
    total = bull_count + bear_count

    # Narrative strength: how loud is the bullish case?
    if total == 0:
        narrative_strength = 50
    else:
        narrative_strength = round(bull_count / total * 100)

    # Fragility: high bullishness + some cracks = fragile
    # Pure bullish with zero cracks = less fragile (but potentially complacent)
    if bull_count > 0 and bear_count > 0:
        # Cracks appearing in a bullish narrative = fragile
        crack_ratio = bear_count / (bull_count + bear_count)
        fragility = round(min(100, crack_ratio * 200 + 20))
    elif bull_count > 3 and bear_count == 0:
        # Unanimous bullishness = contrarian fragility (complacent)
        fragility = round(min(60, bull_count * 8))
    elif bear_count > bull_count:
        # Narrative already broken
        fragility = 85
    else:
        fragility = 30

    # Tipping point assessment
    if bear_count >= bull_count and bear_count > 2:
        tipping = "cracking"
        tipping_detail = "Bearish signals now match or exceed bullish — narrative is breaking down"
    elif bear_count > 0 and bull_count > bear_count * 2:
        tipping = "early_cracks"
        tipping_detail = "Mostly bullish but cracks appearing — one bad catalyst could accelerate selling"
    elif bull_count > 4 and bear_count == 0:
        tipping = "complacent"
        tipping_detail = "Unanimously bullish — maximum complacency, vulnerable to any negative surprise"
    elif bull_count > 0 and bear_count == 0:
        tipping = "intact"
        tipping_detail = "Bullish narrative intact, no bearish signals yet in news"
    elif bear_count > 0 and bull_count == 0:
        tipping = "collapsed"
        tipping_detail = "No bullish narrative remaining — only bearish signals"
    else:
        tipping = "quiet"
        tipping_detail = "Little narrative signal in either direction"

    return {
        "narrative_strength": narrative_strength,
        "fragility": fragility,
        "tipping_point": tipping,
        "tipping_detail": tipping_detail,
        "bullish_count": bull_count,
        "bearish_count": bear_count,
        "bullish_signals": bullish_signals[:5],
        "bearish_signals": bearish_signals[:5],
    }


def get_full_analysis_overvalued(ticker: str, company_name: str = "") -> dict:
    """News & sentiment analysis tailored for overvalued stocks."""
    articles = fetch_news_rss(ticker, company_name)

    # Sentiment
    sentiments = [analyze_sentiment(a["title"]) for a in articles]
    avg_polarity = sum(s["polarity"] for s in sentiments) / len(sentiments) if sentiments else 0
    positive_count = sum(1 for s in sentiments if s["label"] == "positive")
    negative_count = sum(1 for s in sentiments if s["label"] == "negative")
    neutral_count = sum(1 for s in sentiments if s["label"] == "neutral")

    # Narrative analysis (replaces decline classification)
    narrative = analyze_narrative(articles)

    # Detect catalysts (still useful — shows what's sustaining the bull case)
    news_catalysts = detect_catalysts_from_news(articles)

    # Annotate articles
    for i, article in enumerate(articles):
        if i < len(sentiments):
            article["sentiment"] = sentiments[i]

    return {
        "ticker": ticker,
        "article_count": len(articles),
        "articles": articles[:10],
        "overall_sentiment": {
            "avg_polarity": round(avg_polarity, 3),
            "label": "positive" if avg_polarity > 0.05 else ("negative" if avg_polarity < -0.05 else "neutral"),
            "positive_pct": round(positive_count / len(sentiments) * 100, 1) if sentiments else 0,
            "negative_pct": round(negative_count / len(sentiments) * 100, 1) if sentiments else 0,
            "neutral_pct": round(neutral_count / len(sentiments) * 100, 1) if sentiments else 0,
        },
        "narrative": narrative,
        "news_catalysts": news_catalysts,
    }


if __name__ == "__main__":
    result = get_full_analysis("INTC", "Intel")
    print(json.dumps(result, indent=2, default=str))
