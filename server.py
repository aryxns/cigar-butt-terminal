"""
Cigar Butt Trading Terminal - FastAPI Server
"""

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scanner import run_scan, analyze_stock, run_overvalued_scan, analyze_stock_overvalued, get_chart_data, SCAN_UNIVERSE
from news_analyzer import get_full_analysis, get_full_analysis_overvalued

app = FastAPI(title="Cigar Butt Terminal")
executor = ThreadPoolExecutor(max_workers=4)

# Cache for scan results
_scan_cache = {"results": [], "timestamp": None}

# Watchlist persistence
WATCHLIST_FILE = Path(__file__).parent / "watchlist.json"
DEFAULT_WATCHLIST = [
    "INTC", "PYPL", "PFE", "NKE", "VFC", "SNAP",
    "ETSY", "PINS", "ZM", "DOCU", "TDOC", "PTON", "BAC", "C",
    "BMY", "GILD", "T", "VZ", "MMM", "BA", "DIS", "F", "GM",
    "BABA", "JD", "NIO", "COIN", "HOOD", "SOFI", "MRNA",
]


def _load_watchlist() -> list[str]:
    if WATCHLIST_FILE.exists():
        return json.loads(WATCHLIST_FILE.read_text())
    return list(DEFAULT_WATCHLIST)


def _save_watchlist(tickers: list[str]):
    WATCHLIST_FILE.write_text(json.dumps(tickers))


class TickerBody(BaseModel):
    ticker: str


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    html_path = Path(__file__).parent / "dashboard.html"
    return HTMLResponse(content=html_path.read_text())


@app.get("/api/scan")
async def scan_stocks(
    quick: bool = Query(False, description="Quick scan with fewer stocks"),
):
    """Run the cigar butt scanner on the full universe."""
    if quick:
        tickers = SCAN_UNIVERSE[:30]
    else:
        tickers = SCAN_UNIVERSE

    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(executor, run_scan, tickers)
    _scan_cache["results"] = results

    return {"count": len(results), "stocks": results}


@app.get("/api/analyze/{ticker}")
async def analyze_single(ticker: str):
    """Deep analysis of a single stock."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, analyze_stock, ticker.upper())
    if result is None:
        return JSONResponse(status_code=404, content={"error": f"Could not analyze {ticker}"})
    return result


@app.get("/api/chart/{ticker}")
async def get_chart(ticker: str):
    """Get enriched chart data with VWAPs and S/R levels."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, get_chart_data, ticker.upper())
    if result is None:
        return JSONResponse(status_code=404, content={"error": f"Could not get chart data for {ticker}"})
    return result


@app.get("/api/news/{ticker}")
async def get_news(ticker: str, company_name: str = ""):
    """Get news & sentiment analysis for a stock."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, get_full_analysis, ticker.upper(), company_name)
    return result


@app.get("/api/watchlist")
async def get_watchlist():
    """Scan the watchlist tickers."""
    tickers = _load_watchlist()
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(executor, run_scan, tickers)
    return {"count": len(results), "stocks": results}


@app.get("/api/watchlist/tickers")
async def get_watchlist_tickers():
    """Get the raw watchlist ticker list."""
    return {"tickers": _load_watchlist()}


@app.post("/api/watchlist/tickers")
async def add_watchlist_ticker(body: TickerBody):
    """Add a ticker to the watchlist."""
    ticker = body.ticker.upper().strip()
    tickers = _load_watchlist()
    if ticker not in tickers:
        tickers.append(ticker)
        _save_watchlist(tickers)
    return {"tickers": tickers}


@app.delete("/api/watchlist/tickers/{ticker}")
async def remove_watchlist_ticker(ticker: str):
    """Remove a ticker from the watchlist."""
    ticker = ticker.upper().strip()
    tickers = _load_watchlist()
    tickers = [t for t in tickers if t != ticker]
    _save_watchlist(tickers)
    return {"tickers": tickers}


# --- Overvalued / Correction scanner endpoints ---

@app.get("/api/overvalued/scan")
async def scan_overvalued(
    quick: bool = Query(False, description="Quick scan with fewer stocks"),
):
    """Scan for overvalued / correction candidates."""
    tickers = SCAN_UNIVERSE[:30] if quick else SCAN_UNIVERSE
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(executor, run_overvalued_scan, tickers)
    return {"count": len(results), "stocks": results}


@app.get("/api/overvalued/news/{ticker}")
async def get_news_overvalued(ticker: str, company_name: str = ""):
    """Get news & narrative analysis for an overvalued stock."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, get_full_analysis_overvalued, ticker.upper(), company_name)
    return result


@app.get("/api/overvalued/analyze/{ticker}")
async def analyze_single_overvalued(ticker: str):
    """Overvalued analysis of a single stock."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, analyze_stock_overvalued, ticker.upper())
    if result is None:
        return JSONResponse(status_code=404, content={"error": f"Could not analyze {ticker}"})
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8420)
