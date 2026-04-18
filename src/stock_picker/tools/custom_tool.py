from crewai.tools import tool
import yfinance as yf  # uv add yfinance


# Map user-friendly sector names to Yahoo Finance's official sector taxonomy
SECTOR_ALIASES = {
    "technology": ["Technology", "Communication Services"],
    "tech": ["Technology", "Communication Services"],
    "healthcare": ["Healthcare"],
    "health": ["Healthcare"],
    "financial": ["Financial Services"],
    "finance": ["Financial Services"],
    "energy": ["Energy"],
    "mining": ["Basic Materials"],
    "materials": ["Basic Materials"],
    "basicmaterials": ["Basic Materials"],
    "industrial": ["Industrials"],
    "industrials": ["Industrials"],
    "consumer": ["Consumer Cyclical", "Consumer Defensive"],
    "consumercyclical": ["Consumer Cyclical"],
    "consumerdefensive": ["Consumer Defensive"],
    "realestate": ["Real Estate"],
    "utilities": ["Utilities"],
}

# Sectors treated as "no filter" — skip the sector check
SECTOR_ANY = {"any", "all", "", None}


@tool
def get_stock_price(ticker: str) -> dict:
    """Fetch current price, currency, last 10 days closing prices, average volume,
    and price range for a Canadian stock ticker. Returns the full schema with
    null fields when the stock fails validation, so the agent cannot silently
    accept an error response."""

    def _error(msg: str) -> dict:
        """Return an error response with ALL fields explicitly null or empty,
        so the agent cannot fill in guesses."""
        return {
            "ticker": ticker,
            "error": msg,
            "current_price": None,
            "currency": None,
            "price_range_pct_10d": None,
            "avg_daily_volume": None,
            "last_10_days": []
        }

    if not (ticker.endswith(".TO") or ticker.endswith(".V")):
        return _error("Rejected — ticker must end in .TO or .V for Canadian stocks")

    stock = yf.Ticker(ticker)
    hist = stock.history(period="15d").tail(10)

    if hist.empty:
        return _error(
            "Rejected — no price history available "
            "(ticker may not exist, be halted, or be delisted)"
        )

    current_price = stock.info.get("currentPrice")
    currency = stock.info.get("currency")

    if currency != "CAD":
        return _error(f"Rejected — currency is {currency}, expected CAD")

    if current_price is None:
        return _error("Rejected — no current price available for this ticker")

    if current_price > 5.0:
        return _error(f"Rejected — price ${current_price} exceeds $5.00 limit")

    # Liquidity check — relaxed thresholds for TSX-V reality
    high = hist["Close"].max()
    low = hist["Close"].min()
    price_range_pct = ((high - low) / low * 100) if low > 0 else 0
    avg_volume = int(hist["Volume"].mean()) if "Volume" in hist else 0

    if price_range_pct < 1.0:
        return _error(
            f"Rejected — illiquid stock with only {price_range_pct:.2f}% "
            f"price movement over 10 days"
        )

    if avg_volume < 2000:
        return _error(
            f"Rejected — illiquid stock with average daily volume of "
            f"{avg_volume} (below 2,000)"
        )

    return {
        "ticker": ticker,
        "current_price": current_price,
        "currency": currency,
        "price_range_pct_10d": round(price_range_pct, 2),
        "avg_daily_volume": avg_volume,
        "last_10_days": [
            {"date": str(d.date()), "close": round(row["Close"], 2)}
            for d, row in hist.iterrows()
        ]
    }


@tool
def verify_ticker(ticker: str, expected_sector: str = None) -> dict:
    """Verify a ticker exists and optionally check its sector matches expected_sector.
    Pass 'any' or omit expected_sector to skip the sector check.
    Returns an error dict if the ticker is fake or the sector doesn't match."""

    def _error(msg: str, **extra) -> dict:
        base = {
            "ticker": ticker,
            "official_name": None,
            "sector": None,
            "industry": None,
            "error": msg,
        }
        base.update(extra)
        return base

    stock = yf.Ticker(ticker)
    info = stock.info

    official_name = info.get("longName")
    if not official_name:
        return _error("Ticker not found on Yahoo Finance")

    actual_sector = info.get("sector", "")
    industry = info.get("industry", "")

    # Skip sector gate if user didn't specify a real sector
    should_check_sector = (
        expected_sector is not None
        and expected_sector.lower() not in SECTOR_ANY
    )

    if should_check_sector:
        key = expected_sector.lower().replace(" ", "")
        allowed = SECTOR_ALIASES.get(key, [expected_sector])
        if actual_sector not in allowed:
            return _error(
                (
                    f"Rejected — Yahoo Finance reports sector '{actual_sector}' "
                    f"but expected '{expected_sector}' (allowed: {allowed})"
                ),
                official_name=official_name,
                sector=actual_sector,
                industry=industry,
            )

    return {
        "ticker": ticker,
        "official_name": official_name,
        "exchange": info.get("exchange"),
        "sector": actual_sector,
        "industry": industry,
        "business_summary": (info.get("longBusinessSummary") or "")[:500]
    }


@tool
def validate_news_url(url: str, ticker: str = None, company_name: str = None) -> dict:
    """Check a URL for signs that it's a real article about the ticker.
    Returns warnings for unreachable URLs but hard-rejects landing pages
    and pages that don't mention the company."""
    import requests
    from urllib.parse import urlparse

    path = urlparse(url).path.lower()

    # Hard reject landing pages / indexes
    is_landing_page = (
        path in ["", "/", "/markets", "/news", "/investing"]
        or path.endswith("/press-releases/")
        or path.endswith("/pressreleases/")
        or path.endswith("/news/")
        or path.endswith("/markets/")
        or path.endswith("/default.aspx")
        or ("search" in path and "?" in url)
    )
    if is_landing_page:
        return {
            "url": url,
            "valid": False,
            "error": "Rejected — URL is a landing page or index, not a specific article"
        }

    # Try to fetch content — many financial sites block bots, so treat
    # HTTP failures as warnings rather than rejections
    try:
        response = requests.get(
            url,
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0 (compatible)"}
        )
        if response.status_code != 200:
            return {
                "url": url,
                "valid": True,
                "warning": (
                    f"Could not verify content (HTTP {response.status_code}), "
                    f"but URL structure looks like a specific article."
                )
            }
        content = response.text.lower()
    except Exception:
        return {
            "url": url,
            "valid": True,
            "warning": (
                "Could not fetch URL (site may block bots), "
                "but URL structure looks like a specific article."
            )
        }

    # If we got content, check it actually mentions the company
    ticker_base = ticker.split(".")[0].lower() if ticker else ""
    name_parts = (
        [p for p in company_name.lower().split()[:2] if len(p) > 3]
        if company_name else []
    )

    mentions_ticker = ticker_base in content if ticker_base else False
    mentions_name = any(part in content for part in name_parts)

    if ticker_base and name_parts and not (mentions_ticker or mentions_name):
        return {
            "url": url,
            "valid": False,
            "error": f"Rejected — page fetched but does not mention {ticker} or {company_name}"
        }

    return {
        "url": url,
        "valid": True,
        "mentions_ticker": mentions_ticker,
        "mentions_name": mentions_name
    }