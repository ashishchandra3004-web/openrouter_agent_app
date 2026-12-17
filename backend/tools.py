"""Reusable tools that the LLM agent can invoke safely (local docs, web, and free domain APIs)."""

from __future__ import annotations

import ast
import ipaddress
import operator
import socket
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List
from urllib.parse import quote, urlparse

import httpx
from bs4 import BeautifulSoup

from backend.config_loader import PROJECT_ROOT

ALLOWED_KNOWLEDGE_SUFFIXES = {".md", ".yaml", ".yml"}
HTTP_HEADERS = {"User-Agent": "OpenRouterFreeAgent/0.1 (Python)"}
HTTP_TIMEOUT = 15.0

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent magnitude too large (max 1000).")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions without Python eval()."""
    if not expression or len(expression) > 200:
        return "Error: Expression must be between 1 and 200 characters."
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast_node(tree)
        return str(result)
    except Exception as exc:
        return f"Error calculating '{expression}': {exc}"


def _resolve_knowledge_dir(knowledge_dir: Path | None) -> Path:
    return (knowledge_dir or (PROJECT_ROOT / "knowledge")).resolve()


def list_knowledge_files(knowledge_dir: Path | None = None) -> str:
    """List reusable .md and .yaml files inside the knowledge directory."""
    root = _resolve_knowledge_dir(knowledge_dir)
    if not root.exists():
        return "No knowledge directory found."
    files = sorted(
        p.name
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_KNOWLEDGE_SUFFIXES
    )
    if not files:
        return "No .md or .yaml files found in knowledge directory."
    return "Available knowledge files:\n" + "\n".join(f"- {name}" for name in files)


def read_knowledge_file(filename: str, knowledge_dir: Path | None = None) -> str:
    """Read a reusable .md or .yaml file from the knowledge directory safely."""
    root = _resolve_knowledge_dir(knowledge_dir)
    target = (root / filename).resolve()

    if not target.is_relative_to(root):
        return "Error: Access denied outside the knowledge directory."
    if target.suffix.lower() not in ALLOWED_KNOWLEDGE_SUFFIXES:
        return "Error: Only .md, .yaml, and .yml files can be read."
    if not target.is_file():
        return f"Error: File '{filename}' was not found in knowledge directory."

    return target.read_text(encoding="utf-8")


def search_knowledge(query: str, knowledge_dir: Path | None = None, max_matches: int = 15) -> str:
    """Search across all .md and .yaml files in knowledge/ by keyword."""
    term = query.strip().lower()
    if not term:
        return "Error: Search query cannot be empty."
    root = _resolve_knowledge_dir(knowledge_dir)
    if not root.exists():
        return "No knowledge directory found."

    matches: List[str] = []
    for path in sorted(root.iterdir()):
        if not (path.is_file() and path.suffix.lower() in ALLOWED_KNOWLEDGE_SUFFIXES):
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if term in line.lower():
                matches.append(f"{path.name}:{line_no}: {line.strip()}")
                if len(matches) >= max_matches:
                    break
        if len(matches) >= max_matches:
            break

    if not matches:
        return f"No matches for '{query}' in knowledge files."
    return "Knowledge search matches:\n" + "\n".join(matches)


def web_search(
    query: str,
    max_results: int = 5,
    search_fn: Callable[[str, int], List[Dict[str, Any]]] | None = None,
) -> str:
    """Search the live web for free using DuckDuckGo (ddgs)."""
    clean_query = query.strip()
    if not clean_query:
        return "Error: Search query cannot be empty."
    limit = min(max(int(max_results), 1), 10)

    try:
        if search_fn is not None:
            results = search_fn(clean_query, limit)
        else:
            from ddgs import DDGS

            results = list(DDGS().text(clean_query, max_results=limit))
    except ImportError:
        return "Error: 'ddgs' package is not installed. Run: pip install ddgs"
    except Exception as exc:
        return f"Error running web search: {exc}"

    if not results:
        return f"No web search results found for '{clean_query}'."

    formatted = []
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "Untitled")
        href = item.get("href") or item.get("url") or ""
        body = item.get("body") or item.get("snippet") or ""
        formatted.append(f"{idx}. {title}\n   URL: {href}\n   Snippet: {body}")
    return "\n\n".join(formatted)


def _is_public_http_url(url: str) -> tuple[bool, str]:
    """Validate URL scheme and block localhost/private-network SSRF targets."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False, "Error: URL must start with http:// or https://."

    hostname = (parsed.hostname or "").lower()
    if hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or hostname.endswith(".local"):
        return False, "Error: Local/private hostnames are not allowed."

    try:
        ip_obj = ipaddress.ip_address(hostname)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
            return False, "Error: Private or reserved IP addresses are not allowed."
    except ValueError:
        try:
            resolved_ip = socket.gethostbyname(hostname)
            ip_obj = ipaddress.ip_address(resolved_ip)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
                return False, "Error: Host resolves to a private or reserved IP address."
        except OSError:
            pass

    return True, ""


def fetch_webpage(
    url: str,
    max_chars: int = 6000,
    get_fn: Callable[..., Any] = httpx.get,
    validate_host: bool = True,
) -> str:
    """Fetch a public webpage and extract clean readable text."""
    clean_url = url.strip()
    if validate_host:
        ok, err = _is_public_http_url(clean_url)
        if not ok:
            return err
    elif not clean_url.startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://."

    try:
        resp = get_fn(clean_url, headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT, follow_redirects=True)
        resp.raise_for_status()
    except Exception as exc:
        return f"Error fetching '{clean_url}': {exc}"

    content_type = resp.headers.get("content-type", "").lower()
    if "html" not in content_type and "xml" not in content_type:
        text = resp.text.strip()
        return text[:max_chars] + ("\n...[truncated]" if len(text) > max_chars else "")

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else ""
    lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
    body = "\n".join(lines)
    if len(body) > max_chars:
        body = body[:max_chars] + "\n...[truncated]"

    prefix = f"Title: {title}\nURL: {clean_url}\n\n" if title else f"URL: {clean_url}\n\n"
    return prefix + body


def search_wikipedia(query: str, get_fn: Callable[..., Any] = httpx.get) -> str:
    """Search Wikipedia and return a concise summary with source URL."""
    clean_query = query.strip()
    if not clean_query:
        return "Error: Wikipedia query cannot be empty."

    try:
        search_resp = get_fn(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": clean_query,
                "srlimit": 1,
                "format": "json",
            },
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT,
        )
        search_resp.raise_for_status()
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return f"No Wikipedia articles found for '{clean_query}'."

        title = hits[0]["title"]
        summary_resp = get_fn(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}",
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT,
        )
        summary_resp.raise_for_status()
        data = summary_resp.json()
    except Exception as exc:
        return f"Error querying Wikipedia: {exc}"

    page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
    extract = data.get("extract", "No summary available.")
    return f"Wikipedia: {data.get('title', title)}\nURL: {page_url}\n\n{extract}"


def search_arxiv(
    query: str,
    max_results: int = 3,
    get_fn: Callable[..., Any] = httpx.get,
) -> str:
    """Search arXiv research papers and return titles, authors, abstracts, and links."""
    clean_query = query.strip()
    if not clean_query:
        return "Error: arXiv query cannot be empty."
    limit = min(max(int(max_results), 1), 8)

    try:
        resp = get_fn(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"all:{clean_query}", "start": 0, "max_results": limit},
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except Exception as exc:
        return f"Error querying arXiv: {exc}"

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries = root.findall("atom:entry", ns)
    if not entries:
        return f"No arXiv papers found for '{clean_query}'."

    papers = []
    for idx, entry in enumerate(entries, start=1):
        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
        summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())[:400]
        published = (entry.findtext("atom:published", "", ns) or "")[:10]
        url = (entry.findtext("atom:id", "", ns) or "").strip()
        authors = ", ".join(
            a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)[:4]
        )
        papers.append(
            f"{idx}. {title} ({published})\n   Authors: {authors}\n   URL: {url}\n   Abstract: {summary}..."
        )
    return "\n\n".join(papers)


def get_weather(location: str, get_fn: Callable[..., Any] = httpx.get) -> str:
    """Get current weather and 3-day forecast for a city using Open-Meteo (free, no key)."""
    clean_loc = location.strip()
    if not clean_loc:
        return "Error: Location cannot be empty."

    try:
        geo_resp = get_fn(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": clean_loc, "count": 1, "format": "json"},
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT,
        )
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results", [])
        if not results:
            return f"Could not find location '{clean_loc}'."

        place = results[0]
        lat, lon = place["latitude"], place["longitude"]
        forecast_resp = get_fn(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": 3,
            },
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT,
        )
        forecast_resp.raise_for_status()
        wx = forecast_resp.json()
    except Exception as exc:
        return f"Error fetching weather: {exc}"

    cur = wx.get("current", {})
    daily = wx.get("daily", {})
    place_label = ", ".join(p for p in [place.get("name"), place.get("country")] if p)
    lines = [
        f"Weather for {place_label} (Source: https://open-meteo.com):",
        f"Current: {cur.get('temperature_2m')}°C (feels like {cur.get('apparent_temperature')}°C), "
        f"Humidity: {cur.get('relative_humidity_2m')}%, Wind: {cur.get('wind_speed_10m')} km/h",
    ]
    dates = daily.get("time", [])
    highs = daily.get("temperature_2m_max", [])
    lows = daily.get("temperature_2m_min", [])
    rain = daily.get("precipitation_probability_max", [])
    for d, hi, lo, pr in zip(dates, highs, lows, rain):
        lines.append(f"- {d}: {lo}°C to {hi}°C, max precip prob {pr}%")
    return "\n".join(lines)


def get_stock_info(ticker: str, ticker_factory: Callable[[str], Any] | None = None) -> str:
    """Fetch current market quote and basics for a stock ticker using yfinance."""
    symbol = ticker.strip().upper()
    if not symbol:
        return "Error: Ticker symbol cannot be empty."

    try:
        if ticker_factory is not None:
            tk = ticker_factory(symbol)
        else:
            import yfinance as yf

            tk = yf.Ticker(symbol)

        fast = tk.fast_info
        price = fast.get("lastPrice") if isinstance(fast, dict) else getattr(fast, "last_price", None)
        prev_close = fast.get("previousClose") if isinstance(fast, dict) else getattr(fast, "previous_close", None)
        currency = fast.get("currency") if isinstance(fast, dict) else getattr(fast, "currency", "")
        market_cap = fast.get("marketCap") if isinstance(fast, dict) else getattr(fast, "market_cap", None)
    except ImportError:
        return "Error: 'yfinance' package is not installed. Run: pip install yfinance"
    except Exception as exc:
        return f"Error fetching stock info for '{symbol}': {exc}"

    if price is None:
        return f"No price data found for ticker '{symbol}'."

    return (
        f"Stock: {symbol} (Source: https://finance.yahoo.com/quote/{symbol})\n"
        f"Last Price: {price:.2f} {currency or ''}\n"
        f"Previous Close: {prev_close}\n"
        f"Market Cap: {market_cap}"
    )


def search_github_repos(
    query: str,
    max_results: int = 5,
    get_fn: Callable[..., Any] = httpx.get,
) -> str:
    """Search public GitHub repositories for developer libraries and docs."""
    clean_query = query.strip()
    if not clean_query:
        return "Error: GitHub search query cannot be empty."
    limit = min(max(int(max_results), 1), 10)

    try:
        resp = get_fn(
            "https://api.github.com/search/repositories",
            params={"q": clean_query, "sort": "stars", "per_page": limit},
            headers={**HTTP_HEADERS, "Accept": "application/vnd.github+json"},
            timeout=HTTP_TIMEOUT,
        )
        resp.raise_for_status()
        items = resp.json().get("items", [])
    except Exception as exc:
        return f"Error querying GitHub: {exc}"

    if not items:
        return f"No GitHub repositories found for '{clean_query}'."

    lines = []
    for idx, repo in enumerate(items, start=1):
        lines.append(
            f"{idx}. {repo.get('full_name')} (★ {repo.get('stargazers_count', 0)}, {repo.get('language') or 'N/A'})\n"
            f"   URL: {repo.get('html_url')}\n"
            f"   Description: {repo.get('description') or 'No description'}"
        )
    return "\n\n".join(lines)


ALL_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "list_knowledge_files": {
        "type": "function",
        "function": {
            "name": "list_knowledge_files",
            "description": "List available reusable Markdown (.md) and YAML (.yaml) files in the local knowledge directory.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "read_knowledge_file": {
        "type": "function",
        "function": {
            "name": "read_knowledge_file",
            "description": "Read the contents of a local .md or .yaml file from the knowledge directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Name of the file in knowledge/, e.g. 'app_guide.md' or 'prompt_templates.yaml'.",
                    }
                },
                "required": ["filename"],
            },
        },
    },
    "search_knowledge": {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search across all local .md and .yaml knowledge files by keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keyword or phrase to search in local knowledge files."}
                },
                "required": ["query"],
            },
        },
    },
    "calculate": {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Safely evaluate a basic arithmetic expression (e.g. '(50 * 30) / 2').",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression using +, -, *, /, //, %, ** and numbers.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    "web_search": {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the live internet via DuckDuckGo for recent events, general topics, or multi-field questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query."},
                    "max_results": {"type": "integer", "description": "Number of results (1-10, default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    "fetch_webpage": {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": "Fetch a public http/https webpage URL and extract clean text when search snippets are insufficient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http:// or https:// URL to read."}
                },
                "required": ["url"],
            },
        },
    },
    "search_wikipedia": {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": "Look up encyclopedic or general reference facts on Wikipedia.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic or entity name to look up."}
                },
                "required": ["query"],
            },
        },
    },
    "search_arxiv": {
        "type": "function",
        "function": {
            "name": "search_arxiv",
            "description": "Search scientific and AI research papers on arXiv.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Research topic or paper keywords."},
                    "max_results": {"type": "integer", "description": "Number of papers (1-8, default 3)."},
                },
                "required": ["query"],
            },
        },
    },
    "get_weather": {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get live current weather and 3-day forecast for a city via Open-Meteo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name, e.g. 'Bengaluru' or 'London'."}
                },
                "required": ["location"],
            },
        },
    },
    "get_stock_info": {
        "type": "function",
        "function": {
            "name": "get_stock_info",
            "description": "Get latest stock price and market cap for a ticker symbol via Yahoo Finance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Ticker symbol, e.g. 'AAPL', 'NVDA', 'INFY.NS'."}
                },
                "required": ["ticker"],
            },
        },
    },
    "search_github_repos": {
        "type": "function",
        "function": {
            "name": "search_github_repos",
            "description": "Search public GitHub repositories for developer libraries, frameworks, and code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "GitHub search query."},
                    "max_results": {"type": "integer", "description": "Number of repos (1-10, default 5)."},
                },
                "required": ["query"],
            },
        },
    },
}


def get_enabled_tool_schemas(enabled_names: List[str]) -> List[Dict[str, Any]]:
    """Return OpenAI tool schemas for all enabled tools."""
    return [ALL_TOOL_SCHEMAS[name] for name in enabled_names if name in ALL_TOOL_SCHEMAS]


def execute_tool(
    name: str,
    arguments: Dict[str, Any],
    enabled_names: List[str],
    knowledge_dir: Path | None = None,
) -> str:
    """Execute an enabled tool by name with JSON arguments."""
    if name not in enabled_names:
        return f"Error: Tool '{name}' is not enabled."

    handlers: Dict[str, Callable[[], str]] = {
        "list_knowledge_files": lambda: list_knowledge_files(knowledge_dir=knowledge_dir),
        "read_knowledge_file": lambda: read_knowledge_file(
            filename=str(arguments.get("filename", "")),
            knowledge_dir=knowledge_dir,
        ),
        "search_knowledge": lambda: search_knowledge(
            query=str(arguments.get("query", "")),
            knowledge_dir=knowledge_dir,
        ),
        "calculate": lambda: calculate(expression=str(arguments.get("expression", ""))),
        "web_search": lambda: web_search(
            query=str(arguments.get("query", "")),
            max_results=int(arguments.get("max_results") or 5),
        ),
        "fetch_webpage": lambda: fetch_webpage(url=str(arguments.get("url", ""))),
        "search_wikipedia": lambda: search_wikipedia(query=str(arguments.get("query", ""))),
        "search_arxiv": lambda: search_arxiv(
            query=str(arguments.get("query", "")),
            max_results=int(arguments.get("max_results") or 3),
        ),
        "get_weather": lambda: get_weather(location=str(arguments.get("location", ""))),
        "get_stock_info": lambda: get_stock_info(ticker=str(arguments.get("ticker", ""))),
        "search_github_repos": lambda: search_github_repos(
            query=str(arguments.get("query", "")),
            max_results=int(arguments.get("max_results") or 5),
        ),
    }

    handler = handlers.get(name)
    return handler() if handler else f"Error: Unknown tool '{name}'."
