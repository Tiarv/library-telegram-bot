"""
/ask: a free-form book request answered by an LLM that searches the catalog.

Any OpenAI-compatible chat-completions endpoint with tool calling works
(OpenAI, OpenRouter, ...). The model gets three tools:

  search_catalog(queries)  the bot's own keyword search, many queries per call
  fetch_page(url)          a public web page as plain text (no private networks)
  finish(...)              its answer, the chosen catalog records, external links

The model can only pick records it was shown, and an external link only
if it opened that exact URL with fetch_page: nothing it invents reaches
the user as a book or a link. The free-form answer is held to the same
rule: URLs it did not open are stripped from it.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import socket
import zlib
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Awaitable, Callable, NamedTuple
from urllib.parse import urljoin, urlsplit

import httpx

from i18n import t

logger = logging.getLogger(__name__)

RESULTS_PER_QUERY = 25  # records shown to the model per catalog query
MAX_QUERIES_PER_CALL = 8
# Every edition of every recommended book, but not hundreds of messages.
MAX_PICKS = 200
MAX_EXTERNAL = 5
PAGE_MAX_BYTES = 1024 * 1024
PAGE_MAX_CHARS = 8000
PAGE_MAX_REDIRECTS = 3
PAGE_TIMEOUT_SECONDS = 15
LLM_MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # one endpoint reply, decoded
MAX_TOOL_CALLS_PER_TURN = 16  # the rest of a turn's calls are answered with an error

SYSTEM_PROMPT = """\
You help a user find books in a home library catalog: mostly Russian-language \
books from Flibusta and Lib.rus.ec, with many translations and some originals.

Tools:
- search_catalog(queries): each query is space-separated words that must ALL \
occur in a catalog record (case-insensitive substrings of author, title, series, \
genre code, file type). A word prefixed with '-' must NOT occur. Names are \
stored as in the catalog, usually in Russian, e.g. "Стругацкий,Аркадий". Prefer \
word stems ("стругацк") to catch inflections. Words shorter than 3 letters make \
the search slow. Send all your guesses (author spellings, titles, series) in \
one call.
- fetch_page(url): read a public web page as text, e.g. a Wikipedia or Fantlab \
article, to learn what a book is about or what an author wrote.
- finish(answer, record_ids, external): call exactly once, at the end.

Turn vague requests into concrete author and title searches using what you \
know about books. Recommend only records you found with search_catalog, best \
first.

The catalog often holds several editions of one book: translations, the \
original, other files. For every book you recommend, put all of its editions \
you found into record_ids, next to each other. Unless the user asked for \
particular languages, always include its Russian and its English editions.

Author names are stored in Russian even for English editions: the English \
"Solaris" is listed under "Лем,Станислав". Latin author names match only \
authors never published in Russian, so "lem solaris" or "weir martian" find \
nothing. Before you call finish, run for every book you will recommend both \
queries "<Russian surname> <Russian title word>" and "<Russian surname> \
<English title word>", with one or two distinctive title words; for \
example (these show the format, they are not recommendations): "уир \
марсиан" and "уир martian", "кристи экройд" and "кристи ackroyd". \
Russian spellings of foreign names vary: if a surname finds little, try the \
other spellings (Герберт and Херберт, Уир and Вейр) or the title alone. There is \
no field syntax (lang:en does not work); the lang column of the results \
gives each edition's language. If the user asked for particular languages, \
include only editions in those. A line ending in "| withdrawn" is a book its \
library took off its website (often on a copyright complaint); the file is \
here, so offer it like any other edition.

In finish.answer, reply briefly in the user's language and say why you \
picked these books; if nothing fitting was found, say so. Write it as plain \
text without Markdown (no **, # or links in brackets): it is shown as is. \
A URL in it stays only if you opened that exact URL with fetch_page, so \
put links in external. external may list \
legally free copies only if you opened that exact URL with fetch_page.\
"""

# Added to the instructions when the endpoint's hosted web search is on.
WEB_SEARCH_PROMPT = """

You can also search the web (web_search). Use it to learn what a book is \
about when you do not know it, to identify a book from a vague description, \
and to find legally free copies (public domain, or released free by the \
author or publisher). external may also list URLs from your web search \
results. The catalog stays your only source of records: search it for \
every book you find on the web.\
"""

# Added to the instructions when the model gets the external-archive search
# (bot.conf [annas]). The archive is deliberately not named: the system
# prompt is sent to the LLM endpoint, and it is not the endpoint's business
# which sources the user pulls books from.
ARCHIVE_PROMPT = """
- search_archive(queries): the same word search over a large external \
book archive with far wider coverage than the catalog. The catalog stays \
the first choice: search it first, and query the archive only for a book \
or edition the catalog clearly lacks. A file found in the archive is \
fetched in the background after your answer — slowly, and only if a peer \
still shares it — so say that in the answer, and put the ids of the \
archive results you recommend (their lines end with "external archive") \
into finish.archive_ids, never into record_ids. A result shown as "no \
seeds" is close to unfetchable — recommend seeded results first. Each \
pick starts a separate slow transfer: recommend only what the user \
actually asked for.\
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_catalog",
            "description": "Keyword search in the library catalog. Result lines: "
                           "id | author | title | series | genre | lang | ext.",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Each query: words that must all occur; '-word' excludes.",
                    }
                },
                "required": ["queries"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Read a public web page as plain text (truncated).",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Give the final answer and end the search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "record_ids": {"type": "array", "items": {"type": "integer"}},
                    "external": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "url": {"type": "string"},
                            },
                            "required": ["title", "url"],
                        },
                    },
                    "archive_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Ids of external archive results to fetch "
                                       "in the background, never instead of record_ids.",
                    },
                },
                "required": ["answer", "record_ids"],
            },
        },
    },
]

# The external-archive search (see ARCHIVE_PROMPT): same query shape as
# search_catalog, offered to the model only when bot.py passes the callable.
ARCHIVE_TOOL = {
    "type": "function",
    "function": {
        "name": "search_archive",
        "description": "Keyword search in a large external book archive "
                       "beyond this library. Result lines: "
                       "id | author | title | year | lang | format | external archive.",
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Each query: words that must all occur; '-word' excludes.",
                }
            },
            "required": ["queries"],
        },
    },
}

# How many archive records one answer may queue for a background fetch.
MAX_ARCHIVE_PICKS = 5


@dataclass
class Config:
    base_url: str
    api_key: str
    model: str
    max_steps: int = 8
    timeout_seconds: float = 180.0
    # Sent only when set: OpenAI's gpt-5.6 models take tools in chat
    # completions only with reasoning_effort "none".
    reasoning_effort: str = ""
    api: str = "chat"  # or "responses" (OpenAI's /responses)
    # OpenAI's hosted web search tool; needs api = "responses".
    web_search: bool = False
    # $ per 1M tokens (input, cached input, output) and optionally per 1000
    # web searches, for the cost in the log.
    prices: tuple[float, ...] | None = None


@dataclass
class Usage:
    calls: int = 0
    input: int = 0  # cached tokens included
    cached: int = 0
    output: int = 0  # reasoning tokens included
    web_searches: int = 0  # billed per call, on top of tokens

    def add(self, turn: "Turn") -> None:
        self.calls += 1
        self.input += turn.used[0] or 0
        self.cached += turn.used[1] or 0
        self.output += turn.used[2] or 0
        self.web_searches += len(turn.web_queries)

    def cost(self, prices: tuple[float, ...]) -> float:
        p_input, p_cached, p_output = prices[:3]
        per_1k_searches = prices[3] if len(prices) > 3 else 0.0
        # An endpoint can report more cached than input tokens: no negative costs.
        return (max(0, self.input - self.cached) * p_input + self.cached * p_cached
                + self.output * p_output) / 1e6 + self.web_searches * per_1k_searches / 1000


@dataclass
class Result:
    answer: str
    records: list[dict] = field(default_factory=list)
    external: list[tuple[str, str]] = field(default_factory=list)  # (title, url)
    dropped: int = 0  # picks left out of `records` by MAX_PICKS
    # External-archive picks queued for a background fetch (bot.py delivers
    # them whenever they arrive); capped by MAX_ARCHIVE_PICKS.
    annas: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class LLMError(Exception):
    """The endpoint failed or answered something unusable."""


# Telegram turns http(s)://, tg:// and www. URLs in plain text into live
# links, so the free-form answer needs the same provenance rule as
# `external`: without it, a poisoned catalog field or fetched page could
# phish through the answer even though `external` is checked.
_URL_RE = re.compile(r"(?<![\w@])(?:https?://|tg://|www\.)\S+", re.IGNORECASE)
_URL_TRAILING = ".,;:!?)\"'…»"  # sentence punctuation \S+ swallows with the URL


def _verified_text(text: str, fetched: set[str]) -> str:
    """`text` with every URL removed that the model did not actually open."""
    def keep(match: re.Match) -> str:
        url = match.group(0)
        body = url.rstrip(_URL_TRAILING)
        return url if body in fetched else url[len(body):]  # keep sentence punctuation
    return _URL_RE.sub(keep, text)


# --- fetch_page ---

class PageRefused(Exception):
    pass


async def _resolve(host: str) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


async def _public_target(
    url: str,
) -> tuple[httpx.URL, list[ipaddress.IPv4Address | ipaddress.IPv6Address]]:
    """Resolve one HTTP hop and return only addresses safe to connect to."""
    try:
        target = httpx.URL(url)
    except httpx.InvalidURL:
        raise PageRefused("only http and https URLs") from None
    if target.scheme not in ("http", "https") or not target.host:
        raise PageRefused("only http and https URLs")
    try:
        resolved = await _resolve(target.host)
    except OSError:
        raise PageRefused("host not found") from None
    addresses = []
    for raw_address in resolved:
        try:
            address = ipaddress.ip_address(raw_address.split("%", 1)[0])
        except ValueError:
            raise PageRefused("host not found") from None
        if not address.is_global:
            raise PageRefused("not a public address")
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise PageRefused("host not found")
    return target, addresses


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "template", "svg", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag == "body":  # </head> may be left out: the body ends any skipping
            self.skipping = 0
        if tag in self.SKIP:
            self.skipping += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skipping:
            self.skipping -= 1

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)


def html_to_text(markup: str) -> str:
    parser = _TextExtractor()
    parser.feed(markup)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


def _new_page_client() -> httpx.AsyncClient:
    """A direct client: proxies could resolve or reroute the checked target."""
    return httpx.AsyncClient(trust_env=False)


async def fetch_page(url: str) -> tuple[str, str]:
    """Return (final_url, text). Raises PageRefused or httpx errors."""
    for _ in range(PAGE_MAX_REDIRECTS + 1):
        target, addresses = await _public_target(url)  # every redirect hop
        redirect_url = None
        # A client per hop prevents a connection pinned for one hostname from
        # being pooled for another hostname that resolves to the same address.
        async with _new_page_client() as client:
            for index, address in enumerate(addresses):
                # The request URL controls the socket destination. Host and SNI
                # retain the name whose DNS answer and certificate were checked.
                request_url = target.copy_with(host=str(address))
                extensions = (
                    {"sni_hostname": target.raw_host} if target.scheme == "https" else None
                )
                try:
                    async with client.stream(
                        "GET",
                        request_url,
                        headers=[(b"Host", target.netloc), (b"accept-encoding", b"gzip")],
                        timeout=PAGE_TIMEOUT_SECONDS,
                        follow_redirects=False,
                        extensions=extensions,
                    ) as response:
                        if response.is_redirect:
                            redirect_url = urljoin(url, response.headers.get("location", ""))
                            break
                        response.raise_for_status()
                        ctype = response.headers.get("content-type", "").lower()
                        if not ctype.startswith(("text/html", "text/plain", "application/xhtml")):
                            raise PageRefused(f"not a text page ({ctype or 'no content type'})")
                        encoding = response.headers.get("content-encoding", "").strip().lower()
                        # Not aiter_bytes(): its decoded chunk is bounded only by
                        # what the server's compressed stream expands to, so a
                        # gzip bomb arrived as one oversized chunk, past the cap.
                        # Inflate here instead: zlib's max_length caps each piece
                        # at the remaining allowance (the unconsumed rest waits
                        # in unconsumed_tail, dropped once the cap is reached),
                        # and the wire cap stops a stream that pads after its
                        # end. gzip is the only encoding we advertise; anything
                        # else a server sends is refused, not decoded.
                        if encoding in ("gzip", "x-gzip"):
                            inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        elif encoding not in ("", "identity"):
                            raise PageRefused(f"unsupported content encoding ({encoding})")
                        else:
                            inflate = None
                        body = b""
                        wire = 0
                        async for chunk in response.aiter_raw():
                            wire += len(chunk)
                            body += (chunk if inflate is None else
                                     inflate.decompress(chunk, PAGE_MAX_BYTES - len(body)))
                            # Breaking here also keeps the next max_length ≥ 1
                            # (0 would mean unlimited to zlib).
                            if len(body) >= PAGE_MAX_BYTES or wire >= PAGE_MAX_BYTES:
                                break
                        text = body[:PAGE_MAX_BYTES].decode(response.encoding or "utf-8", "replace")
                        if "html" in ctype:
                            # ~0.2 s for 1 MB: off the event loop that serves every user.
                            text = await asyncio.to_thread(html_to_text, text)
                        return url, text[:PAGE_MAX_CHARS]
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    if index == len(addresses) - 1:
                        raise
        if redirect_url is not None:
            url = redirect_url
            continue
    raise PageRefused("too many redirects")


# --- the loop ---

def rank_for_query(query: str, records: list[dict]) -> list[dict]:
    """
    Records whose titles hold more of the query's words first, shorter titles
    first among equals: only the first RESULTS_PER_QUERY reach the model, and
    in catalog order a prolific namesake ("Херберт,Брайан" before
    "Херберт,Фрэнк") can push the book itself ("Дюна") out of them.
    """
    words = [w for w in query.casefold().split() if not w.startswith("-")]

    def key(rec: dict) -> tuple[int, int]:
        title = (rec.get("title") or "").casefold()
        return (-sum(w in title for w in words), len(title))

    return sorted(records, key=key)


def describe_record(record_id: int, rec: dict) -> str:
    """One line per record for the model: id | author | title | series |
    genre | lang | ext. Fields 2, 4, 5 are GENRE, SERIES, SERNO in every
    known INPX layout."""
    fields = rec.get("fields") or []

    def field_at(i: int) -> str:
        return fields[i].strip().rstrip(":") if len(fields) > i else ""

    series = field_at(3)
    if series and field_at(4) not in ("", "0"):
        series += f" #{field_at(4)}"
    columns = [rec.get("author", "").rstrip(":"), rec.get("title", ""), series,
               field_at(1), rec.get("lang", ""), rec.get("ext", "")]
    if rec.get("withdrawn"):
        columns.append("withdrawn")
    return f"{record_id} | " + " | ".join(columns)


def describe_archive_record(record_id: int, hit: dict) -> str:
    """One line per external-archive hit, deliberately not naming the
    archive (see ARCHIVE_PROMPT)."""
    columns = [hit.get("author", ""), hit.get("title", ""),
               hit.get("year", ""), hit.get("lang", ""), hit.get("ext", "")]
    seeds = hit.get("seeds")
    if seeds is not None:
        columns.append("no seeds" if seeds == 0 else f"{seeds} seeds")
    return (f"{record_id} | " + " | ".join(c[:120] for c in columns)
            + " | external archive")


async def _post(client: httpx.AsyncClient, cfg: Config, path: str, body: dict) -> dict:
    content = bytearray()
    try:
        async with client.stream(
            "POST",
            cfg.base_url.rstrip("/") + path,
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            json=body,
            timeout=cfg.timeout_seconds,
        ) as response:
            # Streamed: a buffered read would take whatever size the endpoint sends.
            async for chunk in response.aiter_bytes():
                content += chunk
                if len(content) > LLM_MAX_RESPONSE_BYTES:
                    logger.warning("LLM endpoint answer is over %d bytes", LLM_MAX_RESPONSE_BYTES)
                    raise LLMError(t("llm_bad_answer"))
    except httpx.HTTPError as e:
        raise LLMError(t("llm_no_connection", name=type(e).__name__)) from e
    if response.status_code != 200:
        logger.warning("LLM endpoint answered %s: %s", response.status_code,
                       content[:500].decode("utf-8", "replace"))
        raise LLMError(t("llm_http_error", status=response.status_code))
    try:
        data = json.loads(content)
    except ValueError as e:
        raise LLMError(t("llm_bad_answer")) from e
    if not isinstance(data, dict):
        raise LLMError(t("llm_bad_answer"))
    return data


class Turn(NamedTuple):
    """One model reply."""

    text: str
    calls: list[tuple]  # (call_id, tool name, JSON arguments)
    used: tuple[int, int, int]  # input, cached input, output tokens
    web_queries: tuple[str, ...] = ()  # one per hosted web search it ran
    web_urls: tuple[str, ...] = ()  # pages those searches returned or cited


class _ChatCompletions:
    """The conversation as /chat/completions keeps it: resent whole every turn."""

    def __init__(self, cfg: Config, request: str, tools: list, instructions: str):
        self.cfg = cfg
        self.tools = tools
        self.messages: list = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": request},
        ]

    async def ask(self, client: httpx.AsyncClient, must_finish: bool) -> Turn:
        choice = {"type": "function", "function": {"name": "finish"}} if must_finish else "auto"
        body = {"model": self.cfg.model, "messages": self.messages, "tools": self.tools,
                "tool_choice": choice}
        if self.cfg.reasoning_effort:
            body["reasoning_effort"] = self.cfg.reasoning_effort
        data = await _post(client, self.cfg, "/chat/completions", body)
        try:
            message = data["choices"][0]["message"]
            calls = message.get("tool_calls") or []
            parsed = [(c.get("id"), c["function"].get("name"), c["function"].get("arguments"))
                      for c in calls]
            u = data.get("usage") or {}
            used = (u.get("prompt_tokens", 0),
                    (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                    u.get("completion_tokens", 0))
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError(t("llm_bad_answer")) from e
        if calls:
            self.messages.append({"role": "assistant", "content": message.get("content"),
                                  "tool_calls": calls})
        return Turn(message.get("content") or "", parsed, used)

    def tool_output(self, call_id, output: str) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": output})


class _Responses:
    """
    OpenAI's /responses: the server keeps the conversation (previous_response_id)
    and each turn sends only the new tool outputs. Some models (OpenAI's gpt-6
    family) take tools only here.
    """

    def __init__(self, cfg: Config, request: str, tools: list, instructions: str):
        self.cfg = cfg
        self.previous: str | None = None
        self.input: list = [{"role": "user", "content": request}]
        self.tools = [{"type": "function", **tool["function"]} for tool in tools]
        if cfg.web_search:
            self.tools.append({"type": "web_search"})
        self.instructions = instructions

    async def ask(self, client: httpx.AsyncClient, must_finish: bool) -> Turn:
        choice = {"type": "function", "name": "finish"} if must_finish else "auto"
        # instructions are not carried over by previous_response_id: send them every turn.
        body = {"model": self.cfg.model, "instructions": self.instructions, "input": self.input,
                "tools": self.tools, "tool_choice": choice}
        if self.cfg.web_search:
            body["include"] = ["web_search_call.action.sources"]
        if self.previous:
            body["previous_response_id"] = self.previous
        if self.cfg.reasoning_effort:
            body["reasoning"] = {"effort": self.cfg.reasoning_effort}
        data = await _post(client, self.cfg, "/responses", body)
        try:
            self.previous = data["id"]
            calls, text, queries, urls = [], [], [], []
            for item in data.get("output") or []:
                if item.get("type") == "function_call":
                    calls.append((item.get("call_id"), item.get("name"), item.get("arguments")))
                elif item.get("type") == "message":
                    for content in item.get("content") or []:
                        if content.get("type") == "output_text":
                            text.append(content.get("text") or "")
                            urls += [a.get("url") for a in content.get("annotations") or []
                                     if a.get("type") == "url_citation"]
                elif item.get("type") == "web_search_call":
                    action = item.get("action") or {}
                    queries.append(action.get("query") or "")
                    urls += [src.get("url") for src in action.get("sources") or []]
                    urls.append(action.get("url"))  # an "open_page" action
            u = data.get("usage") or {}
            used = (u.get("input_tokens", 0),
                    (u.get("input_tokens_details") or {}).get("cached_tokens", 0),
                    u.get("output_tokens", 0))
        except (KeyError, TypeError, AttributeError) as e:
            raise LLMError(t("llm_bad_answer")) from e
        self.input = []
        urls = [u for u in urls if isinstance(u, str) and u.startswith(("http://", "https://"))]
        return Turn("".join(text), calls, used, tuple(queries), tuple(urls))

    def tool_output(self, call_id, output: str) -> None:
        self.input.append({"type": "function_call_output", "call_id": call_id, "output": output})


async def run(
    request: str,
    cfg: Config,
    client: httpx.AsyncClient,
    search: Callable[[str], tuple[list[dict], bool]],
    progress: Callable[[str], Awaitable[None]] | None = None,
    annas_search: Callable[[str], list[dict] | None] | None = None,
) -> Result:
    """
    Answer `request`. `search(query)` is the bot's blocking catalog search
    (it runs in a worker thread) returning (record dicts, truncated):
    truncated when the catalog holds more than it returned; `progress(text)`
    reports each step. `annas_search(query)`, when given, is a blocking
    search of the external archive (also in a worker thread) returning
    record dicts, or None when it could not answer. Raises LLMError when
    the endpoint fails.
    """
    tools_defs = TOOLS + ([ARCHIVE_TOOL] if annas_search else [])
    instructions = SYSTEM_PROMPT + (ARCHIVE_PROMPT if annas_search else "") \
        + (WEB_SEARCH_PROMPT if cfg.web_search else "")
    conversation = (_Responses if cfg.api == "responses" else _ChatCompletions)(
        cfg, request, tools_defs, instructions
    )
    usage = Usage()
    shown: dict[int, dict] = {}  # id -> record the model has seen
    # One id per book file, however many searches show it: otherwise the
    # same edition could be picked twice under two ids.
    id_of: dict[tuple, int] = {}
    # The same for external-archive hits; ids continue after the catalog's,
    # so no id ever names a record in both namespaces.
    archive_shown: dict[int, dict] = {}
    archive_id_of: dict[str, int] = {}
    fetched: set[str] = set()  # URLs the model opened or its web searches returned

    async def report(text: str) -> None:
        if progress:
            await progress(text)

    async def search_archive(args: dict) -> str:
        queries = args.get("queries") or []
        if isinstance(queries, str):  # one query instead of a list: not its letters
            queries = [queries]
        if not isinstance(queries, list):
            return "error: queries must be a list of strings"
        queries = [q for q in queries if isinstance(q, str) and q.strip()]
        dropped = len(queries) > MAX_QUERIES_PER_CALL
        queries = queries[:MAX_QUERIES_PER_CALL]
        if not queries:
            return "error: give at least one query"
        await report(t("llm_searching_annas", queries="; ".join(queries)))
        out = []
        for query in queries:
            hits = await asyncio.to_thread(annas_search, query) or []
            # The callable caps results at its own limit; a full page means
            # the archive may hold more, and only the shown ones were ranked.
            lines = [f'query "{query}": '
                     + (f"over {len(hits)} found, only {len(hits)} shown: add words"
                        if len(hits) >= RESULTS_PER_QUERY
                        else f"{len(hits)} found")]
            for hit in hits:
                record_id = archive_id_of.setdefault(
                    hit["md5"], len(id_of) + len(archive_id_of) + 1)
                archive_shown[record_id] = hit
                lines.append(describe_archive_record(record_id, hit))
            out.append("\n".join(lines))
        if dropped:
            out.append(
                f"note: only the first {MAX_QUERIES_PER_CALL} queries were run; "
                "resend the rest in another call"
            )
        return "\n\n".join(out)

    async def search_catalog(args: dict) -> str:
        queries = args.get("queries") or []
        if isinstance(queries, str):  # one query instead of a list: not its letters
            queries = [queries]
        if not isinstance(queries, list):
            return "error: queries must be a list of strings"
        queries = [q for q in queries if isinstance(q, str) and q.strip()]
        # The system prompt says "send all your guesses in one call": say
        # when that was too many, instead of silently dropping the rest.
        dropped = len(queries) > MAX_QUERIES_PER_CALL
        queries = queries[:MAX_QUERIES_PER_CALL]
        if not queries:
            return "error: give at least one query"
        await report(t("llm_searching_catalog", queries="; ".join(queries)))
        out = []
        for query in queries:
            found, truncated = await asyncio.to_thread(search, query)
            records = rank_for_query(query, found)
            # Only the first records in catalog order are ranked: the model must
            # know the book may be among the rest.
            lines = [f'query "{query}": '
                     + (f"over {len(records)} found, only {len(records)} ranked: add words"
                        if truncated else f"{len(records)} found")
                     + (f", first {RESULTS_PER_QUERY} shown" if len(records) > RESULTS_PER_QUERY else "")]
            for rec in records[:RESULTS_PER_QUERY]:
                file_key = (rec.get("inpx_path"), rec.get("container_relpath"),
                            rec.get("inner_book_name"))
                record_id = id_of.setdefault(file_key, len(id_of) + 1)
                shown[record_id] = rec
                lines.append(describe_record(record_id, rec))
            out.append("\n".join(lines))
        if dropped:
            out.append(
                f"note: only the first {MAX_QUERIES_PER_CALL} queries were run; "
                "resend the rest in another call"
            )
        return "\n\n".join(out)

    async def open_page(args: dict) -> str:
        url = args.get("url")
        if not isinstance(url, str):
            return "error: url must be a string"
        await report(t("llm_reading", host=urlsplit(url).hostname or url))
        try:
            final_url, text = await fetch_page(url)
        except PageRefused as e:
            return f"error: {e}"
        except Exception as e:  # e.g. a bad port or host name: tell the model, go on
            return f"error: could not load the page ({type(e).__name__})"
        fetched.update((url, final_url))
        return f"{final_url}\n\n{text}"

    def finish(args: dict) -> Result:
        answer = args.get("answer") if isinstance(args.get("answer"), str) else ""
        # bool is an int subclass: a model's `true` must not pick record 1.
        ids = [i for i in args.get("record_ids") or []
               if isinstance(i, int) and not isinstance(i, bool) and i in shown]
        picked = [shown[i] for i in dict.fromkeys(ids)]
        # Archive picks follow the same provenance rule, in their own
        # namespace: a catalog id here picks nothing (and vice versa).
        aa_ids = [i for i in args.get("archive_ids") or []
                  if isinstance(i, int) and not isinstance(i, bool) and i in archive_shown]
        external = []
        for item in args.get("external") or []:
            if isinstance(item, dict) and isinstance(item.get("url"), str) and item["url"] in fetched:
                # Telegram links URLs in the title too: same provenance rule as the answer.
                title = _verified_text(str(item.get("title") or ""), fetched).strip()
                external.append((title or item["url"], item["url"]))
        return Result(_verified_text(answer, fetched).strip(), picked[:MAX_PICKS],
                      external[:MAX_EXTERNAL], max(0, len(picked) - MAX_PICKS),
                      usage=usage,
                      annas=[archive_shown[i] for i in
                             dict.fromkeys(aa_ids)][:MAX_ARCHIVE_PICKS])

    tools = {"search_catalog": search_catalog, "fetch_page": open_page}
    if annas_search:
        tools["search_archive"] = search_archive
    for step in range(cfg.max_steps):
        # The last step must answer with what it has instead of searching on.
        turn = await conversation.ask(client, must_finish=step == cfg.max_steps - 1)
        usage.add(turn)
        for query in filter(None, turn.web_queries):
            await report(t("llm_searching_web", query=query))
        for url in turn.web_urls:
            # Citations carry "utm_source=openai"; the model may quote either form.
            fetched.update((url, url.replace("?utm_source=openai", "").replace("&utm_source=openai", "")))
        if not turn.calls:
            return Result(_verified_text(turn.text, fetched).strip(), usage=usage)
        for n, (call_id, name, arguments) in enumerate(turn.calls):
            if n >= MAX_TOOL_CALLS_PER_TURN and name != "finish":
                # Every call still needs an output, or the endpoint rejects the next turn.
                conversation.tool_output(
                    call_id, f"error: only {MAX_TOOL_CALLS_PER_TURN} tool calls run per turn")
                continue
            try:
                args = json.loads(arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError
            except (ValueError, TypeError):
                args = None
            if name == "finish" and args is not None:
                return finish(args)
            if args is None:
                output = "error: arguments are not a JSON object"
            elif name in tools:
                output = await tools[name](args)
            else:
                output = f"error: unknown tool {name!r}"
            conversation.tool_output(call_id, output)
    raise LLMError(t("llm_no_answer"))
