"""
/ask: a free-form book request answered by an LLM that searches the catalog.

Any OpenAI-compatible chat-completions endpoint with tool calling works
(OpenAI, OpenRouter, ...). The model gets three tools:

  search_catalog(queries)  the bot's own keyword search, many queries per call
  fetch_page(url)          a public web page as plain text (no private networks)
  finish(...)              its answer, the chosen catalog records, external links

The model can only pick records it was shown, and an external link only
if it opened that exact URL with fetch_page: nothing it invents reaches
the user as a book or a link.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import socket
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Awaitable, Callable
from urllib.parse import urljoin, urlsplit

import httpx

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
include only editions in those.

In finish.answer, reply briefly in the user's language and say why you \
picked these books; if nothing fitting was found, say so. Write it as plain \
text without Markdown (no **, # or links in brackets): it is shown as is. \
external may list \
legally free copies only if you opened that exact URL with fetch_page.\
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
                },
                "required": ["answer", "record_ids"],
            },
        },
    },
]


@dataclass
class Config:
    base_url: str
    api_key: str
    model: str
    max_steps: int = 8
    timeout_seconds: float = 180.0
    # Sent only when set: some models (e.g. OpenAI's gpt-6 family) accept
    # tools in chat completions only with reasoning_effort "none".
    reasoning_effort: str = ""


@dataclass
class Result:
    answer: str
    records: list[dict] = field(default_factory=list)
    external: list[tuple[str, str]] = field(default_factory=list)  # (title, url)
    dropped: int = 0  # picks left out of `records` by MAX_PICKS


class LLMError(Exception):
    """The endpoint failed or answered something unusable."""


# --- fetch_page ---

class PageRefused(Exception):
    pass


async def _resolve(host: str) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


async def _check_public(url: str) -> None:
    """Refuse anything but http(s) to public addresses: the bot's server has
    local services (and a cloud metadata address) the model must not reach."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise PageRefused("only http and https URLs")
    try:
        addresses = await _resolve(parts.hostname)
    except OSError:
        raise PageRefused("host not found") from None
    # shortcut: the host is resolved again for the request itself, so a DNS
    # server that answers differently the second time (rebinding) gets past
    # this; pin the checked address in the connection if that ever matters.
    for address in addresses:
        if not ipaddress.ip_address(address.split("%")[0]).is_global:
            raise PageRefused("not a public address")


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "template", "svg", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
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


async def fetch_page(client: httpx.AsyncClient, url: str) -> tuple[str, str]:
    """Return (final_url, text). Raises PageRefused or httpx errors."""
    for _ in range(PAGE_MAX_REDIRECTS + 1):
        await _check_public(url)  # every hop: a redirect may point inward
        async with client.stream(
            "GET", url, timeout=PAGE_TIMEOUT_SECONDS, follow_redirects=False
        ) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers.get("location", ""))
                continue
            response.raise_for_status()
            ctype = response.headers.get("content-type", "").lower()
            if not ctype.startswith(("text/html", "text/plain", "application/xhtml")):
                raise PageRefused(f"not a text page ({ctype or 'no content type'})")
            body = b""
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) >= PAGE_MAX_BYTES:
                    break
            text = body[:PAGE_MAX_BYTES].decode(response.encoding or "utf-8", "replace")
            if "html" in ctype:
                text = html_to_text(text)
            return url, text[:PAGE_MAX_CHARS]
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
    return f"{record_id} | " + " | ".join(columns)


async def _chat(client: httpx.AsyncClient, cfg: Config, messages: list, tool_choice) -> dict:
    body = {"model": cfg.model, "messages": messages, "tools": TOOLS, "tool_choice": tool_choice}
    if cfg.reasoning_effort:
        body["reasoning_effort"] = cfg.reasoning_effort
    try:
        response = await client.post(
            cfg.base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            json=body,
            timeout=cfg.timeout_seconds,
        )
    except httpx.HTTPError as e:
        raise LLMError(f"нет связи с моделью ({type(e).__name__})") from e
    if response.status_code != 200:
        logger.warning("LLM endpoint answered %s: %s", response.status_code, response.text[:500])
        raise LLMError(f"модель ответила ошибкой {response.status_code}")
    try:
        return response.json()["choices"][0]["message"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise LLMError("непонятный ответ модели") from e


async def run(
    request: str,
    cfg: Config,
    client: httpx.AsyncClient,
    search: Callable[[str], list[dict]],
    progress: Callable[[str], Awaitable[None]] | None = None,
) -> Result:
    """
    Answer `request`. `search(query)` is the bot's blocking catalog search
    (it runs in a worker thread) returning record dicts; `progress(text)`
    reports each step. Raises LLMError when the endpoint fails.
    """
    shown: dict[int, dict] = {}  # id -> record the model has seen
    # One id per book file, however many searches show it: otherwise the
    # same edition could be picked twice under two ids.
    id_of: dict[tuple, int] = {}
    fetched: set[str] = set()  # URLs the model actually opened
    messages: list = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request},
    ]

    async def report(text: str) -> None:
        if progress:
            await progress(text)

    async def search_catalog(args: dict) -> str:
        queries = [q for q in args.get("queries") or [] if isinstance(q, str) and q.strip()]
        queries = queries[:MAX_QUERIES_PER_CALL]
        if not queries:
            return "error: give at least one query"
        await report("🔎 Ищу в каталоге: " + "; ".join(queries))
        out = []
        for query in queries:
            records = rank_for_query(query, await asyncio.to_thread(search, query))
            lines = [f'query "{query}": {len(records)} found'
                     + (f", first {RESULTS_PER_QUERY} shown" if len(records) > RESULTS_PER_QUERY else "")]
            for rec in records[:RESULTS_PER_QUERY]:
                file_key = (rec.get("inpx_path"), rec.get("container_relpath"),
                            rec.get("inner_book_name"))
                record_id = id_of.setdefault(file_key, len(id_of) + 1)
                shown[record_id] = rec
                lines.append(describe_record(record_id, rec))
            out.append("\n".join(lines))
        return "\n\n".join(out)

    async def open_page(args: dict) -> str:
        url = args.get("url")
        if not isinstance(url, str):
            return "error: url must be a string"
        await report("📖 Читаю: " + (urlsplit(url).hostname or url))
        try:
            final_url, text = await fetch_page(client, url)
        except PageRefused as e:
            return f"error: {e}"
        except httpx.HTTPError as e:
            return f"error: could not load the page ({type(e).__name__})"
        fetched.update((url, final_url))
        return f"{final_url}\n\n{text}"

    def finish(args: dict) -> Result:
        answer = args.get("answer") if isinstance(args.get("answer"), str) else ""
        ids = [i for i in args.get("record_ids") or [] if isinstance(i, int) and i in shown]
        picked = [shown[i] for i in dict.fromkeys(ids)]
        external = []
        for item in args.get("external") or []:
            if isinstance(item, dict) and item.get("url") in fetched:
                external.append((str(item.get("title") or item["url"]), item["url"]))
        return Result(answer.strip(), picked[:MAX_PICKS], external[:MAX_EXTERNAL],
                      max(0, len(picked) - MAX_PICKS))

    tools = {"search_catalog": search_catalog, "fetch_page": open_page}
    for step in range(cfg.max_steps):
        last = step == cfg.max_steps - 1
        # The last step must answer with what it has instead of searching on.
        choice = {"type": "function", "function": {"name": "finish"}} if last else "auto"
        message = await _chat(client, cfg, messages, choice)
        calls = message.get("tool_calls") or []
        if not calls:
            return Result((message.get("content") or "").strip())
        messages.append({"role": "assistant", "content": message.get("content"),
                         "tool_calls": calls})
        for call in calls:
            name = (call.get("function") or {}).get("name")
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                args = None
            if name == "finish" and args is not None:
                return finish(args)
            if args is None:
                output = "error: arguments are not a JSON object"
            elif name in tools:
                output = await tools[name](args)
            else:
                output = f"error: unknown tool {name!r}"
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": output})
    raise LLMError("модель не дала ответа")
