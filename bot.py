#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import random
import secrets
import logging
import contextlib
import functools
import zipfile
import asyncio
import tempfile
import signal
import subprocess
import html
import time

import httpx

import i18n
import inpx_common
import llm_search
import search_index
import aa_fallback
from telegram.error import BadRequest, NetworkError, RetryAfter, TelegramError
from telegram import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    KeyboardButtonRequestUsers,
    ReplyKeyboardMarkup,
    ReplyKeyboardRemove,
    Update,
)
from i18n import t
from telegram.constants import ChatAction, ParseMode
from telegram.request import HTTPXRequest
from telegram.helpers import effective_message_type
from telegram.ext import (
    ApplicationBuilder,
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    TypeHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Populated from bot.conf
ALLOWED_USER_IDS: set[int] = set()
INPX_FILES: list[str] = []
BOT_TOKEN: str | None = None
# Self-hosted Bot API server (telegram-bot-api); empty = api.telegram.org
TELEGRAM_BASE_URL: str = ""
TELEGRAM_BASE_FILE_URL: str = ""
# Users let in with /invite (invitee id -> inviter id), kept next to
# user_lang.json and added to ALLOWED_USER_IDS at startup. The Bot API
# cannot look up a user by @username, so an invited handle (lowercased ->
# inviter id) waits until its holder first writes to the bot.
INVITED_PATH = os.path.join(os.path.dirname(i18n.USER_LANG_PATH), "invited_users.json")
INVITED: dict[int, int] = {}
INVITED_HANDLES: dict[str, int] = {}
# The invitation file is rewritten and fsynced whole on every invite, so its
# entry count is capped: a flood of fake invites must not make every save
# slower or fill the state filesystem. Prune the file to make room.
MAX_INVITED = 1000
# Telegram user ids are positive int64s; a longer number is not a real account.
MAX_USER_ID = 2**63 - 1
# Telegram usernames: 5-32 letters, digits and underscores, starting with a letter.
USERNAME_RE = re.compile(r"@?([A-Za-z][A-Za-z0-9_]{4,31})")
# Set in post_init before the first update is handled: a bot always has
# a username, so the result list may deep-link unconditionally.
BOT_USERNAME: str | None = None

# Cache of last search results per (chat_id, user_id)
# key: (chat_id, user_id) -> (list of match dicts, search_was_truncated, search_id)
# search_id is embedded in result links/buttons so that links from an older
# search cannot silently resolve against a newer one.
MATCH_CACHE: dict[tuple[int, int], tuple[list[dict], bool, str]] = {}
# key -> time.monotonic() of the last search or use: a full list takes ~16 MB,
# so lists untouched for MATCH_CACHE_TTL_SECONDS are dropped.
MATCH_USED: dict[tuple[int, int], float] = {}
MATCH_CACHE_TTL_SECONDS = 3600

# /ask (llm_search.py): None unless bot.conf has an [llm] section with a key.
LLM_CONFIG: llm_search.Config | None = None
# Catalog records collected per /ask search query, before the model sees
# the first llm_search.RESULTS_PER_QUERY of them.
LLM_SEARCH_COLLECT = 200
# Longer requests are cut: every word is sent to the model on each step.
LLM_MAX_REQUEST_CHARS = 2000
# /ask status: refreshed this often (Telegram's "typing…" lasts about 5 s),
# showing the last ASK_STATUS_STEPS steps under the elapsed time.
ASK_TICK_SECONDS = 4.0
ASK_STATUS_STEPS = 6
# (chat_id, user_id) with an /ask running: one at a time per user.
ASK_BUSY: set[tuple[int, int]] = set()
# (chat_id, user_id) -> (token, query) of the last empty /find, for its
# "ask the AI" and "search Anna's Archive" buttons: callback_data is
# limited to 64 bytes.
PENDING_ASK: dict[tuple[int, int], tuple[str, str]] = {}
# (chat_id, user_id) -> (token, query, show_all) of the last /find the index
# could not answer, for its "search anyway" button.
PENDING_SCAN: dict[tuple[int, int], tuple[str, str, bool]] = {}

# ebook-convert is CPU- and memory-hungry: never run two at once.
CONVERT_LOCK = asyncio.Lock()

# (chat_id, user_id) -> (token, hits) of the last /aa search, for its
# numbered fetch buttons.
AA_HITS: dict[tuple[int, int], tuple[str, list[dict]]] = {}
# How many /aa hits are listed; each gets a button, one fetch per tap.
AA_DISPLAY = 25

# Retrievals, catalog exports and fallback scans can each occupy an update
# worker for minutes. Keep most of the five update slots available, and do not
# let one user consume both expensive-operation slots.
MAX_EXPENSIVE_OPERATIONS = 2


class _ExpensiveOperationAdmission:
    """Non-queuing admission, accessed only from the application's event loop."""

    def __init__(self, limit: int):
        self.limit = limit
        self.active = 0
        self.users: set[int] = set()

    def try_acquire(self, user_id: int | None) -> bool:
        # There is no await between checking and recording the reservation,
        # making this atomic with respect to other application tasks.
        if self.active >= self.limit:
            return False
        if user_id is not None and user_id in self.users:
            return False
        self.active += 1
        if user_id is not None:
            self.users.add(user_id)
        return True

    def release(self, user_id: int | None) -> None:
        if self.active <= 0:
            raise RuntimeError("expensive-operation reservation underflow")
        self.active -= 1
        if user_id is not None:
            self.users.remove(user_id)


EXPENSIVE_OPERATIONS = _ExpensiveOperationAdmission(MAX_EXPENSIVE_OPERATIONS)


@contextlib.asynccontextmanager
async def _admit_expensive_operation(update: Update, message):
    user = update.effective_user
    user_id = user.id if user is not None else None
    if not EXPENSIVE_OPERATIONS.try_acquire(user_id):
        await message.reply_text(t("operation_busy"))
        yield False
        return
    try:
        yield True
    finally:
        EXPENSIVE_OPERATIONS.release(user_id)


def _limit_expensive_operation(handler):
    """Apply shared, non-queuing admission to an expensive update handler."""

    @functools.wraps(handler)
    async def wrapped(update: Update, context: ContextTypes.DEFAULT_TYPE):
        message = update.effective_message
        if message is None:
            return await handler(update, context)
        async with _admit_expensive_operation(update, message) as admitted:
            if not admitted:
                return None
            return await handler(update, context)

    return wrapped

CACHE_DIR = inpx_common.CACHE_DIR
CATALOG_META_PATH = inpx_common.CATALOG_META_PATH
SEARCH_INDEX_PATH = inpx_common.SEARCH_INDEX_PATH

MAX_MATCH_COLLECT = 9999
MAX_MATCH_DISPLAY = 250

# Telegram's hard limit for one message.
TELEGRAM_MAX_MESSAGE_LEN = 4096

CHECK_CONFIRM_THRESHOLD = 20
SEARCH_RESULTS_MESSAGE_DELAY_SECONDS = 2.0
# Pause before the one retry of a failed result-list message.
SEND_RETRY_DELAY_SECONDS = 5.0
# Pause between elapsed-seconds updates of a /get status message: without
# them a multi-hundred-MB send looks like the bot stopped working.
SEND_PROGRESS_SECONDS = 10.0

# Allowed /get target formats: the single-file formats calibre's ebook-convert
# writes (it picks the writer by extension; no doc or html, and oeb is a folder).
# The value also ends up in a temp-file suffix and in a Telegram caption.
CONVERT_OUTPUT_FORMATS = frozenset(
    "azw3 docx epub fb2 htmlz lit mobi pdb pdf rtf txt txtz zip".split()
)
EBOOK_CONVERT_TIMEOUT_SECONDS = 300

# Source formats ebook-convert may read. The extension comes from the
# third-party INPX, and calibre picks its input plugin by extension: a
# ".recipe" input is Python that calibre runs, and HTML input follows
# links to local files. Anything not listed is only sent as is.
CONVERTIBLE_INPUT_EXTS = frozenset(
    "fb2 fbz epub mobi azw azw3 prc pdb lit djvu pdf rtf docx odt txt chm cbz cbr".split()
)

# Telegram bots cannot upload documents larger than 50 MB. A self-hosted
# Bot API server (base_url / base_file_url in bot.conf) raises that to
# LOCAL_API_DOC_LIMIT_BYTES, sized so the whole library fits under it.
# The bot reads a whole book into memory to send it (see _send_open_file;
# twice over: the bytes and PTB's copy). Charge both copies against an
# aggregate budget below the service's 2560 MiB MemoryHigh, leaving 1 GiB
# for the interpreter, search state and request overhead. At the local API
# limit one upload fits, but a second one is refused before either file read.
TELEGRAM_DOC_LIMIT_BYTES = 50 * 1024 * 1024
LOCAL_API_DOC_LIMIT_BYTES = 700 * 1024 * 1024
UPLOAD_BUFFER_COPIES = 2
UPLOAD_MEMORY_BUDGET_BYTES = 1536 * 1024 * 1024


class _UploadMemoryBudget:
    """Track estimated live upload buffers without queuing update workers."""

    def __init__(self, limit: int):
        self.limit = limit
        self.in_use = 0

    def try_reserve(self, file_size: int) -> int | None:
        charge = file_size * UPLOAD_BUFFER_COPIES
        if charge > self.limit - self.in_use:
            return None
        self.in_use += charge
        return charge

    def release(self, charge: int) -> None:
        if charge > self.in_use:
            raise RuntimeError("upload-memory reservation underflow")
        self.in_use -= charge


UPLOAD_MEMORY_BUDGET = _UploadMemoryBudget(UPLOAD_MEMORY_BUDGET_BYTES)


def format_mb(bytes_size: int) -> str:
    """
    Format bytes as a human-readable string in megabytes with 2 decimals.
    """
    mb = bytes_size / (1024 * 1024)
    return f"{mb:.2f} MB"


@contextlib.contextmanager
def open_book_member(match: dict):
    """
    Open the container zip of a match and locate the book's member in it.

    Yields (zip, member_name), or (None, None) when the container or the
    member cannot be found (logged either way). The zip is closed on
    exit; exceptions raised by the caller inside the with-block are
    passed through untouched.
    """
    container_path = inpx_common.resolve_container_path(
        match["inpx_path"], match["container_relpath"]
    )
    if not container_path:
        logger.warning(
            "Container not found for relpath=%s (from %s -> %s)",
            match["container_relpath"],
            match["inpx_path"],
            match["index_inner_name"],
        )
        yield None, None
        return

    try:
        cf = inpx_common.open_container(container_path)
        member_name = inpx_common.locate_book_member(cf, match["inner_book_name"])
    except Exception as e:
        logger.warning("Failed to open or read container %s: %s", container_path, e)
        yield None, None
        return

    if not member_name:
        logger.warning(
            "Inner book %s not found in container %s",
            match["inner_book_name"],
            container_path,
        )
        cf.close()
        yield None, None
        return

    try:
        yield cf, member_name
    finally:
        cf.close()


def get_book_size_for_match(match: dict) -> int | None:
    """
    Return the extracted (decompressed) size of the book in bytes, as
    recorded in its container zip, or None if the book cannot be located.
    """
    with open_book_member(match) as (cf, member_name):
        if cf is None:
            return None
        return cf.getinfo(member_name).file_size


def _too_big_text(size: int) -> str:
    return t("too_big", size=format_mb(size), limit=format_mb(TELEGRAM_DOC_LIMIT_BYTES))


def build_safe_caption(prefix: str, match: dict) -> str:
    """
    Build a Telegram caption from match fields: prefix (e.g. 'found
    (original file)'), then author, title and ext, in the user's language.

    Every field is trimmed, so with the short prefixes used here the
    result stays under Telegram's 1024-character caption limit.
    """
    author = (match.get("author") or "").strip()
    title = (match.get("title") or "").strip()
    ext = (match.get("ext") or "").strip()

    def shorten(s: str, max_len: int) -> str:
        if len(s) <= max_len:
            return s
        return s[: max_len - 1] + "…"

    # Reasonable per-field limits
    author = shorten(author, 400)
    title = shorten(title, 400)
    ext = shorten(ext, 48)

    return t("caption_book", prefix=prefix, author=author, title=title, ext=ext)


def load_config() -> None:
    """Load config from bot.conf in the same directory as this script."""
    global ALLOWED_USER_IDS, INPX_FILES, BOT_TOKEN
    global MAX_MATCH_COLLECT, MAX_MATCH_DISPLAY
    global CHECK_CONFIRM_THRESHOLD, SEARCH_RESULTS_MESSAGE_DELAY_SECONDS
    global LLM_CONFIG, TELEGRAM_BASE_URL, TELEGRAM_BASE_FILE_URL
    global TELEGRAM_DOC_LIMIT_BYTES

    section = inpx_common.read_bot_section(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot.conf")
    )

    # Token
    BOT_TOKEN = section.get("token", "").strip()
    if not BOT_TOKEN:
        raise RuntimeError("token is missing or empty in [bot] section")

    # Allowed user IDs: comma-separated
    raw_ids = section.get("allowed_user_ids", "").strip()
    if not raw_ids:
        raise RuntimeError("allowed_user_ids is missing or empty in [bot] section")

    ids: list[int] = []
    for part in raw_ids.replace("\n", " ").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.append(int(part))
        except ValueError:
            raise RuntimeError(f"Invalid user id in allowed_user_ids: {part!r}") from None

    if not ids:
        raise RuntimeError("allowed_user_ids does not contain a single valid user id")

    ALLOWED_USER_IDS = set(ids)

    # INPX files: parsed by the shared module so that bot.py and
    # generate_catalog.py always agree on the file set.
    INPX_FILES = inpx_common.load_inpx_files(section)

    # Optional tunable parameters (override defaults if present)
    try:
        MAX_MATCH_COLLECT = section.getint(
            "max_match_collect", fallback=MAX_MATCH_COLLECT
        )
        MAX_MATCH_DISPLAY = section.getint(
            "max_match_display", fallback=MAX_MATCH_DISPLAY
        )
        CHECK_CONFIRM_THRESHOLD = section.getint(
            "check_confirm_threshold", fallback=CHECK_CONFIRM_THRESHOLD
        )
        SEARCH_RESULTS_MESSAGE_DELAY_SECONDS = section.getfloat(
            "search_results_message_delay_seconds",
            fallback=SEARCH_RESULTS_MESSAGE_DELAY_SECONDS,
        )
    except ValueError as e:
        raise RuntimeError(f"Invalid numeric value in [bot] section: {e}") from e

    # Optional: a self-hosted Bot API server (telegram-bot-api) raises the
    # upload limit from 50 MB to LOCAL_API_DOC_LIMIT_BYTES. Both URLs or neither.
    TELEGRAM_BASE_URL = section.get("base_url", "").strip().rstrip("/")
    TELEGRAM_BASE_FILE_URL = section.get("base_file_url", "").strip().rstrip("/")
    if bool(TELEGRAM_BASE_URL) != bool(TELEGRAM_BASE_FILE_URL):
        raise RuntimeError("base_url and base_file_url must be set together")
    for url in (TELEGRAM_BASE_URL, TELEGRAM_BASE_FILE_URL):
        if url and not url.startswith(("https://", "http://")):
            raise RuntimeError("base_url / base_file_url must be http(s) URLs")
    if TELEGRAM_BASE_URL:
        TELEGRAM_DOC_LIMIT_BYTES = LOCAL_API_DOC_LIMIT_BYTES

    # Guardrails: reject configurations that cannot work at runtime.
    if not 1 <= MAX_MATCH_COLLECT <= 100_000:
        raise RuntimeError(
            f"max_match_collect must be between 1 and 100000 (got {MAX_MATCH_COLLECT})"
        )
    if not 1 <= MAX_MATCH_DISPLAY <= 100_000:
        raise RuntimeError(
            f"max_match_display must be between 1 and 100000 (got {MAX_MATCH_DISPLAY})"
        )
    if CHECK_CONFIRM_THRESHOLD < 1:
        raise RuntimeError(
            f"check_confirm_threshold must be >= 1 (got {CHECK_CONFIRM_THRESHOLD})"
        )
    if SEARCH_RESULTS_MESSAGE_DELAY_SECONDS < 0:
        raise RuntimeError(
            "search_results_message_delay_seconds must be >= 0 "
            f"(got {SEARCH_RESULTS_MESSAGE_DELAY_SECONDS})"
        )

    LLM_CONFIG = load_llm_config(section.parser)
    aa_fallback.SWARMHOLLER_DIR = load_annas_config(section.parser)

    logger.info(
        "Config loaded: %d allowed users, %d INPX files, /ask %s, archive fallback %s",
        len(ALLOWED_USER_IDS),
        len(INPX_FILES),
        f"via {LLM_CONFIG.model}" if LLM_CONFIG else "off",
        "on" if aa_fallback.SWARMHOLLER_DIR else "off",
    )


def load_invited() -> None:
    """A damaged file stops the bot: the next /invite would overwrite it and drop everyone in it."""
    try:
        with open(INVITED_PATH, encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        return
    INVITED.update({int(k): int(v) for k, v in raw["users"].items()})
    INVITED_HANDLES.update({k.lower(): int(v) for k, v in raw["handles"].items()})
    ALLOWED_USER_IDS.update(INVITED)


def _save_invited(users: dict[int, int], handles: dict[str, int]) -> None:
    # Synced to disk: an empty file after a crash would stop the bot at start.
    inpx_common.write_json_atomic(
        INVITED_PATH, {"users": {str(k): v for k, v in users.items()}, "handles": handles}
    )


def load_llm_config(cfg) -> llm_search.Config | None:
    """The optional [llm] section; without an api_key /ask stays off."""
    if not cfg.has_section("llm") or not cfg["llm"].get("api_key", "").strip():
        return None
    llm = cfg["llm"]
    try:
        config = llm_search.Config(
            base_url=llm.get("base_url", "https://api.openai.com/v1").strip(),
            api_key=llm["api_key"].strip(),
            model=llm.get("model", "").strip(),
            max_steps=llm.getint("max_steps", fallback=8),
            timeout_seconds=llm.getfloat("timeout_seconds", fallback=180.0),
            reasoning_effort=llm.get("reasoning_effort", "").strip(),
            api=llm.get("api", "chat").strip().lower(),
            web_search=llm.getboolean("web_search", fallback=False),
            prices=_parse_prices(llm.get("prices", "")),
        )
    except ValueError as e:
        raise RuntimeError(f"Invalid value in [llm] section: {e}") from e
    if not config.model:
        raise RuntimeError("model is missing or empty in [llm] section")
    if not config.base_url.startswith(("https://", "http://")):
        raise RuntimeError("base_url in [llm] section must be an http(s) URL")
    if not 1 <= config.max_steps <= 30:
        raise RuntimeError(f"max_steps must be between 1 and 30 (got {config.max_steps})")
    if config.timeout_seconds <= 0:
        raise RuntimeError("timeout_seconds in [llm] section must be > 0")
    if config.api not in ("chat", "responses"):
        raise RuntimeError(f"api in [llm] section must be chat or responses (got {config.api!r})")
    if config.web_search and config.api != "responses":
        raise RuntimeError("web_search in [llm] section needs api = responses")
    return config


def load_annas_config(cfg) -> str | None:
    """The optional [annas] section: a local swarmholler checkout that gives
    /ask's model a second, lower-priority search and the bot a background
    BitTorrent fetch for its picks. Without it /ask knows nothing of it."""
    if not cfg.has_section("annas"):
        return None
    directory = cfg["annas"].get("swarmholler_dir", "").strip()
    if not directory:
        return None
    if not os.path.isfile(os.path.join(directory, "swarmholler")):
        raise RuntimeError(
            f"[annas] swarmholler_dir is not a swarmholler checkout: {directory}"
        )
    timeout = cfg["annas"].getint(
        "timeout_seconds", fallback=aa_fallback.TRANSFER_TIMEOUT_SECONDS
    )
    if timeout <= 0:
        raise RuntimeError("timeout_seconds in [annas] section must be > 0")
    aa_fallback.TRANSFER_TIMEOUT_SECONDS = timeout
    return directory


def _parse_prices(raw: str) -> tuple[float, ...] | None:
    """'0.20, 0.02, 1.20[, 10]': $ per 1M input, cached input and output
    tokens, and optionally per 1000 web searches."""
    if not raw.strip():
        return None
    prices = tuple(float(p) for p in raw.replace(",", " ").split())
    if len(prices) not in (3, 4) or any(p < 0 for p in prices):
        raise ValueError(
            "prices needs three or four numbers >= 0: input, cached input, output"
            "[, per 1000 web searches]"
        )
    return prices


def _field_value(fields: list[str], index: int | None) -> str:
    return fields[index].strip() if index is not None and len(fields) > index else ""


def _with_languages(matches: list[dict]) -> list[dict]:
    """Set each record's "lang" from its LANG field (one structure.info read per catalog)."""
    lang_index: dict[str, int | None] = {}
    for rec in matches:
        path = rec["inpx_path"]
        if path not in lang_index:
            lang_index[path] = inpx_common.catalog_layout(path)[2]
        rec["lang"] = _field_value(rec.get("fields") or [], lang_index[path])
    return matches


def search_in_inpx_records(pattern: str, max_collect: int = 100, scan: bool = True):
    """
    Plain case-insensitive substring search in raw INPX lines.

    - Multiple words separated by spaces form an AND filter:
        all of them must be present.
    - Words prefixed with '-' form a NOT filter:
        none of them may be present.
    - Lines are decoded as utf-8 with a cp1251 fallback (see
      inpx_common.decode_inpx_bytes), so Cyrillic catalogs work.

    Records whose DEL field is "1" are skipped. The DEL and FOLDER
    positions come from structure.info, with defaults when it is missing
    (see inpx_common.catalog_layout).

    The search index built hourly by generate_catalog.py answers in
    milliseconds (see search_index.py), also while it is from older
    versions of the catalogs. Without a usable index (not built yet, or
    built from another catalog list), or when every word is shorter than
    the index can look up, the catalogs are scanned whole instead, which
    takes seconds; with scan=False the function returns None instead, so
    the caller can ask the user first.

    Returns (matches, truncated, failed); truncated is True only when the
    catalogs hold more than max_collect matching records, and failed
    names the catalogs that could not be read to the end or went missing
    at scan time (their results may be incomplete).
    """
    matches: list[dict] = []
    failed: list[str] = []

    positive_needles, negative_needles = inpx_common.tokenize_query(pattern)

    if not positive_needles:
        # Negative-only queries would match (nearly) the whole catalog.
        return matches, False, failed

    indexed = search_index.search(
        SEARCH_INDEX_PATH, INPX_FILES, positive_needles, negative_needles, max_collect
    )
    if indexed is not None:
        # The index leaves out catalogs missing now; name them like the scan does.
        failed = [os.path.basename(p) for p in INPX_FILES if not os.path.isfile(p)]
        return _with_languages(indexed[0]), indexed[1], failed
    if not scan:
        return None

    for inpx_path in INPX_FILES:
        if not os.path.isfile(inpx_path):
            # Present when check_inpx checked availability, gone now: the
            # results are incomplete without it, like a broken read.
            logger.warning("INPX file not found: %s", inpx_path)
            failed.append(os.path.basename(inpx_path))
            continue

        del_index, folder_index, lang_index = inpx_common.catalog_layout(inpx_path)

        try:
            for index_inner_name, line in inpx_common.iter_inpx_lines(inpx_path):
                if not inpx_common.line_matches(
                    line.casefold(), positive_needles, negative_needles
                ):
                    continue

                # shortcut: hides every deleted record, also books taken off
                # the site that the index shows marked: telling them from
                # replaced versions needs the whole catalog. Only matters
                # while the index cannot answer.
                if inpx_common.is_deleted_record(line, del_index):
                    continue

                parsed = inpx_common.parse_inpx_record(
                    line, folder_index, index_inner_name
                )
                if not parsed:
                    continue

                # One more matching record past the limit proves the list
                # was cut; reaching the end without one means the search
                # found exactly max_collect records and is complete.
                if len(matches) >= max_collect:
                    return matches, True, failed

                record = {
                    **parsed,
                    "inpx_path": inpx_path,
                    "index_inner_name": index_inner_name,
                    "lang": _field_value(parsed["fields"], lang_index),
                }
                matches.append(record)
        except Exception as e:
            logger.warning("Failed to read INPX file %s: %s", inpx_path, e)
            failed.append(os.path.basename(inpx_path))

    return matches, False, failed


def _random_match_from_catalogs() -> dict | None:
    """One random record read straight from the catalogs, for when the
    search index cannot serve (not built yet, or from another catalog
    list). A random catalog is reservoir-sampled: one pass, no counting,
    uniform over that catalog's live records. Unlike an indexed record
    this draw carries no on-disk guarantee, so it may still fail at
    extraction - with the same message /get shows for a missing file."""
    for _ in range(5):
        inpx_path = random.choice(INPX_FILES)
        if not os.path.isfile(inpx_path):
            continue
        del_index, folder_index, lang_index = inpx_common.catalog_layout(inpx_path)
        chosen = None
        live = 0
        try:
            for inner, line in inpx_common.iter_inpx_lines(inpx_path):
                if inpx_common.is_deleted_record(line, del_index):
                    continue
                live += 1
                if random.randrange(live) == 0:
                    chosen = (inner, line)
        except Exception as e:
            logger.warning("Failed to read INPX file %s: %s", inpx_path, e)
            continue
        if chosen is None:
            continue
        inner, line = chosen
        parsed = inpx_common.parse_inpx_record(line, folder_index, inner)
        if not parsed:
            continue
        return {**parsed, "inpx_path": inpx_path, "index_inner_name": inner,
                "lang": _field_value(parsed["fields"], lang_index)}
    return None


def extract_and_convert_to_format(
    match: dict, target_format: str, max_bytes: int | None = None
):
    """
    For a single INPX match:
      1) Extract the original book file (using extract_book_for_match; with
         max_bytes set, a bigger source raises BookTooBigError before any
         conversion work — see extract_book_for_match)
      2) Convert it to the given format via `ebook-convert` (with timeout)
      3) Return (converted_path, converted_filename_for_telegram) on success
         or (None, None) on failure.

    Cleans up temp files on every path, including failures.
    """
    target_format = (target_format or "").strip().lstrip(".").lower()
    if target_format not in CONVERT_OUTPUT_FORMATS:
        logger.warning("Rejecting invalid target format %r", target_format)
        return None, None

    # The same extension extract_book_for_match gives the temp file.
    source_ext = os.path.splitext(match["inner_book_name"])[1].lstrip(".").lower()
    if source_ext not in CONVERTIBLE_INPUT_EXTS:
        logger.warning("Refusing to convert source format %r", source_ext)
        return None, None

    tmp_book_path, send_name = extract_book_for_match(match, max_bytes)
    if not tmp_book_path:
        return None, None

    # Derive a nice output filename: base + .<format>
    base_name = os.path.splitext(send_name)[0]
    out_filename = f"{base_name}.{target_format}"

    tmp_out_path = None
    success = False
    try:
        # Create a temp path for the converted file. Inside the try so a
        # failure here cannot leak the already-extracted original.
        fd, tmp_out_path = tempfile.mkstemp(suffix=f".{target_format}")
        os.close(fd)

        # Own process group: on timeout calibre's worker processes are
        # killed with it, so CONVERT_LOCK really means one conversion.
        with subprocess.Popen(
            ["ebook-convert", tmp_book_path, tmp_out_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as proc:
            try:
                _, stderr = proc.communicate(timeout=EBOOK_CONVERT_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                raise

        if proc.returncode != 0:
            logger.error(
                "ebook-convert failed for %s -> %s: %s",
                tmp_book_path,
                tmp_out_path,
                (stderr or "")[-2000:],
            )
            return None, None

        success = True
        return tmp_out_path, out_filename

    except subprocess.TimeoutExpired:
        logger.error(
            "ebook-convert timed out after %ss for %s",
            EBOOK_CONVERT_TIMEOUT_SECONDS,
            tmp_book_path,
        )
        return None, None
    except FileNotFoundError:
        logger.error("ebook-convert binary not found in PATH")
        return None, None
    except Exception as e:
        logger.error(
            "Error running ebook-convert on %s: %s",
            tmp_book_path,
            e,
        )
        return None, None
    finally:
        # The extracted original is never needed after the conversion.
        try:
            os.remove(tmp_book_path)
        except OSError:
            pass
        if not success and tmp_out_path:
            try:
                os.remove(tmp_out_path)
            except OSError:
                pass


class BookTooBigError(Exception):
    """A book exceeds the size limit the caller asked to enforce."""

    def __init__(self, size: int):
        super().__init__(f"{size} bytes exceed the requested limit")
        self.size = size


def extract_book_for_match(match: dict, max_bytes: int | None = None):
    """
    For a single INPX match dict, resolve the container and stream the
    inner book into a temporary file (size-capped; the member is never
    fully loaded into memory).

    With max_bytes set, the book's recorded size is checked first and
    BookTooBigError is raised before anything is written, so a caller
    that cannot use an oversized book does not pay for extracting it.

    Returns (tmp_path, send_name) on success, or (None, None) on failure.
    """
    inner_book_name = match["inner_book_name"]

    with open_book_member(match) as (cf, member_name):
        if cf is None:
            return None, None

        try:
            if max_bytes is not None:
                size = cf.getinfo(member_name).file_size
                if size > max_bytes:
                    raise BookTooBigError(size)

            suffix = os.path.splitext(inner_book_name)[1] or ".bin"
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            extracted = False
            try:
                with os.fdopen(fd, "wb") as out, cf.open(member_name, "r") as src:
                    # The caller's send limit is the extraction cap: with a
                    # local Bot API server it is 700 MB, above the zip-bomb
                    # default in inpx_common.
                    inpx_common.copy_member_stream(
                        src, out, cap=max_bytes or inpx_common.MAX_EXTRACT_BYTES
                    )
                extracted = True
            finally:
                if not extracted:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
        except inpx_common.ExtractTooLargeError:
            logger.warning(
                "Book %s exceeds the extraction limit of %d bytes",
                inner_book_name,
                inpx_common.MAX_EXTRACT_BYTES,
            )
            return None, None
        except BookTooBigError:
            raise  # the caller set the limit; it must see this
        except Exception as e:
            logger.warning(
                "Failed to extract book %s: %s",
                inner_book_name,
                e,
            )
            return None, None

        logger.info(
            "Extracted book: %s (container %s, INPX %s -> %s)",
            tmp_path,
            match["container_relpath"],
            match["inpx_path"],
            match["index_inner_name"],
        )
        return tmp_path, inner_book_name


def _missing_catalogs() -> list[str]:
    """
    Basenames of the configured catalogs that are missing or unreadable:
    zipfile.is_zipfile is a cheap check that is False for both. It still
    opens every catalog, so callers keep it off the event loop (see
    check_inpx).
    """
    return [os.path.basename(p) for p in INPX_FILES if not zipfile.is_zipfile(p)]


def _parse_index(raw: str) -> int | None:
    """
    Strictly parse a 1-based result index. Rejects everything int()
    would sloppily accept: "1_0", non-ASCII digits, floats, huge values.
    """
    if not re.fullmatch(r"-?[0-9]{1,7}", raw):
        return None
    return int(raw)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message

    # Deep-link handling: /start get_<n> or /start info_<n>
    if context.args:
        arg = context.args[0]

        # Strict validation: int() alone would also accept "1_0" or
        # non-ASCII digits.
        deep_link = re.fullmatch(r"(get|info)_([0-9a-f]{8})_([0-9]{1,6})", arg)
        if deep_link:
            kind, search_id = deep_link.group(1), deep_link.group(2)
            index = int(deep_link.group(3))

            key = _cache_key_from_update(update)
            cached = _cached_matches(key)
            if cached is None or cached[2] != search_id:
                # Link from an older search: its number means another book now.
                if message:
                    await message.reply_text(t("old_link"))
            else:
                # Pretend user ran "/get <index>" or "/info <index>"
                context.args = [str(index)]
                if kind == "get":
                    await pickfmt(update, context)
                else:
                    await info_cmd(update, context)

            if message:
                try:
                    await message.delete()
                except TelegramError:
                    pass
            return

        if arg.startswith(("get_", "info_")):
            if message:
                await message.reply_text(t("bad_link"))
            return

    # Normal /start without deep-link: keep behaviour as-is
    await help_cmd(update, context)


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return

    help_text = t("help", mark=t("withdrawn_mark"))

    await message.reply_text(
        f"<pre>{html.escape(help_text)}</pre>",
        parse_mode=ParseMode.HTML,
    )


def _cached_matches(key: tuple[int, int] | None):
    """The user's last search results, or None; drops every list unused for an hour."""
    now = time.monotonic()
    for k, used in list(MATCH_USED.items()):
        if now - used > MATCH_CACHE_TTL_SECONDS:
            del MATCH_USED[k]
            MATCH_CACHE.pop(k, None)
    cached = MATCH_CACHE.get(key) if key is not None else None
    if cached is not None:
        MATCH_USED[key] = now
    return cached


def _cache_matches(key: tuple[int, int], cached: tuple[list[dict], bool, str]) -> None:
    _cached_matches(None)  # drop the expired lists of other users
    MATCH_CACHE[key] = cached
    MATCH_USED[key] = time.monotonic()


def _cache_key_from_update(update: Update) -> tuple[int, int] | None:
    chat = update.effective_chat
    user = update.effective_user
    if chat is None or user is None:
        return None
    return (chat.id, user.id)


def _fit_escaped(plain: str, budget: int) -> str:
    """
    Return the longest prefix of `plain` whose html.escape() form fits
    within `budget` characters. Trimming must account for escaping because
    html.escape can expand text up to 6x (e.g. ' -> &#x27;).
    """
    if budget <= 0:
        return ""
    if len(html.escape(plain)) <= budget:
        return plain
    lo, hi = 0, len(plain)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(html.escape(plain[:mid])) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return plain[:lo]


async def _send_with_one_retry(send) -> None:
    """
    Run `send` once; on a Telegram flood pause or a network error, wait
    and run it once more (a timeout may mean the message did arrive: a
    repeated message is better than a lost one). BadRequest is re-raised
    untouched: Telegram refused the message itself, a retry cannot help.
    A failure of the retry propagates to the caller's own handling.
    """
    try:
        await send()
    except BadRequest:
        raise
    except RetryAfter as e:
        await asyncio.sleep(e.retry_after)
        await send()
    except NetworkError:
        await asyncio.sleep(SEND_RETRY_DELAY_SECONDS)
        await send()


async def _send_html_chunk(message, text_html: str, reply_markup=None) -> None:
    """
    Send one HTML message of a result list. Never slices HTML markup: if
    a chunk is somehow over Telegram's hard limit (a bug elsewhere), fall
    back to plain text instead of corrupting entities/tags.

    Sends go through _send_with_one_retry (a long list takes many minutes
    to send). If the list still breaks off, the user is told that it is
    incomplete.
    """
    text, kwargs = text_html, {"parse_mode": ParseMode.HTML}
    if len(text_html) > TELEGRAM_MAX_MESSAGE_LEN:
        logger.error(
            "HTML chunk unexpectedly over hard limit (%d chars); sending as plain text",
            len(text_html),
        )
        text, kwargs = html.unescape(text_html)[: TELEGRAM_MAX_MESSAGE_LEN - 1], {}

    async def send() -> None:
        await message.reply_text(
            text, disable_web_page_preview=True, reply_markup=reply_markup, **kwargs
        )

    try:
        await _send_with_one_retry(send)
    except TelegramError:
        try:
            await message.reply_text(t("list_broken"))
        except TelegramError:
            pass
        raise


async def send_long_text(message, text: str) -> None:
    """
    Send plain text, chunked so that every message (including the
    continuation prefix on follow-up chunks) stays within Telegram's limit.

    Sends go through _send_with_one_retry like every other listing, so a
    flood pause or a network blip does not cut /info and /compare output
    silently. A chunk that still fails after its retry is announced to
    the user before the error propagates (like _send_html_chunk does).
    """
    limit = TELEGRAM_MAX_MESSAGE_LEN
    continuation = t("continuation")
    try:
        if len(text) <= limit:
            await _send_with_one_retry(lambda: message.reply_text(text))
            return

        rest_limit = max(100, limit - len(continuation))
        pos = 0
        first = True
        while pos < len(text):
            take = limit if first else rest_limit
            payload = text[pos : pos + take]
            if not first:
                payload = continuation + payload
            await _send_with_one_retry(lambda: message.reply_text(payload))
            pos += take
            first = False
    except TelegramError:
        try:
            await message.reply_text(t("output_broken"))
        except TelegramError:
            pass
        raise


async def send_matches_list(
    message,
    matches: list[dict],
    truncated: bool,
    search_id: str,
    header_prefix: str,
    start: int = 0,
) -> None:
    """
    Send matches[start:start + MAX_MATCH_DISPLAY], numbered as in the whole
    list; when more follow, the last message gets a "next" button for them.
    """
    total_matches = len(matches)
    end = min(start + MAX_MATCH_DISPLAY, total_matches)
    continuation = t("continuation")
    withdrawn_mark = t("withdrawn_mark")

    # Per-line HTML budget: leaves room for the continuation prefix and
    # for the link markup, so that no message can exceed Telegram's limits
    # even after HTML escaping (which can expand text up to 6x).
    line_budget = max(120, TELEGRAM_MAX_MESSAGE_LEN - len(continuation) - 80)

    lines: list[str] = []
    for idx, rec in enumerate(matches[start:end], start=start + 1):
        author = rec.get("author") or "<?>"
        title = rec.get("title") or "<?>"
        ext = (rec.get("ext") or "").strip() or "<?>"

        # Base text WITHOUT index – index will be a clickable link
        base_plain = f"{author} — {title}"
        ext_disp = ext if len(ext) <= 24 else ext[:23] + "…"
        # Editions of one book often differ only in language: show it.
        lang = (rec.get("lang") or "").strip()[:8]
        lang_html = f"{html.escape(lang)} " if lang else ""
        mark_html = f" · {html.escape(withdrawn_mark)}" if rec.get("withdrawn") else ""

        # Deep-link for /info
        info_deeplink = f"https://t.me/{BOT_USERNAME}?start=info_{search_id}_{idx}"
        index_html = f'<a href="{html.escape(info_deeplink)}">{idx})</a>'

        # Deep-link for /get on the extension, if we know it
        if ext != "<?>":
            get_deeplink = f"https://t.me/{BOT_USERNAME}?start=get_{search_id}_{idx}"
            ext_html = (
                f'[{lang_html}<a href="{html.escape(get_deeplink)}">'
                f"{html.escape(ext_disp)}</a>{mark_html}]"
            )
        else:
            ext_html = f"[{lang_html}{html.escape(ext_disp)}{mark_html}]"

        fixed_len = len(index_html) + len(ext_html) + 2
        base_html = html.escape(
            _fit_escaped(base_plain, line_budget - fixed_len)
        )
        line_html = f"{index_html} {base_html} {ext_html}"

        lines.append(line_html)

    header_plain = f"{header_prefix} ({total_matches}"
    if truncated:
        header_plain += t("list_truncated", limit=MAX_MATCH_COLLECT)
    header_plain += ").\n"
    if start > 0 or end < total_matches:
        header_plain += t("list_range", first=start + 1, last=end)

    header = html.escape(header_plain)

    first_chunk = True
    current = header

    for line in lines:
        # Continuation chunks must additionally fit the continuation prefix.
        budget = (
            TELEGRAM_MAX_MESSAGE_LEN
            if first_chunk
            else TELEGRAM_MAX_MESSAGE_LEN - len(continuation)
        )
        candidate = current + line + "\n"

        if len(candidate) > budget and current.strip():
            text_to_send = current if first_chunk else continuation + current

            await _send_html_chunk(message, text_to_send)
            if SEARCH_RESULTS_MESSAGE_DELAY_SECONDS > 0:
                await asyncio.sleep(SEARCH_RESULTS_MESSAGE_DELAY_SECONDS)
            first_chunk = False
            current = line + "\n"
        else:
            current = candidate

    if current.strip():
        text_to_send = current if first_chunk else continuation + current
        markup = None
        if end < total_matches:
            markup = InlineKeyboardMarkup([[InlineKeyboardButton(
                t("next_button", count=min(MAX_MATCH_DISPLAY, total_matches - end)),
                callback_data=f"next:{search_id}:{end}",
            )]])
        await _send_html_chunk(message, text_to_send, markup)


def dedupe_and_sort_matches(matches: list[dict]) -> list[dict]:
    """
    Collapse duplicates and sort for nicer display.

    Records that point to the same book file (same library directory,
    container and LIBID) are one book; without both a container and a
    LIBID only truly identical records (same INPX, index file and fields)
    are. The first one seen is kept.

    Then sort results to make similar items cluster together.
    """
    seen: set[tuple] = set()
    deduped_physical: list[dict] = []
    for rec in matches:
        folder = (rec.get("container_relpath") or "").strip()
        lib_id = (rec.get("lib_id") or "").strip()
        if folder and lib_id:
            # The INPX directory keeps unrelated libraries apart: the same
            # archive name and id elsewhere is a different book.
            key = (
                os.path.dirname(rec.get("inpx_path") or ""),
                folder.casefold(),
                lib_id.casefold(),
            )
        else:
            key = (
                rec.get("inpx_path"),
                rec.get("index_inner_name"),
                tuple(rec.get("fields") or []),
            )
        if key in seen:
            continue
        seen.add(key)
        deduped_physical.append(rec)

    # --- Final sort: author → title → ext → container path → INPX name → lib_id ---
    def sort_key(r: dict) -> tuple:
        author = (r.get("author") or "").casefold()
        title = (r.get("title") or "").casefold()
        ext = (r.get("ext") or "").casefold()
        rel = (r.get("container_relpath") or "").casefold()
        inpx_name = os.path.basename(r.get("inpx_path") or "").casefold()
        lib_id = (r.get("lib_id") or "").casefold()
        # Books taken off their library's site after the other editions.
        withdrawn = bool(r.get("withdrawn"))
        return (author, title, withdrawn, ext, rel, inpx_name, lib_id)

    deduped_physical.sort(key=sort_key)
    return deduped_physical


async def check_inpx(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Search for a pattern inside the contents of all configured .inpx archives.

    - Case-insensitive substring search on raw INPX lines
    - Multiple words act as an AND filter (all must be present)
    - If 0 matches: reply 'not found'
    - If ≥1 matches: list author/title/ext, do NOT send any book
      and store matches in cache for /get
    """
    message = update.effective_message
    if message is None:
        return

    # context.args is None only for plain text messages (no command).
    if context.args is not None:
        args = list(context.args)
    else:
        args = (message.text or "").split()

    if not args:
        await message.reply_text(t("find_empty_query"))
        return

    # The flag works anywhere in the query: only as the last word it used
    # to silently become a NOT-token of the search itself.
    show_all = any(a.lower() in ("--all", "+all") for a in args)
    if show_all:
        args = [a for a in args if a.lower() not in ("--all", "+all")]

    if not args:
        await message.reply_text(t("find_usage"))
        return

    pattern = " ".join(args)

    # Negative-only queries ("just -something") would match nearly the
    # whole catalog.
    positive_tokens, _negative_tokens = inpx_common.tokenize_query(pattern)
    if not positive_tokens:
        await message.reply_text(t("find_need_positive"))
        return

    await _search_and_reply(update, message, pattern, show_all, scan=False)


async def _search_and_reply(update: Update, message, pattern: str, show_all: bool,
                            scan: bool) -> None:
    """
    Run a /find search and send its results. With scan=False a search the
    index cannot answer is not run: the user is told why and chooses with
    two buttons whether to scan the catalogs instead (see scan_callback).
    """
    # A missing catalog (disk not mounted) or an unreadable one (e.g.
    # being replaced on disk right now) is not "not found" — the check
    # below is False for both. It opens every catalog, so it runs in a
    # worker thread like every other catalog read; a stalled network
    # mount must not freeze the whole bot.
    missing = await asyncio.to_thread(_missing_catalogs)
    if len(missing) == len(INPX_FILES):
        await message.reply_text(t("catalog_unavailable"))
        return

    # A pasted long text must still fit into one message.
    shown = pattern if len(pattern) <= 200 else pattern[:199] + "…"
    partial = t("partial_catalog", names=", ".join(missing)) if missing else ""
    await message.reply_text(partial + t("searching", query=shown))

    found = await asyncio.to_thread(
        search_in_inpx_records, pattern, MAX_MATCH_COLLECT, scan=scan
    )
    key = _cache_key_from_update(update)
    if found is None:
        # The scan takes seconds to minutes and lists books by other rules
        # (see search_in_inpx_records): the user decides.
        positive, _ = inpx_common.tokenize_query(pattern)
        short = all(len(w) < search_index.MIN_INDEXED_LEN for w in positive)
        token = secrets.token_hex(4)
        if key is not None:
            PENDING_SCAN[key] = (token, pattern, show_all)
        markup = InlineKeyboardMarkup([[
            InlineKeyboardButton(t("scan_proceed"), callback_data=f"scan:go:{token}"),
            InlineKeyboardButton(t("scan_cancel"), callback_data=f"scan:no:{token}"),
        ]])
        await message.reply_text(
            t("scan_short_words" if short else "scan_no_index") + t("scan_slow"),
            reply_markup=markup,
        )
        return
    matches, truncated, failed = found

    # A catalog that broke during the scan (e.g. overwritten in place) or
    # vanished after the availability check must not make a partial result
    # look complete. The availability check above already named the files
    # in `missing`; they are not reported twice.
    failed = [name for name in failed if name not in missing]
    if failed:
        await message.reply_text(t("catalog_read_failed", names=", ".join(failed)))

    if not matches:
        # Typed /get n must not reach back into an older search.
        markup = None
        if key is not None:
            MATCH_CACHE.pop(key, None)
            buttons = []
            if LLM_CONFIG is not None or aa_fallback.SWARMHOLLER_DIR:
                token = secrets.token_hex(4)
                PENDING_ASK[key] = (token, pattern)
                if LLM_CONFIG is not None:
                    buttons.append(InlineKeyboardButton(
                        t("ask_ai_button"), callback_data=f"ask_llm:{token}"))
                if aa_fallback.SWARMHOLLER_DIR:
                    buttons.append(InlineKeyboardButton(
                        t("aa_search_button"), callback_data=f"aafind:{token}"))
                markup = InlineKeyboardMarkup([buttons])
        await message.reply_text(t("not_found"), reply_markup=markup)
        return

    matches = dedupe_and_sort_matches(matches)
    total_matches = len(matches)

    search_id = secrets.token_hex(4)
    if key is not None:
        _cache_matches(key, (matches, truncated, search_id))

    if total_matches > CHECK_CONFIRM_THRESHOLD and not show_all:

        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        text=t("show_all_button"),
                        callback_data=f"next:{search_id}:0",
                    )
                ]
            ]
        )

        await message.reply_text(
            # A cut search's count is only a lower bound.
            t("found_many", total=f"{total_matches}+" if truncated else total_matches),
            reply_markup=keyboard,
        )
        return

    await send_matches_list(
        message=message,
        matches=matches,
        truncated=truncated,
        search_id=search_id,
        header_prefix=t("header_matches"),
    )


async def _take_button(update: Update):
    """
    Accept a tap on one of our inline buttons and remove the button.
    Returns the message it was attached to, or None when the tap must be
    ignored (no access, message too old, or a second tap that raced the
    first one).
    """
    query = update.callback_query
    user = query.from_user if query else None
    if not user or user.id not in ALLOWED_USER_IDS:
        if query:
            try:
                await query.answer(t("no_access"), show_alert=True)
            except TelegramError:
                pass
        return None

    # Old/inaccessible messages: query.message is None and we cannot
    # reply into the chat, so answer the callback itself.
    message = query.message
    if message is None:
        try:
            await query.answer(
                t("message_too_old"),
                show_alert=True,
            )
        except TelegramError:
            pass
        return None

    try:
        await query.answer()
    except TelegramError:
        pass

    # One action per button: a second tap that raced the first finds the
    # button already gone (Telegram answers BadRequest) and stops here.
    try:
        await query.edit_message_reply_markup(reply_markup=None)
    except BadRequest:
        return None
    except TelegramError:
        pass  # the action still matters more than the button
    return message


async def next_results_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    "next:<search id>:<start>": the "next" button under a list cut at
    MAX_MATCH_DISPLAY, and with start 0 the "show all" button of a long search.
    """
    message = await _take_button(update)
    if message is None:
        return
    key = _cache_key_from_update(update)
    cached = _cached_matches(key)
    _, search_id, start = ((update.callback_query.data or "") + "::").split(":")[:3]
    # A button from an older search must not page through a newer one.
    if not cached or cached[2] != search_id or not (start.isascii() and start.isdigit()) \
            or not 0 <= int(start) < len(cached[0]):
        await message.reply_text(t("results_unavailable"))
        return
    matches, truncated, _ = cached
    await send_matches_list(message, matches, truncated=truncated, search_id=search_id,
                            header_prefix=t("header_matches"), start=int(start))


def _ask_search(query: str) -> tuple[list[dict], bool]:
    """The catalog search as /ask's model sees it (runs in a worker thread):
    (records, truncated)."""
    # shortcut: catalogs that failed to read are left out silently here; the
    # model just sees fewer records. Tell the user if that ever matters.
    matches, truncated, _ = search_in_inpx_records(query, LLM_SEARCH_COLLECT)
    return dedupe_and_sort_matches(matches), truncated


async def run_ask(message, key: tuple[int, int] | None, request: str) -> None:
    """Answer a free-form request with the LLM (see llm_search.py)."""
    if LLM_CONFIG is None:
        await message.reply_text(t("ask_not_configured"))
        return
    if key is None:
        return
    if key in ASK_BUSY:
        await message.reply_text(t("ask_busy"))
        return
    ASK_BUSY.add(key)
    try:
        if len(request) > LLM_MAX_REQUEST_CHARS:
            await message.reply_text(t("ask_cut", limit=LLM_MAX_REQUEST_CHARS))
        status = await message.reply_text(t("ask_thinking"))
        started = time.monotonic()
        steps: list[str] = []

        async def show() -> None:
            lines = [t("ask_thinking_elapsed", seconds=int(time.monotonic() - started))]
            lines += steps[-ASK_STATUS_STEPS:]
            try:
                await status.edit_text("\n".join(lines)[:TELEGRAM_MAX_MESSAGE_LEN])
            except TelegramError:
                pass  # progress is cosmetic

        async def progress(text: str) -> None:
            steps.append(text if len(text) <= 300 else text[:299] + "…")
            await show()

        async def tick() -> None:
            # Most of the wait is the model thinking between steps: keep the
            # chat's "typing…" and the elapsed time moving meanwhile.
            while True:
                try:
                    await message.reply_chat_action(ChatAction.TYPING)
                except TelegramError:
                    pass
                await asyncio.sleep(ASK_TICK_SECONDS)
                await show()

        ticker = asyncio.create_task(tick())
        try:
            async with asyncio.timeout(LLM_CONFIG.timeout_seconds):
                async with httpx.AsyncClient() as client:
                    result = await llm_search.run(
                        request[:LLM_MAX_REQUEST_CHARS], LLM_CONFIG, client,
                        _ask_search, progress,
                        aa_fallback.search if aa_fallback.SWARMHOLLER_DIR else None,
                    )
        except TimeoutError:
            await message.reply_text(t("ask_timeout"))
            return
        except llm_search.LLMError as e:
            await message.reply_text(t("ask_failed", error=e))
            return
        finally:
            ticker.cancel()
            try:
                await status.delete()
            except TelegramError:
                pass

        used = result.usage
        logger.info(
            "/ask done in %.1f s: %d model calls, %d web searches, %d input tokens "
            "(%d cached), %d output tokens%s, %d records",
            time.monotonic() - started, used.calls, used.web_searches, used.input,
            used.cached, used.output,
            f", ~${used.cost(LLM_CONFIG.prices):.4f}" if LLM_CONFIG.prices else "",
            len(result.records) + result.dropped,
        )

        text = result.answer or t("ask_no_text")
        if result.dropped:
            total = len(result.records) + result.dropped
            text += t("ask_dropped", shown=len(result.records), total=total)
        if result.external:
            text += t("ask_external") + "\n".join(
                f"• {title} — {url}" for title, url in result.external
            )
        if not result.records:
            # Like an empty /find: typed /get n must not reach back into an older search.
            MATCH_CACHE.pop(key, None)
        await send_long_text(message, text)
        if result.annas:
            await _aa_queue_picked(message, key, result.annas)
        if result.records:
            search_id = secrets.token_hex(4)
            _cache_matches(key, (result.records, False, search_id))
            await send_matches_list(
                message,
                result.records,
                truncated=False,
                search_id=search_id,
                header_prefix=t("header_picked"),
            )
    finally:
        ASK_BUSY.discard(key)


async def ask_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return
    request = " ".join(context.args or []).strip()
    if not request:
        await message.reply_text(t("ask_usage"))
        return
    await run_ask(message, _cache_key_from_update(update), request)


# Set by the Anna's Archive worker (see aa_worker) so enqueues can wake it.
AA_WAKE: asyncio.Event | None = None
# The worker task. Deliberately NOT an application.create_task:
# Application.stop() awaits those, and the worker would hold every
# shutdown hostage; post_shutdown cancels it instead.
_AA_WORKER_TASK: asyncio.Task | None = None
# The job the worker is fetching right now (see aa_worker): /queue shows
# it separately because a running transfer can no longer be cancelled.
_AA_CURRENT: dict | None = None


def _aa_enqueue(key: tuple[int, int], hit: dict) -> str | None:
    """Queue one archive hit for the background fetch; None, or why not."""
    return aa_fallback.enqueue({
        "md5": hit.get("md5") or "",
        "source_id": hit.get("source_id") or "",
        "btih": hit.get("btih") or "",
        "title": hit.get("title") or hit.get("md5") or "",
        "author": hit.get("author") or "",
        "ext": (hit.get("ext") or "").lstrip(".").lower(),
        "chat_id": key[0],
        "user_id": key[1],
    })


async def _aa_queue_picked(message, key: tuple[int, int], records: list[dict]) -> None:
    """Queue the archive records the model picked; tell the user what to expect."""
    queued = full = 0
    for hit in records:
        if _aa_enqueue(key, hit):
            full += 1
        else:
            queued += 1
    if queued:
        if AA_WAKE is not None:
            AA_WAKE.set()
        await message.reply_text(t("aa_queued", count=queued))
    if full:
        await message.reply_text(t("aa_queue_full"))


async def aa_worker(application: Application) -> None:
    """Fetch queued Anna's Archive books one at a time, forever."""
    global AA_WAKE
    AA_WAKE = asyncio.Event()
    # Fill the seeder-count cache once before the first job (fetch()
    # refreshes it again whenever it goes stale), and drop the partial
    # files of fetches an earlier shutdown killed: a retried job
    # re-downloads.
    await asyncio.to_thread(aa_fallback.refresh_health)
    await asyncio.to_thread(aa_fallback.cleanup_downloads)
    try:
        while True:
            job = aa_fallback.take()
            if job is None:
                await AA_WAKE.wait()
                AA_WAKE.clear()
                continue
            global _AA_CURRENT
            _AA_CURRENT = job
            try:
                try:
                    await _aa_run_job(application.bot, job)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # Drop the job: one that crashes the worker (the user
                    # blocked the bot, so even the "fetching" note is
                    # Forbidden; a damaged queue entry) would otherwise
                    # retry in a hot loop forever and wedge the queue for
                    # everyone.
                    logger.exception("Anna's Archive job crashed; dropping it")
                aa_fallback.done(job)
            finally:
                _AA_CURRENT = None
    except asyncio.CancelledError:
        raise  # a job in flight stays queued; the next start retries it
    except Exception:
        # The queue file itself broke (state disk full or failing). The
        # task is referenced forever, so an escaping exception would die
        # as "never retrieved" without a line in the journal: stop
        # loudly instead; a restart resumes with the queue as it was.
        logger.exception("Anna's Archive worker stopped")


async def _aa_run_job(bot, job: dict) -> None:
    """One queued book: fetch it, then deliver it in the user's language."""
    chat_id, user_id = job["chat_id"], job["user_id"]
    title = job.get("title") or job.get("md5") or "book"
    token = i18n.LANG.set(i18n.USER_LANG.get(user_id, i18n.DEFAULT_LANG))
    try:
        await bot.send_message(chat_id, t("aa_fetching", title=title))
        try:
            path = await asyncio.to_thread(aa_fallback.fetch, job)
        except RuntimeError as e:
            await bot.send_message(chat_id, t("aa_failed", title=title, reason=str(e)))
            return
        try:
            await _aa_send_file(bot, chat_id, job, path)
        finally:
            # The md5-named file is a cache; a later request just refetches.
            with contextlib.suppress(OSError):
                os.remove(path)
    finally:
        i18n.LANG.reset(token)


async def _aa_send_file(bot, chat_id: int, job: dict, path: str) -> None:
    title = job.get("title") or "book"
    ext = (job.get("ext") or "").lstrip(".").lower()
    size = os.path.getsize(path)
    if size > TELEGRAM_DOC_LIMIT_BYTES:
        await bot.send_message(chat_id, t("aa_failed", title=title,
                                          reason=_too_big_text(size)))
        return
    # A big book can arrive while /get holds the upload budget: wait like a
    # patient request instead of failing a transfer that took minutes.
    charge = None
    for _ in range(20):  # ~10 minutes
        charge = UPLOAD_MEMORY_BUDGET.try_reserve(size)
        if charge is not None:
            break
        await asyncio.sleep(30)
    if charge is None:
        await bot.send_message(chat_id, t("aa_failed", title=title,
                                          reason=t("upload_busy")))
        return
    try:
        with open(path, "rb") as f:
            data = await asyncio.to_thread(f.read)
        filename = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", title).strip() or job["md5"]
        if ext and not filename.endswith("." + ext):
            filename += "." + ext
        caption = build_safe_caption(
            t("caption_annas"),
            {"author": job.get("author") or "", "title": title, "ext": ext},
        )
        try:
            await _send_with_one_retry(lambda: bot.send_document(
                chat_id=chat_id, document=data, filename=filename, caption=caption))
        except TelegramError:
            with contextlib.suppress(TelegramError):
                await bot.send_message(chat_id, t("aa_failed", title=title,
                                                  reason=t("send_failed")))
    finally:
        UPLOAD_MEMORY_BUDGET.release(charge)


async def aa_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /aa <words> — search Anna's Archive without the AI. Same query rules as
    /find (words AND-ed, -word NOT); the listed hits each get a button that
    queues them for the background BitTorrent fetch.
    """
    message = update.effective_message
    if message is None:
        return
    if not aa_fallback.SWARMHOLLER_DIR:
        await message.reply_text(t("aa_not_configured"))
        return
    # CommandHandler always supplies args (an empty list at worst).
    args = list(context.args or [])
    if not args:
        await message.reply_text(t("aa_usage"))
        return
    pattern = " ".join(args)
    positive, _ = inpx_common.tokenize_query(pattern)
    if not positive:
        await message.reply_text(t("find_need_positive"))
        return
    await _aa_search_and_reply(update, message, pattern)


async def _aa_search_and_reply(update: Update, message, pattern: str) -> None:
    """Run one archive search and list its hits with numbered fetch buttons."""
    shown_q = pattern if len(pattern) <= 200 else pattern[:199] + "…"
    await message.reply_text(t("aa_searching", query=shown_q))
    hits = await asyncio.to_thread(aa_fallback.search, pattern) or []
    if not hits:
        await message.reply_text(t("not_found"))
        return
    shown = hits[:AA_DISPLAY]
    lines = [t("aa_hits_header", total=len(hits))
             + (t("aa_truncated", count=len(shown)) if len(hits) > len(shown) else "")]
    # One message holds the whole list and its buttons: every line gets a
    # share of the message budget, so no button can point at a line the
    # limit cut off.
    per_line = max(80, (TELEGRAM_MAX_MESSAGE_LEN - 200) // len(shown))
    for n, hit in enumerate(shown, 1):
        author = (hit.get("author") or "").strip() or "<?>"
        title = (hit.get("title") or "").strip() or "<?>"
        ext = (hit.get("ext") or "").strip() or "?"
        author = author[:per_line // 3]
        title = title[:max(20, per_line - len(author) - len(ext) - 8)]
        # ☠: the live scrape shows no seeders for that hit's torrent.
        lines.append(f"{n}. {author} — {title} [{ext[:12]}]"
                     + (" ☠" if hit.get("seeds") == 0 else ""))
    token = secrets.token_hex(4)
    key = _cache_key_from_update(update)
    if key is not None:
        AA_HITS[key] = (token, shown)
    buttons = [InlineKeyboardButton(str(n), callback_data=f"aa:{token}:{n}")
               for n in range(1, len(shown) + 1)]
    markup = InlineKeyboardMarkup(
        [buttons[i:i + 5] for i in range(0, len(buttons), 5)])
    await _send_with_one_retry(lambda: message.reply_text(
        "\n".join(lines)[:TELEGRAM_MAX_MESSAGE_LEN], reply_markup=markup))


async def aa_search_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The "Anna's Archive" button under an empty /find: the same words."""
    message = await _take_button(update)
    if message is None:
        return
    key = _cache_key_from_update(update)
    pending = PENDING_ASK.get(key) if key is not None else None
    token = (update.callback_query.data or "").partition(":")[2]
    if not pending or pending[0] != token:
        await message.reply_text(t("ask_stale"))
        return
    await _aa_search_and_reply(update, message, pending[1])


async def aa_pick_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """"aa:<token>:<n>": queue that hit of the last /aa search."""
    message = await _take_button(update)
    if message is None:
        return
    key = _cache_key_from_update(update)
    pending = AA_HITS.get(key) if key is not None else None
    _, token, n = ((update.callback_query.data or "") + "::").split(":")[:3]
    if not pending or pending[0] != token or not (n.isascii() and n.isdigit()) \
            or not 1 <= int(n) <= len(pending[1]):
        # isascii too: "①".isdigit() is True but int("①") raises, and a
        # forged callback must get this reply, not an error handler.
        await message.reply_text(t("ask_stale"))
        return
    if _aa_enqueue(key, pending[1][int(n) - 1]):
        await message.reply_text(t("aa_queue_full"))
        return
    if AA_WAKE is not None:
        AA_WAKE.set()
    await message.reply_text(t("aa_queued", count=1))


def _queue_title(job: dict) -> str:
    return (job.get("title") or job.get("md5") or "book")[:80]


async def queue_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/queue — the user's Anna's Archive requests; /queue cancel <n>
    removes one before its transfer starts."""
    message = update.effective_message
    if message is None:
        return
    if not aa_fallback.SWARMHOLLER_DIR:
        await message.reply_text(t("aa_not_configured"))
        return
    args = list(context.args or [])
    if args and args[0].lower() == "cancel":
        await _queue_cancel(message, update.effective_user.id, args[1:])
        return
    jobs = aa_fallback.user_jobs(update.effective_user.id, _AA_CURRENT)
    lines = [t("queue_header")]
    if _AA_CURRENT is not None:
        lines.append(t("queue_now", title=_queue_title(_AA_CURRENT)))
    if not jobs:
        lines.append(t("queue_empty"))
    else:
        lines.append(t("queue_yours"))
        lines += [t("queue_entry", n=n, title=_queue_title(job))
                  for n, job in enumerate(jobs, 1)]
        lines.append(t("queue_hint"))
    await message.reply_text("\n".join(lines)[:TELEGRAM_MAX_MESSAGE_LEN])


async def _queue_cancel(message, user_id: int, args: list[str]) -> None:
    if not args:
        await message.reply_text(t("queue_hint"))
        return
    index = _parse_index(args[0])
    jobs = aa_fallback.user_jobs(user_id, _AA_CURRENT)
    if index is None or not 1 <= index <= len(jobs):
        await message.reply_text(t("queue_no_such", n=args[0][:20]))
        return
    job = jobs[index - 1]
    if aa_fallback.cancel(job):
        await message.reply_text(t("queue_cancelled", title=_queue_title(job)))
    else:
        await message.reply_text(t("queue_gone"))


async def ask_llm_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The "ask the AI" button under an empty /find: same query, via /ask."""
    message = await _take_button(update)
    if message is None:
        return
    key = _cache_key_from_update(update)
    pending = PENDING_ASK.get(key) if key is not None else None
    token = (update.callback_query.data or "").partition(":")[2]
    if not pending or pending[0] != token:
        await message.reply_text(t("ask_stale"))
        return
    del PENDING_ASK[key]
    await run_ask(message, key, pending[1])


async def scan_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The "search anyway" / "cancel" buttons of a /find the index could not answer."""
    message = await _take_button(update)
    if message is None:
        return
    key = _cache_key_from_update(update)
    pending = PENDING_SCAN.get(key) if key is not None else None
    # "scan:go:<token>" or "scan:no:<token>"
    _, choice, token = ((update.callback_query.data or "") + "::").split(":")[:3]
    if not pending or pending[0] != token:
        await message.reply_text(t("ask_stale"))
        return
    del PENDING_SCAN[key]
    if choice != "go":
        await message.reply_text(t("scan_cancelled"))
        return
    _, pattern, show_all = pending
    async with _admit_expensive_operation(update, message) as admitted:
        if not admitted:
            return
        await _search_and_reply(update, message, pattern, show_all, scan=True)


async def _last_matches(update: Update, message, *indexes: int) -> list[dict] | None:
    """
    The user's last search results for /get, /info and /compare, or None
    after telling the user why these 1-based indexes cannot be used.
    """
    key = _cache_key_from_update(update)
    cached = _cached_matches(key)
    if cached is None:
        await message.reply_text(t("search_first"))
        return None
    matches = cached[0]
    if not all(1 <= i <= len(matches) for i in indexes):
        await message.reply_text(t("no_such_index", total=len(matches)))
        return None
    return matches


async def _send_open_file(message, file, size: int, filename: str,
                          caption: str) -> bool:
    """
    Buffer and upload one open file after reserving both expected in-memory
    copies. Return False without reading when the aggregate budget is busy.
    """
    charge = UPLOAD_MEMORY_BUDGET.try_reserve(size)
    if charge is None:
        await message.reply_text(t("upload_busy"))
        return False
    try:
        data = await asyncio.to_thread(file.read)
        await _send_with_one_retry(
            lambda: message.reply_document(
                document=data, filename=filename, caption=caption
            )
        )
        return True
    finally:
        UPLOAD_MEMORY_BUDGET.release(charge)


@contextlib.asynccontextmanager
async def _status_message(message, text: str):
    """A short note that the request is being worked on, removed when it
    is done: a big retrieval would otherwise be silent for the minutes a
    multi-hundred-MB send takes."""
    status = await message.reply_text(text)
    try:
        yield status
    finally:
        try:
            await status.delete()
        except TelegramError:
            pass


async def _elapsed_ticker(status, text):
    """Add elapsed seconds to a status message while a long send runs."""
    started = time.monotonic()
    while True:
        await asyncio.sleep(SEND_PROGRESS_SECONDS)
        try:
            await status.edit_text(text(seconds=int(time.monotonic() - started)))
        except TelegramError:
            pass  # progress is cosmetic


async def _send_temp_file(message, path: str, filename: str, caption: str,
                          fail_text: str, status=None) -> None:
    """
    Upload a temp file as a document and delete it, whatever happens.
    Refuses what Telegram would reject as too big. The file is read in a
    worker thread (PTB would read a file object on the event loop and
    freeze every other user), and the send is retried once like every send.
    With a `status` message it becomes "Sending (<size>)…" and gains the
    elapsed seconds every SEND_PROGRESS_SECONDS while the send runs.
    """
    ticker = None
    try:
        size = os.path.getsize(path)
        if size > TELEGRAM_DOC_LIMIT_BYTES:
            await message.reply_text(_too_big_text(size))
            return
        if status is not None:
            try:
                await status.edit_text(t("get_status_send", size=format_mb(size)))
            except TelegramError:
                pass
            ticker = asyncio.create_task(_elapsed_ticker(
                status,
                lambda seconds: t(
                    "get_status_send_elapsed", size=format_mb(size), seconds=seconds
                ),
            ))
        with open(path, "rb") as f:
            await _send_open_file(message, f, size, filename, caption)
    except Exception as e:
        logger.error("Failed to send %s as %s: %s", path, filename, e)
        await message.reply_text(fail_text)
    finally:
        if ticker is not None:
            ticker.cancel()
        with contextlib.suppress(OSError):
            os.remove(path)


@_limit_expensive_operation
async def pickfmt(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return

    if not context.args:
        await message.reply_text(t("get_usage"))
        return

    # Parse index
    index = _parse_index(context.args[0])
    if index is None:
        await message.reply_text(t("get_index_not_number"))
        return

    # Optional format: one calibre can write (it is also used in a
    # temp-file suffix and in the Telegram caption).
    target_format_arg = context.args[1] if len(context.args) >= 2 else ""
    target_format = target_format_arg.strip().lstrip(".").lower()
    if target_format and target_format not in CONVERT_OUTPUT_FORMATS:
        await message.reply_text(t("get_bad_format"))
        return

    matches = await _last_matches(update, message, index)
    if matches is None:
        return
    match = matches[index - 1]

    # Determine original format from match["ext"]
    orig_ext_raw = (match.get("ext") or "").strip()
    orig_format = orig_ext_raw.lstrip(".").lower()

    if not target_format or target_format == orig_format:
        async with _status_message(
            message, t("get_status_fetch", index=index)
        ) as status:
            # Do not unpack and upload what Telegram will reject anyway: the
            # size check runs inside the extraction, before anything is written.
            try:
                tmp_book_path, send_name = await asyncio.to_thread(
                    extract_book_for_match,
                    match,
                    TELEGRAM_DOC_LIMIT_BYTES,
                )
            except BookTooBigError as e:
                await message.reply_text(_too_big_text(e.size))
                return

            if not tmp_book_path:
                await message.reply_text(t("extract_failed"))
                return

            await _send_temp_file(
                message,
                tmp_book_path,
                send_name,
                build_safe_caption(t("caption_original"), match),
                t("send_failed"),
                status=status,
            )
        return

    # Otherwise: convert to requested format. A request waiting for the lock
    # would hold one of the few update slots and stall every other user.
    async with _status_message(
        message, t("get_status_convert", fmt=target_format.upper())
    ) as status:
        if CONVERT_LOCK.locked():
            await message.reply_text(t("convert_busy"))
            return
        async with CONVERT_LOCK:
            try:
                tmp_out_path, send_name = await asyncio.to_thread(
                    extract_and_convert_to_format,
                    match,
                    target_format,
                    TELEGRAM_DOC_LIMIT_BYTES,
                )
            except BookTooBigError as e:
                # The source alone is over the send limit: refuse before the
                # conversion burns its five minutes of the only conversion slot.
                # (A source under it can still convert into something too big;
                # _send_temp_file catches that after the fact.)
                await message.reply_text(_too_big_text(e.size))
                return

        if not tmp_out_path:
            await message.reply_text(t("convert_failed", fmt=target_format.upper()))
            return

        await _send_temp_file(
            message,
            tmp_out_path,
            send_name,
            build_safe_caption(t("caption_converted", fmt=target_format.upper()), match),
            t("converted_send_failed", fmt=target_format.upper()),
            status=status,
        )


async def random_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Pick one uniformly random book from the whole catalog and send it."""
    message = update.effective_message
    if message is None:
        return

    # Same availability rule as a search: with every catalog missing
    # there is nothing to pick from.
    missing = await asyncio.to_thread(_missing_catalogs)
    if len(missing) == len(INPX_FILES):
        await message.reply_text(t("catalog_unavailable"))
        return

    async with _status_message(message, t("random_status")) as status:
        # The index is the good path: it only holds records whose file
        # is on disk, so an indexed pick is sendable. The catalog read
        # is the fallback for when it cannot serve.
        match = await asyncio.to_thread(
            search_index.random_record, SEARCH_INDEX_PATH, INPX_FILES
        )
        if match is None:
            match = await asyncio.to_thread(_random_match_from_catalogs)
        if match is None:
            await message.reply_text(t("random_failed"))
            return
        try:
            tmp_book_path, send_name = await asyncio.to_thread(
                extract_book_for_match, match, TELEGRAM_DOC_LIMIT_BYTES
            )
        except BookTooBigError as e:
            await message.reply_text(_too_big_text(e.size))
            return
        if not tmp_book_path:
            await message.reply_text(t("extract_failed"))
            return
        await _send_temp_file(
            message,
            tmp_book_path,
            send_name,
            build_safe_caption(t("caption_original"), match),
            t("send_failed"),
            status=status,
        )


async def info_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /info <n> – show all INPX fields for the n-th result from the last search
    and the actual book file size in MB.
    """
    message = update.effective_message
    if message is None:
        return

    if not context.args:
        await message.reply_text(t("info_usage"))
        return

    index = _parse_index(context.args[0])
    if index is None:
        await message.reply_text(t("info_index_not_number"))
        return

    matches = await _last_matches(update, message, index)
    if matches is None:
        return
    match = matches[index - 1]

    fields = match["fields"]

    # Compute size in background (extraction is I/O heavy)
    size_bytes = await asyncio.to_thread(get_book_size_for_match, match)
    size_str = (
        format_mb(size_bytes) if isinstance(size_bytes, int) else t("size_unknown")
    )

    # Build human-readable info text
    lines: list[str] = []
    lines.append(t("info_title"))
    lines.append("")

    inpx_path = match.get("inpx_path") or ""
    # Reading structure.info touches the (large) INPX zip; never block the
    # event loop with it.
    field_names = (
        await asyncio.to_thread(inpx_common.read_inpx_field_names, inpx_path)
        if inpx_path
        else None
    )

    for i, value in enumerate(fields, start=1):
        value = value.strip()
        if not value:
            value = t("empty_value")

        # An empty position gets the translated "Field N" like one past the end.
        if field_names and i <= len(field_names) and field_names[i - 1]:
            label = field_names[i - 1]
        else:
            label = t("field_n", n=i)

        lines.append(f"{label}: {value}")

    lines.append("")
    lines.append(t("info_inpx", value=os.path.basename(match.get("inpx_path") or "<?>")))
    lines.append(t("info_index_file", value=match.get("index_inner_name") or "<?>"))
    lines.append(t("info_container", value=match.get("container_relpath") or "<?>"))
    lines.append(t("info_inner_name", value=match.get("inner_book_name") or "<?>"))
    lines.append(t("info_ext", value=match.get("ext") or "<?>"))
    lines.append("")
    lines.append(t("info_size", value=size_str))
    if match.get("withdrawn"):
        lines.append(t("info_withdrawn"))

    text = "\n".join(lines)

    await send_long_text(message, text)


async def compare_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /compare a b – compare INPX metadata for two results from the last search.
    """
    message = update.effective_message
    if message is None:
        return

    if len(context.args) < 2:
        await message.reply_text(t("compare_usage"))
        return

    idx1 = _parse_index(context.args[0])
    idx2 = _parse_index(context.args[1])
    if idx1 is None or idx2 is None:
        await message.reply_text(t("compare_not_numbers"))
        return

    matches = await _last_matches(update, message, idx1, idx2)
    if matches is None:
        return
    match1 = matches[idx1 - 1]
    match2 = matches[idx2 - 1]

    fields1 = match1.get("fields") or []
    fields2 = match2.get("fields") or []

    if not fields1 and not fields2:
        await message.reply_text(t("compare_no_metadata"))
        return

    inpx1 = match1.get("inpx_path") or ""
    inpx2 = match2.get("inpx_path") or ""

    # Reading structure.info touches the (large) INPX zips; never block
    # the event loop with it.
    async def _names(path: str):
        return (
            # Raw names: an empty position must fall through to the other
            # library's name below, not become a "Field N" placeholder.
            await asyncio.to_thread(inpx_common.read_inpx_field_names, path)
            if path
            else None
        )

    names1, names2 = await asyncio.gather(_names(inpx1), _names(inpx2))

    max_len = max(len(fields1), len(fields2))
    diff_lines: list[str] = []

    for i in range(1, max_len + 1):
        v1 = fields1[i - 1].strip() if i <= len(fields1) else ""
        v2 = fields2[i - 1].strip() if i <= len(fields2) else ""
        if v1 == v2:
            continue

        label = None
        if names1 and i <= len(names1) and names1[i - 1].strip():
            label = names1[i - 1].strip()
        if not label and names2 and i <= len(names2) and names2[i - 1].strip():
            label = names2[i - 1].strip()
        if not label:
            label = t("field_n", n=i)

        if not v1:
            v1 = t("empty_value")
        if not v2:
            v2 = t("empty_value")

        diff_lines.append(f"{label}:")
        diff_lines.append(f"  #{idx1}: {v1}")
        diff_lines.append(f"  #{idx2}: {v2}")
        diff_lines.append("")

    header_lines: list[str] = []
    header_lines.append(t("compare_title", a=idx1, b=idx2))

    def summarize(rec: dict, idx: int) -> None:
        author = rec.get("author") or "<?>"
        title = rec.get("title") or "<?>"
        ext = rec.get("ext") or "<?>"
        inpx_name = os.path.basename(rec.get("inpx_path") or "") or "<?>"
        rel = rec.get("container_relpath") or "<?>"
        inner = rec.get("inner_book_name") or "<?>"
        header_lines.append(f"  #{idx}: {author} — {title} {ext}")
        header_lines.append(t("compare_index", value=inpx_name))
        header_lines.append(t("compare_path", value=rel))
        header_lines.append(t("compare_file", value=inner))

    summarize(match1, idx1)
    summarize(match2, idx2)

    header_lines.append("")

    if not diff_lines:
        header_lines.append(t("compare_no_diff"))
        text = "\n".join(header_lines)
    else:
        header_lines.append(t("compare_diff"))
        header_lines.append("")
        text = "\n".join(header_lines + diff_lines)

    await send_long_text(message, text)


@_limit_expensive_operation
async def export_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /export, /catalog, /dump

    Send all catalog part files from cache as separate documents: exactly
    the part list recorded by the last successful generate_catalog.py
    run, so parts of two generations are never mixed while regeneration
    is in progress.
    """
    message = update.effective_message
    if message is None:
        return

    if not os.path.isdir(CACHE_DIR):
        await message.reply_text(t("export_unavailable"))
        return

    meta = inpx_common.load_catalog_meta(CATALOG_META_PATH) or {}

    all_files = sorted(
        name
        for name in os.listdir(CACHE_DIR)
        if inpx_common.is_catalog_part_name(name)
    )

    # Only the exact part list of the last successful generation: without
    # it the cache may hold a half-built or mixed set of parts.
    parts = meta.get("parts")
    listed = [
        name
        for name in (parts if isinstance(parts, list) else [])
        if isinstance(name, str)
    ]
    part_names = [name for name in listed if name in all_files]

    if not part_names:
        await message.reply_text(t("export_unavailable"))
        return

    with contextlib.ExitStack() as stack:
        # Open every part before sending the first: the catalog job may
        # delete this generation while we send, and an open file stays
        # readable.
        try:
            files = [
                stack.enter_context(open(os.path.join(CACHE_DIR, name), "rb"))
                for name in part_names
            ]
        except OSError:
            await message.reply_text(t("export_updating"))
            return

        total_parts = len(part_names)
        header_msg = t("export_header", total=total_parts)
        if listed and len(part_names) < len(listed):
            # Parts of the current generation went missing (e.g. a
            # manual cache cleanup): say so instead of shipping a
            # silently incomplete catalog.
            header_msg += t("export_incomplete", available=len(part_names), total=len(listed))
        if meta.get("generated_at"):
            header_msg += t("export_generated_at", when=meta["generated_at"])
        await message.reply_text(header_msg)

        for idx, (name, f) in enumerate(zip(part_names, files), start=1):
            size = os.fstat(f.fileno()).st_size
            if size > TELEGRAM_DOC_LIMIT_BYTES:
                await message.reply_text(t(
                    "export_part_too_big", idx=idx, name=name, size=format_mb(size),
                    limit=format_mb(TELEGRAM_DOC_LIMIT_BYTES),
                ))
                continue

            caption = t("export_caption", idx=idx, total=total_parts, size=format_mb(size))

            try:
                # Read off the event loop like pickfmt does; the retry
                # below then re-sends the same bytes. Stop this export if
                # another upload currently owns the memory budget.
                if not await _send_open_file(message, f, size, name, caption):
                    break
            except Exception as e:
                logger.error("Failed to send catalog part %s: %s", name, e)
                await message.reply_text(t("export_part_failed", idx=idx, name=name))


async def use_user_language(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Runs before every handler: t() then speaks the user's language."""
    user = update.effective_user
    i18n.LANG.set(i18n.USER_LANG.get(user.id, i18n.DEFAULT_LANG) if user else i18n.DEFAULT_LANG)


async def lang_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return
    buttons = [
        [InlineKeyboardButton(strings["lang_name"], callback_data=f"lang:{lang}")]
        for lang, strings in i18n.STRINGS.items()
    ]
    await message.reply_text(t("lang_choose"), reply_markup=InlineKeyboardMarkup(buttons))


def _invite_id(user_id: int, inviter: int) -> str:
    """Let user_id in; returns the reply for the inviter."""
    if user_id in ALLOWED_USER_IDS:
        return t("invite_already", who=user_id)
    if len(INVITED) + len(INVITED_HANDLES) >= MAX_INVITED:
        return t("invite_full")
    # Saved before access is granted: an invite that would not survive a
    # restart fails here (OSError -> error_handler) instead of silently.
    _save_invited({**INVITED, user_id: inviter}, INVITED_HANDLES)
    INVITED[user_id] = inviter
    ALLOWED_USER_IDS.add(user_id)
    logger.info("User %s invited user %s", inviter, user_id)
    return t("invite_done", who=user_id)


async def invite_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return
    inviter = update.effective_user.id
    arg = context.args[0] if len(context.args or []) == 1 else ""
    handle = USERNAME_RE.fullmatch(arg)
    if arg.isascii() and arg.isdigit() and len(arg) <= 19 and 0 < int(arg) <= MAX_USER_ID:
        await message.reply_text(_invite_id(int(arg), inviter))
    elif handle:
        name = handle[1].lower()
        if name == (update.effective_user.username or "").lower():
            # A self-invite is never a real grant, only a token to get back
            # in after an operator deletes this user from invited_users.json.
            await message.reply_text(t("invite_already", who="@" + handle[1]))
            return
        if name not in INVITED_HANDLES and len(INVITED) + len(INVITED_HANDLES) >= MAX_INVITED:
            await message.reply_text(t("invite_full"))
            return
        _save_invited(INVITED, {**INVITED_HANDLES, name: INVITED_HANDLES.get(name, inviter)})
        INVITED_HANDLES.setdefault(name, inviter)
        logger.info("User %s invited @%s", inviter, name)
        await message.reply_text(t("invite_handle_done", handle="@" + handle[1]))
    else:
        # Telegram's own contact picker: its answer arrives as users_shared.
        button = KeyboardButton(
            t("invite_pick"),
            request_users=KeyboardButtonRequestUsers(request_id=0, user_is_bot=False, max_quantity=10),
        )
        await message.reply_text(
            t("invite_usage"),
            reply_markup=ReplyKeyboardMarkup([[button]], resize_keyboard=True, one_time_keyboard=True),
        )


async def invite_shared(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    replies = [_invite_id(u.user_id, update.effective_user.id) for u in message.users_shared.users]
    await message.reply_text("\n".join(replies), reply_markup=ReplyKeyboardRemove())


async def claim_invited_handle(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Runs before every handler: an invited @handle becomes its holder's id on first contact."""
    user = update.effective_user
    if user is None or not user.username:
        return
    inviter = INVITED_HANDLES.pop(user.username.lower(), None)
    if inviter is None:
        return
    # inviter == user.id: the holder had invited their own handle before an
    # operator removed them. That is a re-entry token, not a grant: drop it.
    if inviter != user.id and user.id not in ALLOWED_USER_IDS:
        INVITED[user.id] = inviter
        ALLOWED_USER_IDS.add(user.id)
    logger.info("User %s (@%s) took the invite of user %s", user.id, user.username, inviter)
    try:
        _save_invited(INVITED, INVITED_HANDLES)
    except OSError as e:
        # Access holds until restart; the handle is still in the file then.
        logger.warning("Cannot save invited users to %s: %s", INVITED_PATH, e)


async def lang_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = await _take_button(update)
    if message is None:
        return
    lang = (update.callback_query.data or "").partition(":")[2]
    if lang not in i18n.STRINGS:
        return
    i18n.set_user_lang(update.callback_query.from_user.id, lang)
    i18n.LANG.set(lang)
    await message.reply_text(t("lang_set"))


async def log_any_update(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Logging only: never reply from here."""
    user = update.effective_user
    chat = update.effective_chat
    message = update.effective_message
    text = (message.text or message.caption) if message else None

    logger.info(
        "Incoming update: user_id=%s username=%r first_name=%r last_name=%r "
        "chat_id=%s chat_type=%s content_type=%s text_len=%s",
        user.id if user else None,
        user.username if user else None,
        user.first_name if user else None,
        user.last_name if user else None,
        chat.id if chat else None,
        chat.type if chat else None,
        effective_message_type(message) if message else None,
        len(text) if text is not None else None,
    )
    # Full message text only at DEBUG level: journals may be readable by
    # more people than the bot's allowlist.
    if text is not None:
        logger.debug("Incoming message text: %r", text)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Exception while handling an update:", exc_info=context.error)
    # A failed Telegram send was already announced by the sending helper
    # (or the chat is unreachable): a second message would only repeat it.
    if isinstance(context.error, TelegramError):
        return
    # Tell the user, or a failed request looks like a slow one. Strangers get
    # nothing: the logging handler also runs for their updates.
    message = getattr(update, "effective_message", None)
    user = getattr(update, "effective_user", None)
    if message is None or user is None or user.id not in ALLOWED_USER_IDS:
        return
    try:
        await message.reply_text(t("error_generic"))
    except TelegramError:
        pass


async def post_init(application: Application) -> None:
    # Only the "canonical" commands; aliases still work but won't be
    # suggested. Telegram picks the list by the client's language; English
    # is the default for every other one.
    names = ["help", "find", "get", "random", "info", "compare", "dump", "lang", "invite"]
    if LLM_CONFIG is not None:
        names.append("ask")
    if aa_fallback.SWARMHOLLER_DIR:
        names.append("aa")
        names.append("queue")
    for lang in i18n.STRINGS:
        token = i18n.LANG.set(lang)
        try:
            commands = [BotCommand(name, t(f"cmd_{name}")) for name in names]
        finally:
            i18n.LANG.reset(token)
        await application.bot.set_my_commands(
            commands, language_code=None if lang == i18n.DEFAULT_LANG else lang
        )

    global BOT_USERNAME
    me = await application.bot.get_me()
    BOT_USERNAME = me.username

    if aa_fallback.SWARMHOLLER_DIR:
        global _AA_WORKER_TASK
        _AA_WORKER_TASK = asyncio.create_task(aa_worker(application))


async def post_shutdown(application: Application) -> None:
    """Cancel the Anna's Archive worker so shutdown completes: it waits
    on an event forever (a fetch in flight stays queued, as designed —
    the next start retries it).
    shortcut: a fetch in flight keeps running in its thread, and the
    process waits for it at exit up to the unit's stop timeout —
    cancellation cannot reach a thread."""
    if _AA_WORKER_TASK is not None:
        _AA_WORKER_TASK.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _AA_WORKER_TASK


class _Whitelisted(filters.MessageFilter):
    """Reads ALLOWED_USER_IDS on every update, so an /invite works at once."""

    def filter(self, message) -> bool:
        return message.from_user is not None and message.from_user.id in ALLOWED_USER_IDS


def add_handlers(application: Application) -> None:
    # Only allow whitelisted users AND only in private chats
    private_filter = filters.ChatType.PRIVATE
    # New messages only: an edited old "/get 3" would otherwise run against
    # the newest search, and an edited "/dump" would send the catalog again.
    allowed_users_filter = _Whitelisted() & private_filter & filters.UpdateType.MESSAGE

    application.add_handler(
        CommandHandler("start", start, filters=allowed_users_filter)
    )
    application.add_handler(
        CommandHandler("help", help_cmd, filters=allowed_users_filter)
    )
    application.add_handler(
        CommandHandler(
            ["lookup", "look", "search", "find", "l", "s", "f"],
            check_inpx,
            filters=allowed_users_filter,
        )
    )
    application.add_handler(
        CommandHandler(
            ["pick", "get", "p", "g"],
            pickfmt,
            filters=allowed_users_filter,
        )
    )
    application.add_handler(
        CommandHandler(["random", "r"], random_cmd, filters=allowed_users_filter)
    )
    application.add_handler(
        CommandHandler("info", info_cmd, filters=allowed_users_filter)
    )
    application.add_handler(
        CommandHandler("compare", compare_cmd, filters=allowed_users_filter)
    )
    application.add_handler(
        CommandHandler(
            ["export", "catalog", "dump"],
            export_cmd,
            filters=allowed_users_filter,
        )
    )
    application.add_handler(
        CommandHandler("ask", ask_cmd, filters=allowed_users_filter)
    )
    if aa_fallback.SWARMHOLLER_DIR:
        application.add_handler(
            CommandHandler(["aa", "annas"], aa_cmd, filters=allowed_users_filter)
        )
        application.add_handler(
            CommandHandler("queue", queue_cmd, filters=allowed_users_filter)
        )
        application.add_handler(CallbackQueryHandler(aa_pick_callback, pattern="^aa:"))
        application.add_handler(
            CallbackQueryHandler(aa_search_callback, pattern="^aafind:")
        )
    application.add_handler(CallbackQueryHandler(next_results_callback, pattern="^next:"))
    application.add_handler(CallbackQueryHandler(ask_llm_callback, pattern="^ask_llm:"))
    application.add_handler(CallbackQueryHandler(scan_callback, pattern="^scan:"))
    application.add_handler(CommandHandler("lang", lang_cmd, filters=allowed_users_filter))
    application.add_handler(CommandHandler("invite", invite_cmd, filters=allowed_users_filter))
    application.add_handler(
        MessageHandler(filters.StatusUpdate.USERS_SHARED & allowed_users_filter, invite_shared)
    )
    application.add_handler(CallbackQueryHandler(lang_callback, pattern="^lang:"))

    # Before everything else, so every handler replies in the user's language.
    application.add_handler(TypeHandler(Update, use_user_language), group=-2)
    # Before that: an invited @handle's holder must pass the access filters.
    application.add_handler(TypeHandler(Update, claim_invited_handle), group=-3)

    # Log every update
    application.add_handler(
        MessageHandler(filters.ALL, log_any_update),
        group=-1,
    )

    # Any other command: show help. Must stay after the command handlers
    # above: within a group only the first matching handler runs.
    application.add_handler(
        MessageHandler(filters.COMMAND & allowed_users_filter, help_cmd)
    )
    application.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND & allowed_users_filter,
            check_inpx,
        ),
    )

    application.add_error_handler(error_handler)


def main() -> None:
    load_config()
    load_invited()
    i18n.load_user_langs()

    builder = (
        ApplicationBuilder()
        .token(BOT_TOKEN)
        # One slow search/conversion/upload must not block other users, but
        # a flood of messages must not spawn unbounded catalog scans either.
        .concurrent_updates(5)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
    )
    if TELEGRAM_BASE_URL:
        # A local Bot API server uploads a file to Telegram only after it
        # has fully arrived here, so the response can take minutes for a
        # big book; with PTB's 5-second defaults the bot then reports a
        # send as failed that actually went through.
        builder = (
            builder
            .request(HTTPXRequest(read_timeout=600, write_timeout=600,
                                  connect_timeout=30, connection_pool_size=8,
                                  pool_timeout=10))
            .base_url(TELEGRAM_BASE_URL)
            .base_file_url(TELEGRAM_BASE_FILE_URL)
            .local_mode(True)
        )
    application = builder.build()
    add_handlers(application)
    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
