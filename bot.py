#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import secrets
import logging
import contextlib
import zipfile
import asyncio
import tempfile
import signal
import subprocess
import html
import time

import httpx

import inpx_common
import llm_search
import search_index
from telegram.error import BadRequest, NetworkError, RetryAfter, TelegramError
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, BotCommand
from telegram.constants import ChatAction, ParseMode
from telegram.helpers import effective_message_type
from telegram.ext import (
    ApplicationBuilder,
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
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
# Set in post_init before the first update is handled: a bot always has
# a username, so the result list may deep-link unconditionally.
BOT_USERNAME: str | None = None

# Cache of last search results per (chat_id, user_id)
# key: (chat_id, user_id) -> (list of match dicts, search_was_truncated, search_id)
# search_id is embedded in result links/buttons so that links from an older
# search cannot silently resolve against a newer one.
MATCH_CACHE: dict[tuple[int, int], tuple[list[dict], bool, str]] = {}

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
# "ask the AI" button: callback_data is limited to 64 bytes.
PENDING_ASK: dict[tuple[int, int], tuple[str, str]] = {}

# ebook-convert is CPU- and memory-hungry: never run two at once.
CONVERT_LOCK = asyncio.Lock()

CACHE_DIR = inpx_common.CACHE_DIR
CATALOG_META_PATH = inpx_common.CATALOG_META_PATH
SEARCH_INDEX_PATH = inpx_common.SEARCH_INDEX_PATH

MAX_MATCH_COLLECT = 9999
MAX_MATCH_DISPLAY = 9999

# Shown next to books their library took off its site (deleted in the
# catalog, no other version) whose file is still in the archive.
WITHDRAWN_MARK = "снята"

# Telegram's hard limit for one message.
TELEGRAM_MAX_MESSAGE_LEN = 4096

CHECK_CONFIRM_THRESHOLD = 20
SEARCH_RESULTS_MESSAGE_DELAY_SECONDS = 2.0
# Pause before the one retry of a failed result-list message.
SEND_RETRY_DELAY_SECONDS = 5.0

# Prefix prepended to follow-up chunks of long messages.
CONTINUATION_PREFIX = "…продолжение…\n\n"

# Allowed /get target formats: a short alphanumeric word. The value ends
# up in a temp-file suffix and in a Telegram caption, so anything else is
# rejected outright.
TARGET_FORMAT_RE = re.compile(r"^[a-z0-9]{1,12}$")
EBOOK_CONVERT_TIMEOUT_SECONDS = 300

# Source formats ebook-convert may read. The extension comes from the
# third-party INPX, and calibre picks its input plugin by extension: a
# ".recipe" input is Python that calibre runs, and HTML input follows
# links to local files. Anything not listed is only sent as is.
CONVERTIBLE_INPUT_EXTS = frozenset(
    "fb2 fbz epub mobi azw azw3 prc pdb lit djvu pdf rtf docx odt txt chm cbz cbr".split()
)

# Telegram bots cannot upload documents larger than 50 MB.
TELEGRAM_DOC_LIMIT_BYTES = 50 * 1024 * 1024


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
    return (
        f"Файл занимает {format_mb(size)}, а Telegram принимает от ботов "
        f"не больше {format_mb(TELEGRAM_DOC_LIMIT_BYTES)}."
    )


def build_safe_caption(prefix: str, match: dict) -> str:
    """
    Build a Telegram caption from match fields: prefix (e.g. 'found
    (original file)'), then author, title and ext.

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

    return f"{prefix}\n(author: {author}, title: {title}, ext: {ext})"


def load_config() -> None:
    """Load config from bot.conf in the same directory as this script."""
    global ALLOWED_USER_IDS, INPX_FILES, BOT_TOKEN
    global MAX_MATCH_COLLECT, MAX_MATCH_DISPLAY
    global CHECK_CONFIRM_THRESHOLD, SEARCH_RESULTS_MESSAGE_DELAY_SECONDS
    global LLM_CONFIG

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

    logger.info(
        "Config loaded: %d allowed users, %d INPX files, /ask %s",
        len(ALLOWED_USER_IDS),
        len(INPX_FILES),
        f"via {LLM_CONFIG.model}" if LLM_CONFIG else "off",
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


def _read_inpx_field_names(inpx_path: str) -> list[str] | None:
    """
    Field names for display: structure.info names via the shared module,
    with empty positions replaced by 'Field N' placeholders.
    """
    raw_names = inpx_common.read_inpx_field_names(inpx_path)
    if raw_names is None:
        return None
    return [name if name else f"Field {i + 1}" for i, name in enumerate(raw_names)]


def _field_value(fields: list[str], index: int | None) -> str:
    return fields[index].strip() if index is not None and len(fields) > index else ""


def _with_languages(matches: list[dict]) -> list[dict]:
    """Set each record's "lang" from its LANG field (one structure.info read per catalog)."""
    lang_index: dict[str, int | None] = {}
    for rec in matches:
        path = rec["inpx_path"]
        if path not in lang_index:
            lang_index[path] = inpx_common.find_field_index(
                path, "LANG", inpx_common.DEFAULT_LANG_INDEX
            )
        rec["lang"] = _field_value(rec.get("fields") or [], lang_index[path])
    return matches


def search_in_inpx_records(pattern: str, max_collect: int = 100):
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
    (see inpx_common.find_field_index).

    The search index built hourly by generate_catalog.py answers in
    milliseconds (see search_index.py), also while it is from older
    versions of the catalogs. Without a usable index (not built yet, or
    built from another catalog list), or when every word is shorter than
    the index can look up, the catalogs are scanned whole instead, which
    takes seconds.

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

    for inpx_path in INPX_FILES:
        if not os.path.isfile(inpx_path):
            # Present when check_inpx checked availability, gone now: the
            # results are incomplete without it, like a broken read.
            logger.warning("INPX file not found: %s", inpx_path)
            failed.append(os.path.basename(inpx_path))
            continue

        # One structure.info read per catalog covers both indexes.
        names = inpx_common.read_inpx_field_names(inpx_path)
        del_index = inpx_common.field_index_from_names(
            names, "DEL", inpx_common.DEFAULT_DEL_INDEX
        )
        folder_index = inpx_common.field_index_from_names(
            names, "FOLDER", inpx_common.DEFAULT_FOLDER_INDEX
        )
        lang_index = inpx_common.field_index_from_names(
            names, "LANG", inpx_common.DEFAULT_LANG_INDEX
        )

        try:
            for index_inner_name, _, line in inpx_common.iter_inpx_lines(inpx_path):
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


def extract_and_convert_to_format(match: dict, target_format: str):
    """
    For a single INPX match:
      1) Extract the original book file (using extract_book_for_match)
      2) Convert it to the given format via `ebook-convert` (with timeout)
      3) Return (converted_path, converted_filename_for_telegram) on success
         or (None, None) on failure.

    Cleans up temp files on every path, including failures.
    """
    target_format = (target_format or "").strip().lstrip(".").lower()
    if not TARGET_FORMAT_RE.match(target_format):
        logger.warning("Rejecting invalid target format %r", target_format)
        return None, None

    # The same extension extract_book_for_match gives the temp file.
    source_ext = os.path.splitext(match["inner_book_name"])[1].lstrip(".").lower()
    if source_ext not in CONVERTIBLE_INPUT_EXTS:
        logger.warning("Refusing to convert source format %r", source_ext)
        return None, None

    tmp_book_path, send_name = extract_book_for_match(match)
    if not tmp_book_path:
        return None, None

    # Derive a nice output filename: base + .<format>
    base_name = os.path.splitext(send_name or os.path.basename(tmp_book_path))[0]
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
                    inpx_common.copy_member_stream(src, out)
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
            cached = MATCH_CACHE.get(key) if key is not None else None
            if cached is None or cached[2] != search_id:
                # Link from an older search: its number means another book now.
                if message:
                    await message.reply_text(
                        "Эта ссылка из старого поиска. Повторите поиск."
                    )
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
                await message.reply_text("Неверный параметр ссылки.")
            return

    # Normal /start without deep-link: keep behaviour as-is
    await help_cmd(update, context)


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return

    help_text = (
        "/find <слова>      Поиск книги в каталогах по ключевым словам. Пробел = И, -слово = НЕ\n"
        "/get <n> [формат]  Получить книгу по номеру #n из поиска.\n"
        "  Примеры:\n"
        "    /get 3         – отправит книгу как есть\n"
        "    /get 3 epub    – конвертирует книгу в EPUB\n"
        "  Поддерживаемые форматы включают: epub, fb2, pdf, txt, html, doc, mobi и другие\n"
        "/info <n>          Показывает данные о книге по номеру #n из поиска.\n"
        "/compare a b       Сравнить данные о книгах #n1 и #n2 из поиска.\n"
        "/dump              Полный каталог всех книг (CSV в zip).\n"
        "/ask <запрос>      Поиск с ИИ по описанию своими словами (если настроен).\n"
        "/help              Показать эту справку.\n"
        "\n"
        f"«{WITHDRAWN_MARK}» в списке: книгу убрали с сайта библиотеки, но файл есть в архиве.\n"
    )

    await message.reply_text(
        f"<pre>{html.escape(help_text)}</pre>",
        parse_mode=ParseMode.HTML,
    )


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


async def _send_html_chunk(message, text_html: str) -> None:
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
        await message.reply_text(text, disable_web_page_preview=True, **kwargs)

    try:
        await _send_with_one_retry(send)
    except TelegramError:
        try:
            await message.reply_text(
                "Список оборван из-за ошибки связи. Повторите поиск."
            )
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
    try:
        if len(text) <= limit:
            await _send_with_one_retry(lambda: message.reply_text(text))
            return

        rest_limit = max(100, limit - len(CONTINUATION_PREFIX))
        pos = 0
        first = True
        while pos < len(text):
            take = limit if first else rest_limit
            payload = text[pos : pos + take]
            if not first:
                payload = CONTINUATION_PREFIX + payload
            await _send_with_one_retry(lambda: message.reply_text(payload))
            pos += take
            first = False
    except TelegramError:
        try:
            await message.reply_text(
                "Вывод оборван из-за ошибки связи. Повторите запрос."
            )
        except TelegramError:
            pass
        raise


async def send_matches_list(
    message,
    matches: list[dict],
    truncated: bool,
    search_id: str,
    header_prefix: str,
) -> None:
    total_matches = len(matches)

    # Per-line HTML budget: leaves room for the continuation prefix and
    # for the link markup, so that no message can exceed Telegram's limits
    # even after HTML escaping (which can expand text up to 6x).
    line_budget = max(120, TELEGRAM_MAX_MESSAGE_LEN - len(CONTINUATION_PREFIX) - 80)

    lines: list[str] = []
    for idx, rec in enumerate(matches[:MAX_MATCH_DISPLAY], start=1):
        author = rec.get("author") or "<?>"
        title = rec.get("title") or "<?>"
        ext = (rec.get("ext") or "").strip() or "<?>"

        # Base text WITHOUT index – index will be a clickable link
        base_plain = f"{author} — {title}"
        ext_disp = ext if len(ext) <= 24 else ext[:23] + "…"
        # Editions of one book often differ only in language: show it.
        lang = (rec.get("lang") or "").strip()[:8]
        lang_html = f"{html.escape(lang)} " if lang else ""
        mark_html = f" · {WITHDRAWN_MARK}" if rec.get("withdrawn") else ""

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
        header_plain += f"+, search truncated at {MAX_MATCH_COLLECT}"
    header_plain += ").\n"
    if total_matches > MAX_MATCH_DISPLAY:
        header_plain += f"Показаны только первые {MAX_MATCH_DISPLAY}.\n"

    header = html.escape(header_plain)

    first_chunk = True
    current = header

    for line in lines:
        # Continuation chunks must additionally fit the continuation prefix.
        budget = (
            TELEGRAM_MAX_MESSAGE_LEN
            if first_chunk
            else TELEGRAM_MAX_MESSAGE_LEN - len(CONTINUATION_PREFIX)
        )
        candidate = current + line + "\n"

        if len(candidate) > budget and current.strip():
            text_to_send = current if first_chunk else CONTINUATION_PREFIX + current

            await _send_html_chunk(message, text_to_send)
            if SEARCH_RESULTS_MESSAGE_DELAY_SECONDS > 0:
                await asyncio.sleep(SEARCH_RESULTS_MESSAGE_DELAY_SECONDS)
            first_chunk = False
            current = line + "\n"
        else:
            current = candidate

    if current.strip():
        text_to_send = current if first_chunk else CONTINUATION_PREFIX + current
        await _send_html_chunk(message, text_to_send)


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
        await message.reply_text(
            "Please provide a search query, e.g.:\n"
            "  Asimov Robots\n"
            "  Asimov Robots epub\n"
        )
        return

    # The flag works anywhere in the query: only as the last word it used
    # to silently become a NOT-token of the search itself.
    show_all = any(a.lower() in ("--all", "+all") for a in args)
    if show_all:
        args = [a for a in args if a.lower() not in ("--all", "+all")]

    if not args:
        await message.reply_text("Использование: /find <ключевые слова>")
        return

    pattern = " ".join(args)

    # Negative-only queries ("just -something") would match nearly the
    # whole catalog.
    positive_tokens, _negative_tokens = inpx_common.tokenize_query(pattern)
    if not positive_tokens:
        await message.reply_text(
            "Запрос должен содержать хотя бы одно слово без '-'.\n"
            "Примеры:\n"
            "  /find Пелевин\n"
            "  /find Пелевин -fb2"
        )
        return

    # A missing catalog (disk not mounted) or an unreadable one (e.g.
    # being replaced on disk right now) is not "не найдено" — the check
    # below is False for both. It opens every catalog, so it runs in a
    # worker thread like every other catalog read; a stalled network
    # mount must not freeze the whole bot.
    missing = await asyncio.to_thread(_missing_catalogs)
    if len(missing) == len(INPX_FILES):
        await message.reply_text("Каталог недоступен. Попробуйте позже.")
        return

    # A pasted long text must still fit into one message.
    shown = pattern if len(pattern) <= 200 else pattern[:199] + "…"
    partial = (
        f"⚠️ Часть каталога недоступна ({', '.join(missing)}): "
        "поиск идёт только по остальным.\n"
        if missing
        else ""
    )
    await message.reply_text(f"{partial}⌛ Ищу: {shown}\n")

    matches, truncated, failed = await asyncio.to_thread(
        search_in_inpx_records,
        pattern,
        MAX_MATCH_COLLECT,
    )

    # A catalog that broke during the scan (e.g. overwritten in place) or
    # vanished after the availability check must not make a partial result
    # look complete. The availability check above already named the files
    # in `missing`; they are not reported twice.
    failed = [name for name in failed if name not in missing]
    if failed:
        await message.reply_text(
            f"⚠️ Не удалось дочитать каталог ({', '.join(failed)}): "
            "результаты могут быть неполными. Повторите поиск позже."
        )

    if not matches:
        # Typed /get n must not reach back into an older search.
        key = _cache_key_from_update(update)
        markup = None
        if key is not None:
            MATCH_CACHE.pop(key, None)
            if LLM_CONFIG is not None:
                token = secrets.token_hex(4)
                PENDING_ASK[key] = (token, pattern)
                markup = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("🤖 Спросить ИИ", callback_data=f"ask_llm:{token}")]]
                )
        await message.reply_text("не найдено", reply_markup=markup)
        return

    matches = dedupe_and_sort_matches(matches)
    total_matches = len(matches)

    search_id = secrets.token_hex(4)
    key = _cache_key_from_update(update)
    if key is not None:
        MATCH_CACHE[key] = (matches, truncated, search_id)

    if total_matches > CHECK_CONFIRM_THRESHOLD and not show_all:
        header_lines = [
            f"Найдено {total_matches} подходящих записей. "
            "Уточните запрос или нажмите кнопку:"
        ]

        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        text="Show all results (+all)",
                        callback_data=f"show_all_results:{search_id}",
                    )
                ]
            ]
        )

        await message.reply_text(
            "\n".join(header_lines),
            reply_markup=keyboard,
        )
        return

    await send_matches_list(
        message=message,
        matches=matches,
        truncated=truncated,
        search_id=search_id,
        header_prefix="Matches",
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
                await query.answer("Нет доступа", show_alert=True)
            except TelegramError:
                pass
        return None

    # Old/inaccessible messages: query.message is None and we cannot
    # reply into the chat, so answer the callback itself.
    message = query.message
    if message is None:
        try:
            await query.answer(
                "Сообщение слишком старое. Повторите поиск, пожалуйста.",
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


async def show_all_results_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    message = await _take_button(update)
    if message is None:
        return
    query = update.callback_query

    key = _cache_key_from_update(update)
    cached = MATCH_CACHE.get(key) if key is not None else None
    # The button carries the id of the search it belongs to; a button from
    # an older search must not list the newest results.
    button_search_id = (query.data or "").partition(":")[2]
    if not cached or not cached[0] or cached[2] != button_search_id:
        await message.reply_text(
            "Результаты поиска недоступны. Повторите поиск еще раз."
        )
        return

    matches, truncated, search_id = cached
    await send_matches_list(
        message,
        matches,
        truncated=truncated,
        search_id=search_id,
        header_prefix="Все совпадения",
    )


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
        await message.reply_text("Поиск с ИИ не настроен (нет секции [llm] в bot.conf).")
        return
    if key is None:
        return
    if key in ASK_BUSY:
        await message.reply_text("Предыдущий запрос к ИИ ещё выполняется, подождите.")
        return
    ASK_BUSY.add(key)
    try:
        status = await message.reply_text("🤔 Подбираю книги…")
        started = time.monotonic()
        steps: list[str] = []

        async def show() -> None:
            lines = [f"🤔 Подбираю книги… {int(time.monotonic() - started)} с"]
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
                        request[:LLM_MAX_REQUEST_CHARS], LLM_CONFIG, client, _ask_search, progress
                    )
        except TimeoutError:
            await message.reply_text("ИИ не успел ответить. Повторите или уточните запрос.")
            return
        except llm_search.LLMError as e:
            await message.reply_text(f"Не удалось получить ответ ИИ: {e}.")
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

        text = result.answer or "Модель не дала текстового ответа."
        if result.dropped:
            total = len(result.records) + result.dropped
            text += f"\n\nСписок сокращён: показаны первые {len(result.records)} из {total} подобранных записей."
        if result.external:
            text += "\n\nВнешние источники (не проверены):\n" + "\n".join(
                f"• {title} — {url}" for title, url in result.external
            )
        await send_long_text(message, text)
        if result.records:
            search_id = secrets.token_hex(4)
            MATCH_CACHE[key] = (result.records, False, search_id)
            await send_matches_list(
                message,
                result.records,
                truncated=False,
                search_id=search_id,
                header_prefix="Подобрано",
            )
    finally:
        ASK_BUSY.discard(key)


async def ask_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return
    request = " ".join(context.args or []).strip()
    if not request:
        await message.reply_text(
            "Опишите, что хотите найти, например:\n"
            "  /ask что-нибудь как «Пикник на обочине», но про море"
        )
        return
    await run_ask(message, _cache_key_from_update(update), request)


async def ask_llm_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The "ask the AI" button under an empty /find: same query, via /ask."""
    message = await _take_button(update)
    if message is None:
        return
    key = _cache_key_from_update(update)
    pending = PENDING_ASK.get(key) if key is not None else None
    token = (update.callback_query.data or "").partition(":")[2]
    if not pending or pending[0] != token:
        await message.reply_text("Этот запрос устарел. Повторите поиск.")
        return
    del PENDING_ASK[key]
    await run_ask(message, key, pending[1])


async def pickfmt(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return

    if not context.args:
        await message.reply_text(
            "Использование: /get <номер> [формат]\n"
            "Пример:\n"
            "  /get 1        – отправит оригинальный файл\n"
            "  /get 1 epub   – конвертирует первую книгу в EPUB\n"
            "  /get 1 pdf    – конвертирует первую книгу в PDF"
        )
        return

    # Parse index
    index = _parse_index(context.args[0])
    if index is None:
        await message.reply_text(
            "Первый аргумент должен быть числом, напр. /get 1 epub"
        )
        return

    # Optional format: must be a short alphanumeric word (it is used in
    # a temp-file suffix and in the Telegram caption).
    target_format_arg = context.args[1] if len(context.args) >= 2 else ""
    target_format = target_format_arg.strip().lstrip(".").lower()
    if target_format and not TARGET_FORMAT_RE.match(target_format):
        await message.reply_text(
            "Формат должен быть коротким словом из букв и цифр, напр. /get 1 epub"
        )
        return

    key = _cache_key_from_update(update)
    cached = MATCH_CACHE.get(key) if key is not None else None
    if cached is None:
        await message.reply_text(
            "Сначала выполните поиск\n"
        )
        return

    matches = cached[0]
    if not 1 <= index <= len(matches):
        await message.reply_text(
            f"Поиск не содержит результата с таким номером: всего было найдено {len(matches)} книг"
        )
        return

    match = matches[index - 1]

    # Determine original format from match["ext"]
    orig_ext_raw = (match.get("ext") or "").strip()
    orig_format = orig_ext_raw.lstrip(".").lower()

    if not target_format or target_format == orig_format:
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
            await message.reply_text(
                "Запись была найдена, но книгу не получилось извлечь. Запросите другую книгу."
            )
            return

        try:
            # PTB reads file objects on the event loop; read in a worker
            # thread so a big book does not freeze every other user.
            with open(tmp_book_path, "rb") as f:
                data = await asyncio.to_thread(f.read)
            await message.reply_document(
                document=data,
                filename=send_name or os.path.basename(tmp_book_path),
                caption=build_safe_caption(
                    "found (original file)", match
                ),
            )
        except Exception as e:
            logger.error(
                "Failed to send original book file %s (pickfmt): %s",
                tmp_book_path,
                e,
            )
            await message.reply_text(
                "Книга извлечена, но ее не получилось отправить :("
            )
        finally:
            try:
                os.remove(tmp_book_path)
            except OSError:
                pass

        return

    # Otherwise: convert to requested format. A request waiting for the lock
    # would hold one of the few update slots and stall every other user.
    if CONVERT_LOCK.locked():
        await message.reply_text(
            "Сейчас идёт другая конвертация, повторите через минуту."
        )
        return
    async with CONVERT_LOCK:
        tmp_out_path, send_name = await asyncio.to_thread(
            extract_and_convert_to_format,
            match,
            target_format,
        )

    if not tmp_out_path:
        await message.reply_text(
            f"Запись найдена, но извлечь или преобразовать книгу в формат {target_format!r} не получилось :("
        )
        return

    try:
        size = os.path.getsize(tmp_out_path)
        if size > TELEGRAM_DOC_LIMIT_BYTES:
            await message.reply_text(_too_big_text(size))
            return
        with open(tmp_out_path, "rb") as f:
            data = await asyncio.to_thread(f.read)
        await message.reply_document(
            document=data,
            filename=send_name or os.path.basename(tmp_out_path),
            caption=build_safe_caption(
                f"найдено (конвертировано в {target_format.upper()})", match
            ),
        )
    except Exception as e:
        logger.error(
            "Failed to send converted file %s (pickfmt, %s): %s",
            tmp_out_path,
            target_format,
            e,
        )
        await message.reply_text(
            f"Книга конвертирована в {target_format.upper()}, но ее не получилось отправить."
        )
    finally:
        try:
            os.remove(tmp_out_path)
        except OSError:
            pass


async def info_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /info <n> – show all INPX fields for the n-th result from the last search
    and the actual book file size in MB.
    """
    message = update.effective_message
    if message is None:
        return

    if not context.args:
        await message.reply_text("Использование: /info <номер в поиске>")
        return

    index = _parse_index(context.args[0])
    if index is None:
        await message.reply_text("Первый аргумент должен быть числом, напр. /info 1")
        return

    key = _cache_key_from_update(update)
    cached = MATCH_CACHE.get(key) if key is not None else None
    if cached is None:
        await message.reply_text(
            "Результаты поиска неизвестны. Выполните поиск."
        )
        return

    matches = cached[0]
    if not 1 <= index <= len(matches):
        await message.reply_text(
            f"Поиск не содержит результата с таким номером: всего было найдено {len(matches)} книг"
        )
        return

    match = matches[index - 1]

    fields = match["fields"]

    # Compute size in background (extraction is I/O heavy)
    size_bytes = await asyncio.to_thread(get_book_size_for_match, match)
    size_str = (
        format_mb(size_bytes) if isinstance(size_bytes, int) else "неизвестно (не удалось извлечь)"
    )

    # Build human-readable info text
    lines: list[str] = []
    lines.append("Метаданные книги:")
    lines.append("")

    inpx_path = match.get("inpx_path") or ""
    # Reading structure.info touches the (large) INPX zip; never block the
    # event loop with it.
    field_names = (
        await asyncio.to_thread(_read_inpx_field_names, inpx_path)
        if inpx_path
        else None
    )

    for i, value in enumerate(fields, start=1):
        value = value.strip()
        if not value:
            value = "«empty»"

        if field_names and i <= len(field_names):
            label = field_names[i - 1]
        else:
            label = f"Field {i}"

        lines.append(f"{label}: {value}")

    lines.append("")
    lines.append(f"Контейнер каталога: {os.path.basename(match.get('inpx_path') or '<?>')}")
    lines.append(f"Файл индекса внутри контейнера: {match.get('index_inner_name') or '<?>'}")
    lines.append(f"Путь к контейнеру (относительный): {match.get('container_relpath') or '<?>'}")
    lines.append(f"Внутреннее имя книги: {match.get('inner_book_name') or '<?>'}")
    lines.append(f"Выявленное расширение: {match.get('ext') or ('<?>' )}")
    lines.append("")
    lines.append(f"Действительный объем: {size_str}")
    if match.get("withdrawn"):
        lines.append("Снята с сайта библиотеки (в каталоге помечена удалённой), файл есть в архиве.")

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
        await message.reply_text("Использование: /compare <номер первой книги из поиска> <номер второй книги из поиска>")
        return

    idx1 = _parse_index(context.args[0])
    idx2 = _parse_index(context.args[1])
    if idx1 is None or idx2 is None:
        await message.reply_text(
            "Оба аргумента должны быть числами, напр. /compare 1 2"
        )
        return

    key = _cache_key_from_update(update)
    cached = MATCH_CACHE.get(key) if key is not None else None
    if cached is None:
        await message.reply_text(
            "Сначала выполните поиск."
        )
        return

    matches = cached[0]
    total = len(matches)
    if not (1 <= idx1 <= total) or not (1 <= idx2 <= total):
        await message.reply_text(
            f"Поиск не содержит результата с таким номером: всего было найдено {len(matches)} книг."
        )
        return

    match1 = matches[idx1 - 1]
    match2 = matches[idx2 - 1]

    fields1 = match1.get("fields") or []
    fields2 = match2.get("fields") or []

    if not fields1 and not fields2:
        await message.reply_text("Метаданные для данных книг не найдены.")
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
            label = f"Field {i}"

        if not v1:
            v1 = "«empty»"
        if not v2:
            v2 = "«empty»"

        diff_lines.append(f"{label}:")
        diff_lines.append(f"  #{idx1}: {v1}")
        diff_lines.append(f"  #{idx2}: {v2}")
        diff_lines.append("")

    header_lines: list[str] = []
    header_lines.append(
        f"Сравнение книг #{idx1} и #{idx2} из последнего поиска:"
    )

    def summarize(rec: dict, idx: int) -> None:
        author = rec.get("author") or "<?>"
        title = rec.get("title") or "<?>"
        ext = rec.get("ext") or "<?>"
        inpx_name = os.path.basename(rec.get("inpx_path") or "") or "<?>"
        rel = rec.get("container_relpath") or "<?>"
        inner = rec.get("inner_book_name") or "<?>"
        header_lines.append(f"  #{idx}: {author} — {title} {ext}")
        header_lines.append(f"       Индекс: {inpx_name}")
        header_lines.append(f"       Путь: {rel}")
        header_lines.append(f"       Файл: {inner}")

    summarize(match1, idx1)
    summarize(match2, idx2)

    header_lines.append("")

    if not diff_lines:
        header_lines.append(
            "Различий не обнаружено"
        )
        text = "\n".join(header_lines)
    else:
        header_lines.append("Различающиеся поля:")
        header_lines.append("")
        text = "\n".join(header_lines + diff_lines)

    await send_long_text(message, text)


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
        await message.reply_text(
            "Экспорт из каталога сейчас недоступен.\n"
            "Повторите попытку завтра."
        )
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
        await message.reply_text(
            "Экспорт каталога сейчас недоступен.\n"
            "Повторите попытку завтра."
        )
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
            await message.reply_text(
                "Каталог сейчас обновляется. Повторите попытку через минуту."
            )
            return

        total_parts = len(part_names)
        header_msg = f"Отправляю каталог в {total_parts} частях."
        if listed and len(part_names) < len(listed):
            # Parts of the current generation went missing (e.g. a
            # manual cache cleanup): say so instead of shipping a
            # silently incomplete catalog.
            header_msg += (
                f"\n⚠️ Каталог неполный: доступны только {len(part_names)} "
                f"из {len(listed)} частей последней сборки."
            )
        if meta.get("generated_at"):
            header_msg += f"\nGenerated at: {meta['generated_at']}"
        await message.reply_text(header_msg)

        for idx, (name, f) in enumerate(zip(part_names, files), start=1):
            size = os.fstat(f.fileno()).st_size
            if size > TELEGRAM_DOC_LIMIT_BYTES:
                await message.reply_text(
                    f"Том {idx} ({name}, {format_mb(size)}) превышает лимит "
                    f"Telegram {format_mb(TELEGRAM_DOC_LIMIT_BYTES)} и не может быть отправлен."
                )
                continue

            caption = (
                f"Catalog export – part {idx} of {total_parts}\n"
                f"Size: {format_mb(size)}"
            )

            try:
                # Read off the event loop like pickfmt does; the retry
                # below then re-sends the same bytes.
                data = await asyncio.to_thread(f.read)
                await _send_with_one_retry(
                    lambda: message.reply_document(
                        document=data, filename=name, caption=caption
                    )
                )
            except Exception as e:
                logger.error("Failed to send catalog part %s: %s", name, e)
                await message.reply_text(
                    f"Не получилось послать том каталога {idx} ({name})."
                )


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
        await message.reply_text("Что-то пошло не так. Повторите запрос.")
    except TelegramError:
        pass


async def post_init(application: Application) -> None:
    # Only the "canonical" commands; aliases still work but won't be suggested
    commands = [
        BotCommand("help", "Показать справку"),
        BotCommand("find", "Искать книгу по ключевым словам. Пробел = И, -слово = НЕ"),
        BotCommand("get", "Получить книгу по номеру в поиске"),
        BotCommand("info", "Получить информацию о книге по номеру в поиске"),
        BotCommand("compare", "Сравнить данные двух книг по их номерам в поиске"),
        BotCommand("dump", "Получить полный каталог"),
    ]
    if LLM_CONFIG is not None:
        commands.append(BotCommand("ask", "Поиск с ИИ по описанию своими словами"))
    await application.bot.set_my_commands(commands)

    global BOT_USERNAME
    me = await application.bot.get_me()
    BOT_USERNAME = me.username


def add_handlers(application: Application) -> None:
    # Only allow whitelisted users AND only in private chats
    private_filter = filters.ChatType.PRIVATE
    allowed_users_filter = filters.User(user_id=ALLOWED_USER_IDS) & private_filter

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
    application.add_handler(
        CallbackQueryHandler(
            show_all_results_callback,
            pattern="^show_all_results",
        )
    )
    application.add_handler(CallbackQueryHandler(ask_llm_callback, pattern="^ask_llm:"))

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

    application = (
        ApplicationBuilder()
        .token(BOT_TOKEN)
        # One slow search/conversion/upload must not block other users, but
        # a flood of messages must not spawn unbounded catalog scans either.
        .concurrent_updates(4)
        .post_init(post_init)
        .build()
    )
    add_handlers(application)
    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
