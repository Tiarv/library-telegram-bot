#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import logging
import configparser
import time
from collections import OrderedDict
from pathlib import Path
import zipfile
import asyncio
import tempfile
import subprocess
import html
import json
import hashlib
import threading

import inpx_common
from telegram.error import TelegramError
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, BotCommand
from telegram.constants import ParseMode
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

KNOWN_COMMANDS = {
    "start",
    "help",
    "lookup", "look", "search", "find", "l", "s", "f",
    "pick", "get", "p", "g",
    "info",
    "compare",
    "export", "catalog", "dump",
}

# Populated from bot.conf
ALLOWED_USER_IDS: set[int] = set()
INPX_FILES: list[str] = []
BOT_TOKEN: str | None = None
BOT_USERNAME: str | None = None

# Cache of last search results per (chat_id, user_id)
# key: (chat_id, user_id) -> (list of match dicts, search_was_truncated)
MATCH_CACHE: dict[tuple[int, int], tuple[list[dict], bool]] = {}

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
CATALOG_META_PATH = os.path.join(CACHE_DIR, "catalog_meta.json")

SEARCH_CACHE_PATH = os.path.join(CACHE_DIR, "search_cache.json")

# Global search cache: shared between all chats, keyed by a hash of the
# normalized query. Bounded by MAX_SEARCH_CACHE_ENTRIES / _BYTES with
# oldest-first eviction.
SEARCH_CACHE: OrderedDict[str, dict] = OrderedDict()
SEARCH_CACHE_GENERATION: str | None = None
SEARCH_CACHE_LOCK = threading.Lock()
_SEARCH_CACHE_SIZES: dict[str, int] = {}
_SEARCH_CACHE_DIRTY = False
_SEARCH_CACHE_LAST_SAVE = 0.0

# Persistent search cache: on-disk schema and bounds
SEARCH_CACHE_SCHEMA = 2
MAX_SEARCH_CACHE_ENTRIES = 128
MAX_SEARCH_CACHE_BYTES = 96 * 1024 * 1024
SEARCH_CACHE_MIN_SAVE_INTERVAL_SECONDS = 30.0

MAX_MATCH_COLLECT = 9999
MAX_MATCH_DISPLAY = 9999

TELEGRAM_MAX_MESSAGE_LEN = 3900
TELEGRAM_HARD_LIMIT = 4096

MAX_CAPTION_LEN = 1024
CAPTION_HARD_LIMIT = 1024

CHECK_CONFIRM_THRESHOLD = 20
SEARCH_RESULTS_MESSAGE_DELAY_SECONDS = 2.0

# Prefix prepended to follow-up chunks of long messages.
CONTINUATION_PREFIX = "…продолжение…\n\n"

# Allowed /get target formats: a short alphanumeric word. The value ends
# up in a temp-file suffix and in a Telegram caption, so anything else is
# rejected outright.
TARGET_FORMAT_RE = re.compile(r"^[a-z0-9]{1,12}$")
EBOOK_CONVERT_TIMEOUT_SECONDS = 300

# Telegram bots cannot upload documents larger than 50 MB.
TELEGRAM_DOC_LIMIT_BYTES = 50 * 1024 * 1024


def format_mb(bytes_size: int) -> str:
    """
    Format bytes as a human-readable string in megabytes with 2 decimals.
    """
    mb = bytes_size / (1024 * 1024)
    return f"{mb:.2f} MB"


def get_book_size_for_match(match: dict) -> int | None:
    """
    Return the extracted (decompressed) size of the book in bytes, or
    None if the book cannot be located or read. Streams the member in
    chunks instead of materialising the whole book in memory or on disk.
    """
    container_path = inpx_common.resolve_container_path(
        match["inpx_path"], match["container_relpath"]
    )
    if not container_path:
        return None

    try:
        with zipfile.ZipFile(container_path, "r") as cf:
            member_name = inpx_common.locate_book_member(
                cf, match["inner_book_name"]
            )
            if not member_name:
                return None
            with cf.open(member_name, "r") as src:
                return inpx_common.copy_member_stream(src)
    except inpx_common.ExtractTooLargeError:
        logger.warning(
            "Book %s in %s exceeds the extraction limit of %d bytes",
            match.get("inner_book_name"),
            container_path,
            inpx_common.MAX_EXTRACT_BYTES,
        )
        return None
    except Exception as e:
        logger.warning(
            "Failed to measure book %s in %s: %s",
            match.get("inner_book_name"),
            container_path,
            e,
        )
        return None


def build_safe_caption(prefix: str, match: dict) -> str:
    """
    Build a Telegram-safe caption from match fields:
      - prefix (e.g. 'found' or 'found (converted to EPUB)')
      - author, title, id, ext

    The returned caption is guaranteed to fit MAX_CAPTION_LEN (and thus
    Telegram's 1024-character caption limit): every component is trimmed
    and the final result is hard-bounded.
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

    candidates = (
        f"{prefix}\n(author: {author}, title: {title}, ext: {ext})",
        f"{prefix}\n(title: {title}, ext: {ext})",
        f"{prefix}\n(ext: {ext})",
        prefix,
    )

    for caption in candidates:
        if len(caption) <= MAX_CAPTION_LEN:
            return caption

    # Ultimate guarantee (only reachable with an absurdly small
    # MAX_CAPTION_LEN or a gigantic prefix).
    return shorten(prefix, max(1, MAX_CAPTION_LEN - 1))


def load_config() -> None:
    """Load config from bot.conf in the same directory as this script."""
    global ALLOWED_USER_IDS, INPX_FILES, BOT_TOKEN
    global MAX_MATCH_COLLECT, MAX_MATCH_DISPLAY
    global TELEGRAM_MAX_MESSAGE_LEN, MAX_CAPTION_LEN
    global CHECK_CONFIRM_THRESHOLD, SEARCH_RESULTS_MESSAGE_DELAY_SECONDS

    script_dir = Path(__file__).resolve().parent
    config_path = script_dir / "bot.conf"

    if not config_path.is_file():
        raise RuntimeError(f"Config file not found: {config_path}")

    cfg = configparser.ConfigParser()
    cfg.read(config_path)

    if "bot" not in cfg:
        raise RuntimeError("[bot] section missing in config file")

    section = cfg["bot"]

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

    # INPX files: parsed by the shared module so that bot.py,
    # generate_catalog.py and dupe-checker.py always agree on the file set.
    raw_inpx = section.get("inpx_files", "")
    files = inpx_common.load_inpx_files(raw_inpx)
    if not files:
        raise RuntimeError("inpx_files is missing or empty in [bot] section")
    INPX_FILES = files

    # Optional tunable parameters (override defaults if present)
    try:
        MAX_MATCH_COLLECT = section.getint(
            "max_match_collect", fallback=MAX_MATCH_COLLECT
        )
        MAX_MATCH_DISPLAY = section.getint(
            "max_match_display", fallback=MAX_MATCH_DISPLAY
        )
        raw_msg_len = section.getint(
            "telegram_max_message_len", fallback=TELEGRAM_MAX_MESSAGE_LEN
        )
        raw_caption_len = section.getint(
            "max_caption_len", fallback=MAX_CAPTION_LEN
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

    # Guardrails: reject configurations that cannot work at runtime
    # (Telegram hard limits are 4096 chars per message, 1024 per caption).
    if not 500 <= raw_msg_len <= TELEGRAM_HARD_LIMIT:
        raise RuntimeError(
            f"telegram_max_message_len must be between 500 and "
            f"{TELEGRAM_HARD_LIMIT} (got {raw_msg_len})"
        )
    TELEGRAM_MAX_MESSAGE_LEN = raw_msg_len

    if not 200 <= raw_caption_len <= CAPTION_HARD_LIMIT:
        raise RuntimeError(
            f"max_caption_len must be between 200 and {CAPTION_HARD_LIMIT} "
            f"(got {raw_caption_len})"
        )
    MAX_CAPTION_LEN = raw_caption_len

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

    logger.info(
        "Config loaded: %d allowed users, %d INPX files",
        len(ALLOWED_USER_IDS),
        len(INPX_FILES),
    )


def _read_inpx_field_names(inpx_path: str) -> list[str] | None:
    """
    Field names for display: structure.info names via the shared module,
    with empty positions replaced by 'Field N' placeholders.
    """
    raw_names = inpx_common.read_inpx_field_names(inpx_path)
    if raw_names is None:
        return None
    return [name if name else f"Field {i + 1}" for i, name in enumerate(raw_names)]


def search_in_inpx_records(pattern: str, max_collect: int = 100):
    """
    Plain case-insensitive substring search in raw INPX lines.

    - Multiple words separated by spaces form an AND filter:
        all of them must be present.
    - Words prefixed with '-' form a NOT filter:
        none of them may be present.
    - Lines are decoded as utf-8 with a cp1251 fallback (see
      inpx_common.decode_inpx_bytes), so Cyrillic catalogs work.

    Deletion handling (see inpx_common.check_deleted_and_maybe_parse):

      1) If structure.info is available:
            - find field named DEL (case-insensitive);
            - if that field == "1" -> record is treated as deleted and skipped.

      2) If structure.info is NOT available:
            - look at field #9 (1-based) and then at the last field:
              * if such a field == "1", parse the record, resolve the book file;
              * if the file cannot be resolved, treat the record as deleted.
            - if the file exists, keep the record (even if the flag is "1").
    """
    matches: list[dict] = []
    truncated = False

    if not INPX_FILES:
        logger.warning("No INPX files configured")
        return matches, truncated

    positive_needles, negative_needles = inpx_common.tokenize_query(pattern)

    if not positive_needles:
        # Negative-only queries would match (nearly) the whole catalog.
        return matches, truncated

    for inpx_path in INPX_FILES:
        inpx_path = inpx_path.strip()
        if not inpx_path:
            continue

        if not os.path.isfile(inpx_path):
            logger.warning("INPX file not found: %s", inpx_path)
            continue

        # Try to discover DEL field index from structure.info
        del_index = inpx_common.find_del_index(inpx_path)

        try:
            with zipfile.ZipFile(inpx_path, "r") as zf:
                for index_inner_name in zf.namelist():
                    if (
                        os.path.basename(index_inner_name)
                        in inpx_common.INPX_METADATA_BASENAMES
                    ):
                        continue
                    try:
                        with zf.open(index_inner_name, "r") as f:
                            for raw_line in f:
                                line = inpx_common.decode_inpx_bytes(raw_line)

                                line_stripped = line.strip()
                                if not line_stripped:
                                    continue

                                line_cf = line.casefold()

                                # AND filter: all positive needles must be present
                                if not all(n in line_cf for n in positive_needles):
                                    continue

                                # NOT filter: none of the negative needles may be present
                                if negative_needles and any(
                                    n in line_cf for n in negative_needles
                                ):
                                    continue

                                # --- deletion handling in shared helper ---
                                is_deleted, parsed_for_reuse = (
                                    inpx_common.check_deleted_and_maybe_parse(
                                        inpx_path=inpx_path,
                                        line=line,
                                        line_stripped=line_stripped,
                                        del_index=del_index,
                                    )
                                )
                                if is_deleted:
                                    continue

                                # --- normal parse / add to results ---
                                parsed = parsed_for_reuse or inpx_common.parse_inpx_record(line)
                                if not parsed:
                                    continue

                                record = {
                                    **parsed,
                                    "inpx_path": inpx_path,
                                    "index_inner_name": index_inner_name,
                                }
                                matches.append(record)

                                if len(matches) >= max_collect:
                                    truncated = True
                                    return matches, truncated
                    except Exception as e:
                        logger.warning(
                            "Failed to read inner file %s in %s: %s",
                            index_inner_name,
                            inpx_path,
                            e,
                        )
                        continue
        except Exception as e:
            logger.warning("Failed to open INPX file %s: %s", inpx_path, e)
            continue

    return matches, truncated


def _get_catalog_generation_for_search_cache() -> str | None:
    """
    Read catalog_meta.json and return its 'generated_at' field as a string.
    Used to invalidate the search cache when catalog changes.

    If metadata is missing or unreadable, returns None.
    """
    try:
        if os.path.isfile(CATALOG_META_PATH):
            with open(CATALOG_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict):
                gen = meta.get("generated_at")
                if gen is not None:
                    return str(gen)
    except Exception as e:
        logger.warning("Failed to read catalog metadata for search cache: %s", e)
    return None


def _search_cache_key(pattern: str, max_matches: int) -> str:
    """
    Build a stable, order-insensitive key for the search cache.

    - Normalize case + whitespace via the shared tokenizer.
    - Deduplicate and sort tokens, so "lem epub" and "epub lem" hit the
      same key.
    """
    positive, negative = inpx_common.tokenize_query(pattern)
    canonical_query = " ".join(
        sorted(set(positive)) + [f"-{t}" for t in sorted(set(negative))]
    )

    raw_key = f"{canonical_query}||{max_matches}"
    return hashlib.sha1(raw_key.encode("utf-8"), usedforsecurity=False).hexdigest()


def _search_cache_entry_size(entry: dict) -> int:
    return len(json.dumps(entry, ensure_ascii=False).encode("utf-8"))


def _store_search_cache_entry_locked(cache_key: str, entry: dict, size: int) -> None:
    """
    Insert an entry and evict oldest ones until within bounds.
    Must be called while holding SEARCH_CACHE_LOCK.
    """
    if cache_key in SEARCH_CACHE:
        del SEARCH_CACHE[cache_key]
        _SEARCH_CACHE_SIZES.pop(cache_key, None)

    SEARCH_CACHE[cache_key] = entry
    _SEARCH_CACHE_SIZES[cache_key] = size

    total = sum(_SEARCH_CACHE_SIZES.values())
    while SEARCH_CACHE and (
        len(SEARCH_CACHE) > MAX_SEARCH_CACHE_ENTRIES
        or total > MAX_SEARCH_CACHE_BYTES
    ):
        evicted_key, _ = SEARCH_CACHE.popitem(last=False)
        total -= _SEARCH_CACHE_SIZES.pop(evicted_key, 0)


def _load_search_cache_from_disk(current_generation: str | None) -> None:
    """
    Load search cache from SEARCH_CACHE_PATH if it matches the current
    catalog generation and the on-disk schema. Otherwise start empty.
    """
    global SEARCH_CACHE, SEARCH_CACHE_GENERATION, _SEARCH_CACHE_SIZES

    SEARCH_CACHE = OrderedDict()
    _SEARCH_CACHE_SIZES = {}
    SEARCH_CACHE_GENERATION = current_generation

    if not os.path.isfile(SEARCH_CACHE_PATH):
        return

    try:
        with open(SEARCH_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logger.warning("Failed to load search cache: %s", e)
        return

    if not isinstance(data, dict):
        return
    if data.get("schema") != SEARCH_CACHE_SCHEMA:
        logger.info("Discarding search cache with unknown schema")
        return
    if data.get("catalog_generation") != current_generation:
        return
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return

    loaded: OrderedDict[str, dict] = OrderedDict()
    sizes: dict[str, int] = {}
    total = 0
    for key, entry in entries.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            continue
        if not isinstance(entry.get("matches"), list):
            continue
        try:
            size = _search_cache_entry_size(entry)
        except (TypeError, ValueError):
            continue
        loaded[key] = entry
        sizes[key] = size
        total += size

    # Enforce the bounds, evicting oldest entries first.
    while loaded and (
        len(loaded) > MAX_SEARCH_CACHE_ENTRIES or total > MAX_SEARCH_CACHE_BYTES
    ):
        evicted_key, _ = loaded.popitem(last=False)
        total -= sizes.pop(evicted_key, 0)

    SEARCH_CACHE = loaded
    _SEARCH_CACHE_SIZES = sizes


def _save_search_cache_to_disk(force: bool = False) -> None:
    """
    Persist the search cache atomically (mkstemp + rename, mode 0640),
    WITHOUT holding SEARCH_CACHE_LOCK during the (potentially large)
    write. Concurrent callers at worst overwrite each other with a
    complete, self-consistent file.
    """
    global _SEARCH_CACHE_DIRTY, _SEARCH_CACHE_LAST_SAVE

    with SEARCH_CACHE_LOCK:
        if not _SEARCH_CACHE_DIRTY and not force:
            return
        entries = OrderedDict(SEARCH_CACHE)
        generation = SEARCH_CACHE_GENERATION

    payload = {
        "schema": SEARCH_CACHE_SCHEMA,
        "catalog_generation": generation,
        "entries": entries,
    }

    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix=".search_cache.", suffix=".tmp", dir=CACHE_DIR
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.chmod(tmp_path, 0o640)
            os.replace(tmp_path, SEARCH_CACHE_PATH)
        except BaseException:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise
    except Exception as e:
        logger.warning("Failed to save search cache: %s", e)
        return

    _SEARCH_CACHE_DIRTY = False
    _SEARCH_CACHE_LAST_SAVE = time.monotonic()


def run_search_with_persistent_cache(
    pattern: str,
    max_matches: int,
) -> tuple[list[dict], bool]:
    """
    Synchronous helper for use via asyncio.to_thread.

    - Uses a process-wide, size-bounded cache persisted to disk atomically.
    - Cache is invalidated whenever catalog_meta.json 'generated_at' changes.
    - Falls back to search_in_inpx_records(...) on cache miss.
    """
    global _SEARCH_CACHE_DIRTY

    cache_key = _search_cache_key(pattern, max_matches)

    # --- fast path: generation check + cache lookup under lock ---
    with SEARCH_CACHE_LOCK:
        current_gen = _get_catalog_generation_for_search_cache()

        if SEARCH_CACHE_GENERATION != current_gen:
            _load_search_cache_from_disk(current_gen)

        entry = SEARCH_CACHE.get(cache_key)
        if isinstance(entry, dict):
            matches = entry.get("matches")
            truncated = bool(entry.get("truncated", False))
            if isinstance(matches, list):
                return matches, truncated

    # --- cache miss: run real search WITHOUT holding the lock ---
    matches, truncated = search_in_inpx_records(pattern, max_matches)

    entry = {
        "pattern": pattern,
        "matches": matches,
        "truncated": truncated,
    }

    # --- store result back under lock ---
    with SEARCH_CACHE_LOCK:
        # Generation might have changed while we were searching; in that
        # case drop our (possibly stale) result instead of caching it.
        current_gen2 = _get_catalog_generation_for_search_cache()
        if SEARCH_CACHE_GENERATION != current_gen2:
            _load_search_cache_from_disk(current_gen2)
        else:
            _store_search_cache_entry_locked(
                cache_key, entry, _search_cache_entry_size(entry)
            )
            _SEARCH_CACHE_DIRTY = True

    # --- persist (throttled), outside the lock ---
    if (
        time.monotonic() - _SEARCH_CACHE_LAST_SAVE
        >= SEARCH_CACHE_MIN_SAVE_INTERVAL_SECONDS
    ):
        _save_search_cache_to_disk()

    return matches, truncated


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

        result = subprocess.run(
            ["ebook-convert", tmp_book_path, tmp_out_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=EBOOK_CONVERT_TIMEOUT_SECONDS,
        )

        if result.returncode != 0:
            logger.error(
                "ebook-convert failed for %s -> %s: %s",
                tmp_book_path,
                tmp_out_path,
                (result.stderr or "")[-2000:],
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


def extract_book_for_match(match: dict):
    """
    For a single INPX match dict, resolve the container and stream the
    inner book into a temporary file (size-capped; the member is never
    fully loaded into memory).

    Returns (tmp_path, send_name) on success, or (None, None) on failure.
    """
    inpx_path = match["inpx_path"]
    container_relpath = match["container_relpath"]
    inner_book_name = match["inner_book_name"]

    container_path = inpx_common.resolve_container_path(inpx_path, container_relpath)
    if not container_path:
        logger.warning(
            "Container not found for relpath=%s (from %s -> %s)",
            container_relpath,
            inpx_path,
            match["index_inner_name"],
        )
        return None, None

    try:
        with zipfile.ZipFile(container_path, "r") as cf:
            member_name = inpx_common.locate_book_member(cf, inner_book_name)

            if not member_name:
                logger.warning(
                    "Inner book %s not found in container %s",
                    inner_book_name,
                    container_path,
                )
                return None, None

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

            logger.info(
                "Extracted book: %s (from container %s; INPX %s -> %s)",
                tmp_path,
                container_path,
                inpx_path,
                match["index_inner_name"],
            )

            return tmp_path, inner_book_name
    except inpx_common.ExtractTooLargeError:
        logger.warning(
            "Book %s in %s exceeds the extraction limit of %d bytes",
            inner_book_name,
            container_path,
            inpx_common.MAX_EXTRACT_BYTES,
        )
        return None, None
    except Exception as e:
        logger.warning(
            "Failed to open or read container %s: %s",
            container_path,
            e,
        )
        return None, None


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
        deep_link = re.fullmatch(r"(get|info)_([0-9]{1,6})", arg)
        if deep_link:
            kind, index = deep_link.group(1), int(deep_link.group(2))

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
        "/help              Показать эту справку.\n"
    )

    await message.reply_text(
        f"<pre>{html.escape(help_text)}</pre>",
        parse_mode=ParseMode.HTML,
    )


async def unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None or not message.text:
        return

    cmd_token = message.text.strip().split()[0]
    if not cmd_token.startswith("/"):
        return

    cmd = cmd_token[1:]
    if "@" in cmd:
        cmd = cmd.split("@", 1)[0]

    if cmd in KNOWN_COMMANDS:
        return

    await help_cmd(update, context)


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


async def _send_html_chunk(message, text_html: str) -> None:
    """
    Send one HTML message. Never slices HTML markup: if a chunk is
    somehow over Telegram's hard limit (a bug elsewhere), fall back to
    plain text instead of corrupting entities/tags.
    """
    if len(text_html) > TELEGRAM_HARD_LIMIT:
        logger.error(
            "HTML chunk unexpectedly over hard limit (%d chars); sending as plain text",
            len(text_html),
        )
        text = html.unescape(text_html)
        if len(text) > TELEGRAM_HARD_LIMIT:
            text = text[: TELEGRAM_HARD_LIMIT - 1]
        await message.reply_text(text, disable_web_page_preview=True)
        return
    await message.reply_text(
        text_html,
        parse_mode=ParseMode.HTML,
        disable_web_page_preview=True,
    )


async def send_long_text(message, text: str) -> None:
    """
    Send plain text, chunked so that every message (including the
    continuation prefix on follow-up chunks) stays within Telegram's limit.
    """
    limit = TELEGRAM_MAX_MESSAGE_LEN
    if len(text) <= limit:
        await message.reply_text(text)
        return

    rest_limit = max(100, limit - len(CONTINUATION_PREFIX))
    pos = 0
    first = True
    while pos < len(text):
        take = limit if first else rest_limit
        chunk = text[pos : pos + take]
        if first:
            await message.reply_text(chunk)
        else:
            await message.reply_text(CONTINUATION_PREFIX + chunk)
        pos += take
        first = False


async def send_matches_list(
    message,
    matches: list[dict],
    truncated: bool,
    header_prefix: str = "Multiple matches",
) -> None:
    total_matches = len(matches)
    if total_matches == 0:
        await message.reply_text("not found")
        return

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

        if BOT_USERNAME:
            # Deep-link for /info
            info_deeplink = f"https://t.me/{BOT_USERNAME}?start=info_{idx}"
            index_html = f'<a href="{html.escape(info_deeplink)}">{idx})</a>'

            # Deep-link for /get on the extension, if we know it
            if ext != "<?>":
                get_deeplink = f"https://t.me/{BOT_USERNAME}?start=get_{idx}"
                ext_html = (
                    f'[<a href="{html.escape(get_deeplink)}">'
                    f"{html.escape(ext_disp)}</a>]"
                )
            else:
                ext_html = f"[{html.escape(ext_disp)}]"

            fixed_len = len(index_html) + len(ext_html) + 2
            base_html = html.escape(
                _fit_escaped(base_plain, line_budget - fixed_len)
            )
            line_html = f"{index_html} {base_html} {ext_html}"
        else:
            # Fallback: no username – plain text only
            ext_html = f"[{html.escape(ext_disp)}]"
            fixed_len = len(str(idx)) + 2 + len(ext_html) + 2
            base_html = html.escape(
                _fit_escaped(base_plain, line_budget - fixed_len)
            )
            line_html = f"{idx}) {base_html} {ext_html}"

        lines.append(line_html)

    header_plain = f"{header_prefix} ({total_matches}"
    if truncated:
        header_plain += f"+, search truncated at {MAX_MATCH_COLLECT}"
    header_plain += ").\n"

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

    Stage 1: collapse only *truly identical* records:
      - same INPX file
      - same index file inside INPX
      - same full list of fields

    Stage 2: if multiple records effectively point to the same physical
    book file (same FOLDER/its numeric analog + same LIBID/its numeric analog),
    keep only the first one.

    Then sort results to make similar items cluster together.
    """
    # --- Stage 1: exact duplicates within the same INPX/index ---
    by_key: dict[tuple, dict] = {}

    for rec in matches:
        fields = tuple(rec.get("fields") or [])
        key = (
            rec.get("inpx_path"),
            rec.get("index_inner_name"),
            fields,
        )
        if key in by_key:
            # exact duplicate of a record we've already seen in the same INPX/index
            continue
        by_key[key] = rec

    deduped = list(by_key.values())

    # --- Stage 2: duplicates by physical location (FOLDER + LIBID) ---
    # FOLDER's analog: container_relpath
    # LIBID's analog: lib_id
    seen_physical: set[tuple[str, str]] = set()
    deduped_physical: list[dict] = []

    for rec in deduped:
        folder = (rec.get("container_relpath") or "").strip()
        lib_id = (rec.get("lib_id") or "").strip()

        # Only consider as "same physical book" if we know BOTH
        if folder and lib_id:
            key2 = (folder.casefold(), lib_id.casefold())
            if key2 in seen_physical:
                # Another record that points to the same book file in the library structure
                # -> drop it, keep only the first one we saw
                continue
            seen_physical.add(key2)

        deduped_physical.append(rec)

    # --- Final sort: author → title → ext → container path → INPX name → lib_id ---
    def sort_key(r: dict) -> tuple:
        author = (r.get("author") or "").casefold()
        title = (r.get("title") or "").casefold()
        ext = (r.get("ext") or "").casefold()
        rel = (r.get("container_relpath") or "").casefold()
        inpx_name = os.path.basename(r.get("inpx_path") or "").casefold()
        lib_id = (r.get("lib_id") or "").casefold()
        return (author, title, ext, rel, inpx_name, lib_id)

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

    if context.args:
        args = list(context.args)
    else:
        text = (message.text or "").strip()
        args = text.split() if text else []

    if not args:
        await message.reply_text(
            "Please provide a search query, e.g.:\n"
            "  Asimov Robots\n"
            "  Asimov Robots epub\n"
        )
        return

    show_all = False
    if args and args[-1].lower() in ("--all", "+all"):
        show_all = True
        args = args[:-1]

    if not args:
        await message.reply_text("Использование: /find <ключевые слова>")
        return

    pattern = " ".join(args).strip()
    if not pattern:
        await message.reply_text("Необходимо указать ключевые слова.")
        return

    # Negative-only queries ("just -something") would match nearly the
    # whole catalog and poison the persistent search cache.
    positive_tokens, _negative_tokens = inpx_common.tokenize_query(pattern)
    if not positive_tokens:
        await message.reply_text(
            "Запрос должен содержать хотя бы одно слово без '-'.\n"
            "Примеры:\n"
            "  /find Пелевин\n"
            "  /find Пелевин -fb2"
        )
        return

    await message.reply_text(
        f"⌛ Ищу: {pattern}\n"
    )

    matches, truncated = await asyncio.to_thread(
        run_search_with_persistent_cache,
        pattern,
        MAX_MATCH_COLLECT,
    )

    if not matches:
        await message.reply_text("не найдено")
        return

    matches = dedupe_and_sort_matches(matches)
    total_matches = len(matches)

    key = _cache_key_from_update(update)
    if key is not None:
        MATCH_CACHE[key] = (matches, truncated)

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
                        callback_data="show_all_results",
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
        header_prefix="Matches",
    )


async def show_all_results_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    query = update.callback_query
    user = query.from_user if query else None
    if not user or user.id not in ALLOWED_USER_IDS:
        if query:
            try:
                await query.answer("Нет доступа", show_alert=True)
            except TelegramError:
                pass
        return

    # Old/inaccessible messages: query.message is None and we cannot
    # reply into the chat, so answer the callback itself.
    message = query.message if query else None
    if message is None:
        try:
            await query.answer(
                "Сообщение слишком старое. Повторите поиск, пожалуйста.",
                show_alert=True,
            )
        except TelegramError:
            pass
        return

    try:
        await query.answer()
    except TelegramError:
        pass

    key = _cache_key_from_update(update)
    cached = MATCH_CACHE.get(key) if key is not None else None
    if not cached or not cached[0]:
        await message.reply_text(
            "Результаты поиска недоступны. Повторите поиск еще раз."
        )
        return

    matches, truncated = cached
    await send_matches_list(
        message,
        matches,
        truncated=truncated,
        header_prefix="Все совпадения",
    )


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

    # Decide whether to convert or send as-is:
    # - no target_format given -> send original
    # - target_format == original -> send original
    # - else -> convert
    send_original = False
    if not target_format:
        send_original = True
    elif orig_format and target_format == orig_format:
        send_original = True

    if send_original:
        tmp_book_path, send_name = await asyncio.to_thread(
            extract_book_for_match,
            match,
        )

        if not tmp_book_path:
            await message.reply_text(
                "Запись была найдена, но книгу не получилось извлечь. Запросите другую книгу."
            )
            return

        try:
            with open(tmp_book_path, "rb") as f:
                await message.reply_document(
                    document=f,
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

    # Otherwise: convert to requested format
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
        with open(tmp_out_path, "rb") as f:
            await message.reply_document(
                document=f,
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

    # Get fields from INPX
    fields = match.get("fields")
    if not fields:
        # Shouldn't happen after we changed parse_inpx_record, but be defensive
        await message.reply_text(
            "Метаданные отсутствуют в INPX-каталоге"
        )
        return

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
            await asyncio.to_thread(_read_inpx_field_names, path) if path else None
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

    Send all catalog part files from cache as separate documents.
    Prefers the exact part list recorded by the last successful
    generate_catalog.py run, so parts of two generations are never mixed
    while regeneration is in progress.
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

    meta = None
    try:
        if os.path.isfile(CATALOG_META_PATH):
            with open(CATALOG_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
    except Exception as e:
        logger.warning("Failed to load catalog metadata in bot: %s", e)

    all_files = sorted(
        name
        for name in os.listdir(CACHE_DIR)
        if name.startswith("catalog-part") and name.endswith(".csv.zip")
    )

    # Prefer the exact part list from the last successful generation.
    part_names: list[str] = []
    if isinstance(meta, dict):
        parts = meta.get("parts")
        if isinstance(parts, list):
            part_names = [
                name
                for name in parts
                if isinstance(name, str) and name in all_files
            ]
    if not part_names:
        part_names = all_files

    if not part_names:
        await message.reply_text(
            "Экспорт каталога сейчас недоступен.\n"
            "Повторите попытку завтра."
        )
        return

    total_parts = len(part_names)
    generated_at = None
    if isinstance(meta, dict):
        generated_at = meta.get("generated_at")

    header_msg = f"Отправляю каталог в {total_parts} частях."
    if generated_at:
        header_msg += f"\nGenerated at: {generated_at}"
    await message.reply_text(header_msg)

    for idx, name in enumerate(part_names, start=1):
        path = os.path.join(CACHE_DIR, name)
        try:
            st = os.stat(path)
        except OSError:
            await message.reply_text(
                f"Не получилось послать том каталога {idx} ({name})."
            )
            continue

        if st.st_size > TELEGRAM_DOC_LIMIT_BYTES:
            await message.reply_text(
                f"Том {idx} ({name}, {format_mb(st.st_size)}) превышает лимит "
                f"Telegram {format_mb(TELEGRAM_DOC_LIMIT_BYTES)} и не может быть отправлен."
            )
            continue

        caption = (
            f"Catalog export – part {idx} of {total_parts}\n"
            f"Size: {st.st_size / (1024 * 1024):.2f} MB"
        )

        try:
            with open(path, "rb") as f:
                await message.reply_document(
                    document=f,
                    filename=name,
                    caption=caption,
                )
        except Exception as e:
            logger.error("Failed to send catalog part %s: %s", path, e)
            await message.reply_text(
                f"Не получилось послать том каталога {idx} ({name})."
            )


async def log_any_update(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    chat = update.effective_chat
    message = update.effective_message

    user_id = user.id if user else None
    username = user.username if user else None
    first_name = getattr(user, "first_name", None) if user else None
    last_name = getattr(user, "last_name", None) if user else None

    chat_id = chat.id if chat else None
    chat_type = chat.type if chat else None

    text = None
    content_type = None

    if message:
        if message.text:
            text = message.text
            content_type = "text"
        elif message.caption:
            text = message.caption
            # some kind of media with caption
            if message.document:
                content_type = "document"
            elif message.photo:
                content_type = "photo"
            elif message.audio:
                content_type = "audio"
            elif message.video:
                content_type = "video"
            else:
                content_type = "media"
        else:
            # non-text, non-caption content
            if message.document:
                content_type = "document"
            elif message.photo:
                content_type = "photo"
            elif message.audio:
                content_type = "audio"
            elif message.video:
                content_type = "video"
            elif message.sticker:
                content_type = "sticker"
            else:
                content_type = "other"

    logger.info(
        "Incoming update: user_id=%s username=%r first_name=%r last_name=%r "
        "chat_id=%s chat_type=%s content_type=%r text_len=%s",
        user_id,
        username,
        first_name,
        last_name,
        chat_id,
        chat_type,
        content_type,
        len(text) if text is not None else None,
    )
    # Full message text only at DEBUG level: journals may be readable by
    # more people than the bot's allowlist.
    if text is not None:
        logger.debug("Incoming message text: %r", text)

    # IMPORTANT: do not reply from here; this is logging-only
    return


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Exception while handling an update:", exc_info=context.error)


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
    await application.bot.set_my_commands(commands)

    global BOT_USERNAME
    me = await application.bot.get_me()
    BOT_USERNAME = me.username


async def post_shutdown(application: Application) -> None:
    # Best-effort final persist of the search cache.
    try:
        await asyncio.to_thread(_save_search_cache_to_disk, True)
    except Exception as e:
        logger.warning("Failed to persist search cache on shutdown: %s", e)


def main() -> None:
    load_config()

    application = (
        ApplicationBuilder()
        .token(BOT_TOKEN)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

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
        CallbackQueryHandler(
            show_all_results_callback,
            pattern="^show_all_results$",
            block=False,
        )
    )

    # Log every update
    application.add_handler(
        MessageHandler(filters.ALL, log_any_update),
        group=-1,
    )

    application.add_handler(
        MessageHandler(
            filters.COMMAND & allowed_users_filter,
            unknown_command,
        ),
        group=1,
    )
    application.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND & allowed_users_filter,
            check_inpx,
        ),
    )

    application.add_error_handler(error_handler)

    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
