#!/usr/bin/env python3
"""
Shared INPX handling for bot.py, generate_catalog.py and dupe-checker.py.

Keeping one implementation here makes sure that the bot's search, the
catalog exporter and the diagnostic tools always agree on:

  * how bot.conf is parsed (which INPX files are configured)
  * how INPX bytes are decoded (utf-8 first, cp1251 fallback)
  * how records are split and parsed
  * which records count as deleted
  * how a record's container file is resolved on disk (safely)
"""
from __future__ import annotations

import configparser
import logging
import os
import threading
import zipfile

logger = logging.getLogger(__name__)

# INPX record separator. Only ^D (\x04) is used for book records;
# structure.info internally uses ';' and is parsed separately.
SEPARATORS = ("\x04",)

# Inner files that are INPX archive metadata, never book records.
INPX_METADATA_BASENAMES = {"structure.info", "collection.info", "version.info"}

# Encodings tried when decoding INPX content, in order. cp1251 is the
# historical default for Russian libraries; utf-8 is checked first so that
# modern catalogs decode correctly.
INPX_ENCODINGS = ("utf-8", "cp1251")

# Hard cap for extracting a single book from its container (guards against
# zip bombs; anything larger cannot be sent by a bot anyway).
MAX_EXTRACT_BYTES = 200 * 1024 * 1024

_STREAM_COPY_CHUNK = 1024 * 1024


class ExtractTooLargeError(Exception):
    """Raised when a container member exceeds MAX_EXTRACT_BYTES."""


def decode_inpx_bytes(raw: bytes) -> str:
    """
    Decode INPX bytes as utf-8, falling back to cp1251.

    Never raises: as a last resort undecodable bytes are replaced with
    U+FFFD so that record structure is preserved. (The previous
    `errors="ignore"` behaviour silently deleted whole Cyrillic fields.)
    """
    for enc in INPX_ENCODINGS:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def split_record(line: str):
    """
    Split an INPX record line on the record separator.

    Returns (sep, parts) or (None, None) if no separator is found.
    """
    line = line.rstrip("\r\n")
    for sep in SEPARATORS:
        if sep in line:
            return sep, line.split(sep)
    return None, None


def tokenize_query(pattern: str) -> tuple[list[str], list[str]]:
    """
    Split a search pattern into (positive, negative) casefolded tokens.

    Tokens starting with '-' are negative (must NOT match). A query with
    no positive tokens would match nearly the whole catalog and is
    rejected by callers.
    """
    positive: list[str] = []
    negative: list[str] = []
    for tok in pattern.casefold().split():
        if tok.startswith("-") and len(tok) > 1:
            negative.append(tok[1:])
        elif tok:
            positive.append(tok)
    return positive, negative


def parse_inpx_record(line: str) -> dict | None:
    """
    Fixed schema (1-based field positions):

      1: author(s)
      3: title
      6: filename (no ext)
      8: library id
      10: extension
      13: container path

    Returns dict with:
      {
        "author": str,
        "title": str,
        "lib_id": str,
        "container_relpath": str,
        "inner_book_name": str,
        "ext": str,
        "fields": list[str],
      }
    or None on failure.
    """
    _, parts = split_record(line)
    if parts is None:
        return None

    # Need at least 13 fields (1-based -> index 12)
    if len(parts) < 13:
        return None

    author = parts[0].strip()              # field 1
    title = parts[2].strip()               # field 3
    filename = parts[5].strip()            # field 6
    lib_id = parts[7].strip()              # field 8
    ext = parts[9].strip()                 # field 10
    container_relpath = parts[12].strip()  # field 13

    if not filename or not ext or not container_relpath:
        return None

    ext_clean = ext.lstrip(".")
    if not ext_clean:
        return None

    lower_fname = filename.lower()
    lower_suffix = "." + ext_clean.lower()
    if lower_fname.endswith(lower_suffix):
        inner_book_name = filename
    else:
        inner_book_name = f"{filename}.{ext_clean}"

    return {
        "author": author,
        "title": title,
        "lib_id": lib_id,
        "container_relpath": container_relpath,
        "inner_book_name": inner_book_name,
        "ext": ext,
        "fields": parts,  # full raw fields for /info
    }


def resolve_container_path(inpx_path: str, relpath: str) -> str | None:
    """
    Resolve the container zip for a record, without leaving the library.

    Tries <inpx_dir>/<relpath> and <parent_of_inpx_dir>/<relpath>, but
    refuses absolute paths, '..' components and symlink escapes: INPX
    files are third-party data and must not be able to point the bot at
    arbitrary zips elsewhere on the filesystem.

    Returns the real (symlink-resolved) path if the file exists and is
    contained, otherwise None.
    """
    inpx_abs = os.path.abspath(inpx_path)
    inpx_dir = os.path.dirname(inpx_abs)
    parent_dir = os.path.dirname(inpx_dir)

    rel = (relpath or "").strip().replace("\\", "/")
    parts = [p for p in rel.split("/") if p and p != "."]
    if not parts:
        return None
    if any(p == ".." for p in parts):
        logger.warning(
            "Rejected container path with '..' outside the library: %r", relpath
        )
        return None
    rel_clean = "/".join(parts)

    roots: list[str] = []
    for root in (inpx_dir, parent_dir):
        if root and root not in roots:
            roots.append(root)

    for root in roots:
        candidate = os.path.join(root, rel_clean)
        real_root = os.path.realpath(root)
        real = os.path.realpath(candidate)
        # Defence in depth: even a symlinked path component must keep the
        # resolved file inside one of the allowed roots.
        if real != real_root and not real.startswith(real_root + os.sep):
            logger.warning(
                "Container path %r escapes library root %s; rejected", relpath, root
            )
            continue
        if os.path.isfile(real):
            return real
    return None


# --- structure.info handling (cached, thread-safe) ---

_FIELD_NAMES_CACHE: dict[str, list[str] | None] = {}
_FIELD_NAMES_LOCK = threading.Lock()
_CACHE_MISS = object()


def read_inpx_field_names(inpx_path: str) -> list[str] | None:
    """
    Return the field names from structure.info, positionally.

    Empty positions are preserved as "" so callers can map fields to
    positions correctly (dropping them would shift every following
    column). Returns None if structure.info is missing or unusable.
    The result (including None) is cached per INPX file.
    """
    with _FIELD_NAMES_LOCK:
        cached = _FIELD_NAMES_CACHE.get(inpx_path, _CACHE_MISS)
        if cached is not _CACHE_MISS:
            return cached

    names = _read_inpx_field_names_uncached(inpx_path)

    with _FIELD_NAMES_LOCK:
        _FIELD_NAMES_CACHE[inpx_path] = names
    return names


def find_del_index(inpx_path: str) -> int | None:
    """
    Return the 0-based index of the DEL field declared in structure.info,
    or None when there is no usable structure.info / DEL field.
    """
    names = read_inpx_field_names(inpx_path)
    if not names:
        return None
    for i, name in enumerate(names):
        if name.strip().upper() == "DEL":
            return i
    return None


def _find_structure_info_name(names) -> str | None:
    # Exact root-level name first, then a nested one (dir/structure.info).
    for name in names:
        if name == "structure.info":
            return name
    for name in names:
        if name.endswith("/structure.info"):
            return name
    return None


def _read_inpx_field_names_uncached(inpx_path: str) -> list[str] | None:
    try:
        with zipfile.ZipFile(inpx_path, "r") as zf:
            struct_name = _find_structure_info_name(zf.namelist())
            if not struct_name:
                return None
            raw = zf.read(struct_name)
    except Exception as e:
        logger.warning("Failed to read structure.info from %s: %s", inpx_path, e)
        return None

    text = decode_inpx_bytes(raw)

    header_line = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#") or line.startswith(";") or line.startswith("//"):
            continue
        header_line = line
        break

    if not header_line or ";" not in header_line:
        if header_line:
            logger.warning(
                "structure.info in %s does not contain ';' separator; "
                "field names will not be available",
                inpx_path,
            )
        return None

    # Positional names, empty positions preserved as "".
    return [p.strip() for p in header_line.split(";")]


# --- deleted-record handling ---

def check_deleted_and_maybe_parse(
    inpx_path: str,
    line: str,
    line_stripped: str,
    del_index: int | None,
) -> tuple[bool, dict | None]:
    """
    Deletion logic for a single INPX record line.

    Returns (is_deleted, parsed_record_or_none).

    - If del_index is not None:
        * Interpret parts[del_index] == "1" as a logical delete and skip.
    - If del_index is None (no structure.info / no DEL field):
        * Heuristic:
            1) Check field #9 (1-based; index 8). If it's "1":
                 - parse record, resolve container path, and if the book
                   file cannot be resolved -> treat as deleted.
            2) Otherwise, check the last field. If it's "1":
                 - same existence check.
        * We only skip if the flag is "1" AND the underlying file cannot
          be resolved. If the file exists, we keep the record.
    """
    # We always need to be able to split the line into fields
    _, parts = split_record(line_stripped)
    if parts is None:
        # Malformed line -> behave like "unusable record"
        return True, None

    # --- Case 1: proper DEL field from structure.info ---
    if del_index is not None:
        if len(parts) > del_index and parts[del_index].strip() == "1":
            # Catalog explicitly says this record is deleted
            return True, None
        # Not marked as deleted
        return False, None

    # --- Case 2: no structure.info / no DEL field: heuristic ---
    candidate_idx: int | None = None

    # 1-based field 9 -> index 8
    CANDIDATE_9TH = 8
    if len(parts) > CANDIDATE_9TH and parts[CANDIDATE_9TH].strip() == "1":
        candidate_idx = CANDIDATE_9TH
    else:
        # If 9th is not "1" (or doesn't exist), try last field
        last_idx = len(parts) - 1
        if last_idx >= 0 and parts[last_idx].strip() == "1":
            candidate_idx = last_idx

    if candidate_idx is None:
        # No candidate DEL bit we recognize -> keep record
        return False, None

    # We saw a "1" in a candidate DEL field - verify by checking book file existence
    parsed = parse_inpx_record(line)
    if not parsed:
        # Malformed record with DEL-like flag -> treat as deleted
        return True, None

    container_abs = resolve_container_path(inpx_path, parsed["container_relpath"])

    if not container_abs:
        # Flag is 1 and book file cannot be found -> treat as deleted
        return True, None

    # File exists, so ignore the flag; reuse parsed
    return False, parsed


# --- container member helpers ---

def locate_book_member(cf: zipfile.ZipFile, inner_book_name: str) -> str | None:
    """
    Find the archive member for a book inside its container zip:
    exact name first, then a basename match.
    """
    try:
        cf.getinfo(inner_book_name)
        return inner_book_name
    except KeyError:
        pass
    for m in cf.namelist():
        if os.path.basename(m) == inner_book_name:
            return m
    return None


def copy_member_stream(src, dst=None, cap: int = MAX_EXTRACT_BYTES) -> int:
    """
    Stream-copy a zip member (in chunks), counting bytes; enforce a size
    cap. Never loads the whole member into memory.

    Returns the total number of bytes read. Raises ExtractTooLargeError
    if the member exceeds `cap` bytes.
    """
    total = 0
    while True:
        chunk = src.read(_STREAM_COPY_CHUNK)
        if not chunk:
            return total
        total += len(chunk)
        if total > cap:
            raise ExtractTooLargeError(f"member exceeds {cap} bytes")
        if dst is not None:
            dst.write(chunk)


# --- CSV safety ---

def sanitize_csv_cell(value: str) -> str:
    """
    Neutralise spreadsheet formula injection in CSV cells.

    Cells that start with '=', '+', '-', '@' or a tab are prefixed with
    an apostrophe so that Excel/LibreOffice/Sheets treat them as text.
    """
    if value[:1] in ("=", "+", "-", "@", "\t"):
        return "'" + value
    return value


# --- bot.conf parsing (shared, so all tools see the same file set) ---

def load_inpx_files(raw_value: str) -> list[str]:
    """
    Parse the inpx_files value from bot.conf.

    Accepts comma- and newline-separated entries with optional
    surrounding quotes, and expands '~'. No inline comment handling:
    a path containing '#' or ';' is kept verbatim (it simply will not
    exist if it was meant as a comment).
    """
    files: list[str] = []
    for line in raw_value.splitlines():
        for part in line.split(","):
            part = part.strip()
            if not part:
                continue
            if len(part) >= 2 and part[0] == part[-1] and part[0] in ("'", '"'):
                part = part[1:-1].strip()
            if not part:
                continue
            files.append(os.path.expanduser(part))
    return files


def load_inpx_files_from_bot_conf(config_path: str) -> list[str]:
    """
    Read inpx_files from bot.conf. Raises ValueError on any problem.
    """
    cfg = configparser.ConfigParser()
    if not cfg.read(config_path):
        raise ValueError(f"Could not read config file: {config_path}")
    if "bot" not in cfg:
        raise ValueError("[bot] section missing in config file")
    raw = cfg["bot"].get("inpx_files", "").strip()
    files = load_inpx_files(raw)
    if not files:
        raise ValueError("inpx_files is missing or empty in [bot] section")
    return files
