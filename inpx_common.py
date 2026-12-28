#!/usr/bin/env python3
"""
Shared INPX handling for bot.py, generate_catalog.py and search_index.py.

Keeping one implementation here makes sure that the bot's search, the
catalog exporter and the search index always agree on:

  * how bot.conf is parsed (which INPX files are configured)
  * how INPX bytes are decoded (utf-8 first, cp1251 fallback)
  * how records are split and parsed
  * which records count as deleted
  * how a record's container is resolved on disk (safely): a zip archive,
    or a folder of loose files read through the same interface
"""
from __future__ import annotations

import configparser
import contextlib
import io
import json
import logging
import os
import re
import selectors
import signal
import struct
import subprocess
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# INPX record separator. Only ^D (\x04) is used for book records;
# structure.info internally uses ';' and is parsed separately.
SEPARATOR = "\x04"

# Book file extensions, in the order a wrapper's contents are preferred
# (make_inpx builds its catalogs around the same list). The EXT field of
# a record can carry one of these for a file that has none on disk, so a
# LooseContainer lists such a file under each of them. The tail order is
# deliberate: a wrapper holding several formats prefers the book over a
# comic (cbr/cbz) and that over a single scan image (tif); the zip'd
# formats (htmlz, cbz) are served whole like any other file, since the
# wrapper branch only ever unwraps rar/zip extensions.
BOOK_EXTS = ("epub", "pdf", "mobi", "azw", "azw3", "azw4", "kfx", "lit",
             "html", "htm", "doc", "docx", "rtf", "fb2", "txt", "pdb",
             "prc", "lrf", "mht", "chm", "djvu", "odt", "rb", "imp",
             "tpz", "xhtml", "cbr", "cbz", "htmlz", "tif")

# A loose-files catalog (make_inpx) keeps the format of an extension-less
# book in a trailing "(fmt)" tag of its file name; the record's EXT field
# repeats that tag. The tag, not the record, decides whether such a file
# is a book: a record must not claim an arbitrary extension-less file
# (id_rsa, .env) of a mixed-use directory as one.
EXT_TAG_RE = re.compile(r"\((%s)\)$" % "|".join(BOOK_EXTS), re.IGNORECASE)

# Inner files that are INPX archive metadata, never book records.
INPX_METADATA_BASENAMES = {"structure.info", "collection.info", "version.info"}

# Encodings tried when decoding INPX content, in order. cp1251 is the
# historical default for Russian libraries; utf-8 is checked first so that
# modern catalogs decode correctly.
INPX_ENCODINGS = ("utf-8", "cp1251")

# Default cap for extracting a single book from its container (guards
# against zip bombs) when the caller sets no limit; /get passes its send
# limit instead, which a local Bot API server raises to 700 MB.
MAX_EXTRACT_BYTES = 200 * 1024 * 1024

# unrar transliterates non-ASCII member names to "?" in a non-UTF-8
# locale, and systemd services run in the C locale: force a UTF-8 one so
# listings and extractions name members the same way everywhere.
_UNRAR_ENV = {"LC_ALL": "C.UTF-8", "PATH": os.environ.get("PATH", "")}

# A wrapper is third-party data, and unrar on a crafted one is untrusted
# work: a solid archive can burn CPU for a very long time before its
# first output byte, which no cap on emitted bytes can see (it would pin
# one of the bot's few update workers). Every unrar run therefore gets a
# deadline and its own process group, killed whole on breach, and every
# captured listing is capped, or a crafted one would be buffered without
# end. Generous for real libraries (a wrapper holds one book, and unrar
# unpacks at tens of MB/s, well under the deadline for the 700 MB a
# local Bot API server admits), bounded for hostile ones.
UNRAR_TIMEOUT_SECONDS = 120
_UNRAR_LIST_CAP_BYTES = 16 * 1024 * 1024

_STREAM_COPY_CHUNK = 1024 * 1024

# Field positions (0-based) assumed when an INPX has no structure.info.
# DEL is field 9 in every known layout.
DEFAULT_DEL_INDEX = 8
# No FOLDER column without structure.info: in the plain MyHomeLib default
# layout field 13 is LIBRATE (the old guess here made a rated book's rating
# its container), and the container is named after the index file instead.
DEFAULT_FOLDER_INDEX = None
# LANG is field 12 in the plain MyHomeLib default layout.
DEFAULT_LANG_INDEX = 11

# --- parsing limits: an INPX is third-party data ---
# A catalog is decompressed and parsed only within these bounds. Real
# catalogs run to ~2M records and under 1 GB decompressed (see README);
# the caps sit far above that, so a legitimate catalog never trips them,
# while a small hostile one cannot force unbounded allocation, CPU or
# generated output. Crossing a cap raises InpxLimitError, which callers
# treat like any failed read: the bot marks that catalog failed and
# serves the others, the generator and the index build keep the previous
# output. The cgroup limits of the shipped services remain as backstop.
MAX_INPX_MEMBERS = 100_000                 # index files in one INPX
MAX_INPX_RECORDS = 5_000_000               # non-blank lines in one INPX
MAX_INPX_UNCOMPRESSED_BYTES = 4 * 1024**3  # decompressed index bytes in one INPX
MAX_INPX_LINE_BYTES = 256 * 1024           # one record line
MAX_STRUCTURE_INFO_BYTES = 1024**2         # structure.info, decompressed
MAX_STRUCTURE_INFO_FIELDS = 64             # columns one structure.info may declare
# A search keeps every matching record (up to bot.MAX_MATCH_COLLECT, cached
# for an hour), so a record is capped far below MAX_INPX_LINE_BYTES: the
# longest real record (a Flibusta anthology, 2026-12) is ~6900 characters;
# a padded one is refused at parse.
MAX_RECORD_CHARS = 16384
# Every query word is checked against every scanned line: words past this
# many (after duplicates are dropped) are ignored.
MAX_QUERY_TOKENS = 50

# Caps on what any zip opened here (an INPX or a book container) may
# declare, checked from the file tail before it is opened: zipfile
# buffers the whole central directory at open (one ZipInfo per member,
# namelist() the names again), so a crafted archive declaring millions of
# members, or a giant central directory, is an out-of-memory kill, not a
# parsing failure the MAX_INPX_* caps above can still catch. A zip that
# under-declares only skips the check: zipfile never reads more than
# these two fields say. Real archives sit orders of magnitude below.
MAX_ZIP_MEMBERS = 2_000_000
MAX_ZIP_CENTRAL_DIR_BYTES = 512 * 1024 * 1024


class InpxLimitError(Exception):
    """An INPX crossed a parsing limit (MAX_INPX_*); its data is untrusted."""


class ExtractTooLargeError(Exception):
    """Raised when a container member exceeds MAX_EXTRACT_BYTES."""


class ExtractTimedOutError(Exception):
    """Raised when an unrar run crosses UNRAR_TIMEOUT_SECONDS."""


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


def iter_inpx_lines(inpx_path: str):
    """
    Yield (inner_name, line) for every non-blank line of every index file
    inside an INPX, decoded; archive metadata files are skipped.
    Errors propagate: every caller must know when a catalog was cut short.

    Parsing is capped (see the MAX_INPX_* limits): a hostile catalog fails
    with InpxLimitError instead of forcing unbounded decompression, memory
    or record counts. The members' declared sizes are checked before the
    first byte is decompressed, and the bytes actually read are counted
    too: zipfile stops a member at its declared size, but the limits must
    not depend on that.
    """
    _refuse_oversized_zip(inpx_path)
    with zipfile.ZipFile(inpx_path, "r") as zf:
        members = [
            zi for zi in zf.infolist()
            if not zi.is_dir()
            and os.path.basename(zi.filename) not in INPX_METADATA_BASENAMES
        ]
        if len(members) > MAX_INPX_MEMBERS:
            raise InpxLimitError(
                f"{inpx_path}: {len(members)} index files "
                f"(max {MAX_INPX_MEMBERS})"
            )
        declared = sum(zi.file_size for zi in members)
        if declared > MAX_INPX_UNCOMPRESSED_BYTES:
            raise InpxLimitError(
                f"{inpx_path}: index files declare {declared} bytes "
                f"(max {MAX_INPX_UNCOMPRESSED_BYTES})"
            )
        total = 0
        records = 0
        for zi in members:
            with zf.open(zi, "r") as f:  # the ZipInfo: a name would open the last of duplicates
                while True:
                    # readline with a bound, or a member that is one huge
                    # line without a newline would be read whole.
                    raw_line = f.readline(MAX_INPX_LINE_BYTES + 1)
                    if not raw_line:
                        break
                    if len(raw_line) > MAX_INPX_LINE_BYTES:
                        raise InpxLimitError(
                            f"{inpx_path}: a line of {zi.filename} exceeds "
                            f"{MAX_INPX_LINE_BYTES} bytes"
                        )
                    total += len(raw_line)
                    records += 1
                    if total > MAX_INPX_UNCOMPRESSED_BYTES or records > MAX_INPX_RECORDS:
                        raise InpxLimitError(
                            f"{inpx_path}: crossed a parsing limit after "
                            f"{total} bytes / {records} lines"
                        )
                    line = decode_inpx_bytes(raw_line)
                    if line.strip():
                        yield zi.filename, line


def split_record(line: str) -> list[str] | None:
    """
    Split an INPX record line on the record separator.
    Returns the fields, or None if the line has no separator.
    """
    line = line.rstrip("\r\n")
    if SEPARATOR not in line:
        return None
    return line.split(SEPARATOR)


def tokenize_query(pattern: str) -> tuple[list[str], list[str]]:
    """
    Split a search pattern into (positive, negative) casefolded tokens.

    Tokens starting with '-' are negative (must NOT match). A query with
    no positive tokens would match nearly the whole catalog and is
    rejected by callers.
    """
    positive: list[str] = []
    negative: list[str] = []
    for tok in dict.fromkeys(pattern.casefold().split()):
        if len(positive) + len(negative) >= MAX_QUERY_TOKENS:
            break
        if tok.startswith("-") and len(tok) > 1:
            negative.append(tok[1:])
        elif tok:
            positive.append(tok)
    return positive, negative


def line_matches(line_cf: str, positive: list[str], negative: list[str]) -> bool:
    """
    The search rule, shared by the catalog scan and the index: every
    positive token and no negative one occurs in the casefolded line.
    """
    return all(n in line_cf for n in positive) and not any(n in line_cf for n in negative)


def parse_inpx_record(
    line: str,
    folder_index: int | None = DEFAULT_FOLDER_INDEX,
    index_inner_name: str = "",
) -> dict | None:
    """
    Fixed schema (1-based field positions, the same in every known layout):

      1: author(s)
      3: title
      6: filename (no ext)
      8: library id
      10: extension (a book extension, see BOOK_EXTS; anything else is
          not a book of this library and the record is refused)

    The container zip is the FOLDER field at `folder_index` (see
    catalog_layout). When there is no such field or it is empty, the
    INPX convention applies: the container is named after the index file,
    "<name>.inp" -> "<name>.zip".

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
    if len(line) > MAX_RECORD_CHARS:
        return None
    parts = split_record(line)
    if parts is None:
        return None

    # Need at least 10 fields (extension is field 10)
    if len(parts) < 10:
        return None

    author = parts[0].strip()              # field 1
    title = parts[2].strip()               # field 3
    filename = parts[5].strip()            # field 6
    lib_id = parts[7].strip()              # field 8
    ext = parts[9].strip()                 # field 10

    container_relpath = ""
    if folder_index is not None and len(parts) > folder_index:
        container_relpath = parts[folder_index].strip()
    if not container_relpath and index_inner_name:
        container_relpath = (
            os.path.splitext(os.path.basename(index_inner_name))[0] + ".zip"
        )

    if not filename or not ext or not container_relpath:
        return None

    ext_clean = ext.lstrip(".")
    if not ext_clean:
        return None
    # The EXT field is the record's claim of what its file is, and the
    # matched container member always carries exactly it (by full or
    # basename). A claim outside BOOK_EXTS names no book of this library:
    # no container resolution, listing or extraction may serve it. A
    # mixed-use parent can hold the operator's own archives, and their
    # members (bot.conf inside a backup zip) are not library data.
    if ext_clean.lower() not in BOOK_EXTS:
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
    Resolve the container of a record — a zip archive or a directory of
    loose files — without leaving the library.

    Tries <inpx_dir>/<relpath> and <parent_of_inpx_dir>/<relpath> (the
    parent only if it is not the filesystem root, which would open the
    whole disk), but refuses '..' components and symlink escapes: INPX
    files are third-party data and must not be able to point the bot at
    arbitrary containers elsewhere on the filesystem.

    Returns the real (symlink-resolved) path if the container exists and
    is contained, otherwise None.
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

    roots = [inpx_dir]
    if parent_dir != inpx_dir and parent_dir != os.path.dirname(parent_dir):
        roots.append(parent_dir)

    for root in roots:
        candidate = os.path.join(root, rel_clean)
        real_root = os.path.realpath(root)
        real = os.path.realpath(candidate)
        # Defence in depth: even a symlinked path component must keep the
        # resolved file inside one of the allowed roots.
        # join(..., "") adds a trailing separator, except to "/" itself.
        if not real.startswith(os.path.join(real_root, "")):
            logger.warning(
                "Container path %r escapes library root %s; rejected", relpath, root
            )
            continue
        if os.path.isfile(real) or os.path.isdir(real):
            return real
    return None


# --- structure.info handling ---


def field_index_from_names(names, field: str, default: int | None) -> int | None:
    """
    Return the 0-based index of `field` in already-read structure.info
    names. Without names (no usable structure.info) return `default`;
    with names that do not declare the field return None.
    """
    if not names:
        return default
    for i, name in enumerate(names):
        if name.strip().upper() == field:
            return i
    return None


def catalog_layout(inpx_path: str) -> tuple[int | None, int | None, int | None]:
    """
    The (DEL, FOLDER, LANG) field positions of a catalog, from one
    structure.info read, with the defaults when it has none. The scan, the
    index and the CSV export must all read the same columns.
    """
    names = read_inpx_field_names(inpx_path)
    return (
        field_index_from_names(names, "DEL", DEFAULT_DEL_INDEX),
        field_index_from_names(names, "FOLDER", DEFAULT_FOLDER_INDEX),
        field_index_from_names(names, "LANG", DEFAULT_LANG_INDEX),
    )


def _find_structure_info_name(names) -> str | None:
    # Exact root-level name first, then a nested one (dir/structure.info).
    for name in names:
        if name == "structure.info":
            return name
    for name in names:
        if name.endswith("/structure.info"):
            return name
    return None


def read_inpx_field_names(inpx_path: str) -> list[str] | None:
    """
    Return the field names from structure.info, positionally.

    Empty positions are preserved as "" so callers can map fields to
    positions correctly (dropping them would shift every following
    column). Returns None if structure.info is missing or unusable.

    Not cached on purpose: the INPX can be replaced while the bot runs,
    and a failed read must not stick until restart.
    """
    try:
        _refuse_oversized_zip(inpx_path)
        with zipfile.ZipFile(inpx_path, "r") as zf:
            struct_name = _find_structure_info_name(zf.namelist())
            if not struct_name:
                return None
            # Capped read, not zf.read: structure.info is third-party data
            # too, and a hostile one must not be decompressed whole.
            with zf.open(struct_name, "r") as f:
                raw = f.read(MAX_STRUCTURE_INFO_BYTES + 1)
    except Exception as e:
        logger.warning("Failed to read structure.info from %s: %s", inpx_path, e)
        return None

    if len(raw) > MAX_STRUCTURE_INFO_BYTES:
        logger.warning(
            "structure.info in %s is larger than %d bytes; field names ignored",
            inpx_path, MAX_STRUCTURE_INFO_BYTES,
        )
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
    names = [p.strip() for p in header_line.split(";")]
    if len(names) > MAX_STRUCTURE_INFO_FIELDS:
        logger.warning(
            "structure.info in %s declares %d fields (max %d); "
            "field names ignored",
            inpx_path, len(names), MAX_STRUCTURE_INFO_FIELDS,
        )
        return None
    return names


# --- deleted-record handling ---

def is_deleted_record(line: str, del_index: int | None) -> bool:
    """
    True if the record's DEL field (see catalog_layout) is "1".
    A line without a record separator is unusable and counts as deleted.
    """
    parts = split_record(line)
    if parts is None:
        return True
    return (
        del_index is not None
        and len(parts) > del_index
        and parts[del_index].strip() == "1"
    )


# --- deleted records: replaced versions vs books taken off the site ---

def title_key(author: str, title: str) -> int:
    """A book's identity across versions and catalogs: author and title.
    A hash, valid only in the process that computed it."""
    return hash((author.strip().casefold(), title.strip().casefold()))


# --- container member helpers ---

class _PatchedReader(io.RawIOBase):
    """A read-only file that shows `data` instead of its bytes at `offset`."""

    def __init__(self, f, offset: int, data: bytes):
        self.f, self.offset, self.data = f, offset, data

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, pos, whence=io.SEEK_SET):
        return self.f.seek(pos, whence)

    def tell(self):
        return self.f.tell()

    def readinto(self, buffer):
        start = self.f.tell()
        n = self.f.readinto(buffer)
        lo, hi = max(start, self.offset), min(start + n, self.offset + len(self.data))
        if lo < hi:
            buffer[lo - start:hi - start] = self.data[lo - self.offset:hi - self.offset]
        return n

    def close(self):
        self.f.close()
        super().close()


class _OwningZipFile(zipfile.ZipFile):
    """A ZipFile on a file object it closes with itself."""

    def __init__(self, fileobj):
        self._owned = fileobj
        super().__init__(fileobj)

    def close(self):
        try:
            super().close()
        finally:
            self._owned.close()


def _zip64_record_size_fix(path: str) -> int | None:
    """
    Offset of the size field of a zip64 end-of-central-directory record that
    states its whole length (56) instead of the length after that field (44),
    as the archiver of some Lib.rus.ec archives over 4 GB wrote it; None if
    the archive does not have exactly this defect.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - 4096))
        start = f.tell()
        tail = f.read()
    eocd = tail.rfind(b"PK\x05\x06")
    locator, record = eocd - 20, eocd - 76  # no zip64 extensible data
    if record < 0 or tail[locator:locator + 4] != b"PK\x06\x07":
        return None
    _, disk, record_offset, disks = struct.unpack("<IIQI", tail[locator:locator + 20])
    if (tail[record:record + 4] != b"PK\x06\x06" or record_offset != start + record
            or struct.unpack("<Q", tail[record + 4:record + 12])[0] != 56):
        return None
    return start + record + 4


def _zip_declared_sizes(path: str) -> tuple[int, int] | None:
    """
    (members, central-directory bytes) a zip's end-of-central-directory
    records declare, read from the file tail without opening the archive,
    or None when the tail holds no consistent EOCD (zipfile then reports
    the file its own way). zip64 records are followed when the EOCD's
    fields carry the zip64 markers.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - 65557))  # the EOCD and its whole possible comment
        tail = f.read()
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0 or eocd + 22 > len(tail):
            return None
        # A signature inside the file comment would fake an EOCD: only one
        # whose comment length reaches exactly the file end is the real one.
        if eocd + 22 + struct.unpack("<H", tail[eocd + 20:eocd + 22])[0] != len(tail):
            return None
        members = struct.unpack("<H", tail[eocd + 10:eocd + 12])[0]
        cd_bytes = struct.unpack("<I", tail[eocd + 12:eocd + 16])[0]
        if members == 0xFFFF or cd_bytes == 0xFFFFFFFF:
            # zip64: the locator sits right before the EOCD and names the record.
            locator = eocd - 20
            if locator >= 0 and tail[locator:locator + 4] == b"PK\x06\x07":
                f.seek(struct.unpack("<Q", tail[locator + 8:locator + 16])[0])
                record = f.read(48)
                # The mis-sized Lib.rus.ec records (see _zip64_record_size_fix)
                # are damaged only in their own size field, not these two.
                if len(record) == 48 and record[:4] == b"PK\x06\x06":
                    return (struct.unpack("<Q", record[32:40])[0],
                            struct.unpack("<Q", record[40:48])[0])
        return members, cd_bytes


def _refuse_oversized_zip(path: str) -> None:
    """
    Raise InpxLimitError when a zip's end records declare more members or
    central-directory bytes than the caps allow, before zipfile would
    buffer either. Callers treat the error like any unreadable archive.
    """
    sizes = _zip_declared_sizes(path)
    if sizes is None:
        return
    members, cd_bytes = sizes
    if members > MAX_ZIP_MEMBERS or cd_bytes > MAX_ZIP_CENTRAL_DIR_BYTES:
        raise InpxLimitError(
            f"{path} declares {members} members and {cd_bytes} bytes of "
            f"central directory (max {MAX_ZIP_MEMBERS} members, "
            f"{MAX_ZIP_CENTRAL_DIR_BYTES} bytes)"
        )


def _kill_unrar_group(p: subprocess.Popen) -> None:
    # SIGKILL, not SIGTERM: a run that crossed its bounds must not get a
    # vote in how fast it leaves. The group covers children; unrar's own
    # pid is the group id, because every run starts a new session.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(p.pid, signal.SIGKILL)


def _run_unrar(argv: list[str], cap: int, what: str) -> tuple[bytes, int] | None:
    """
    Run unrar and capture at most `cap` stdout bytes within
    UNRAR_TIMEOUT_SECONDS. Returns (stdout, returncode), or None when
    unrar cannot run or crosses a bound — its process group is killed
    then, so a hostile wrapper cannot outlast or outgrow them.
    """
    try:
        p = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_UNRAR_ENV,
            start_new_session=True,
        )
    except OSError as e:  # no unrar, or not executable
        logger.warning("Cannot %s (%s)", what, e)
        return None
    out = bytearray()
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ)
    try:
        deadline = time.monotonic() + UNRAR_TIMEOUT_SECONDS
        while len(out) < cap:
            remaining = deadline - time.monotonic()
            # select() with a negative timeout would raise, so the
            # remaining time is checked first; an empty result is the
            # deadline arriving with no output.
            if remaining <= 0 or not sel.select(remaining):
                break
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:  # EOF: unrar closed its stdout
                break
            out += chunk
        if len(out) >= cap:
            logger.warning("Cannot %s: it emitted over %d bytes (killed)",
                           what, cap)
            return None
        try:
            # EOF does not promise the process left; the leftover deadline
            # bounds a run that closed its stdout but lingers.
            return bytes(out), p.wait(max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            logger.warning("Cannot %s: it crossed its %ss deadline (killed)",
                           what, UNRAR_TIMEOUT_SECONDS)
            return None
    finally:
        if p.poll() is None:
            _kill_unrar_group(p)
        p.stdout.close()
        p.wait()
        sel.close()


class _RarPipe:
    """unrar's stdout as a readable, closeable file-like stream.

    unrar runs in its own process group under the deadline: a hostile
    solid wrapper can burn CPU before its first output byte, unseen by
    copy_member_stream's cap on emitted bytes. Past the deadline the
    group is killed and reads raise ExtractTimedOutError."""

    def __init__(self, wrapper: str, inner: str):
        self._p = subprocess.Popen(
            ["unrar", "p", "-inul", wrapper, inner],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_UNRAR_ENV,
            start_new_session=True,
        )
        self._f = self._p.stdout
        self._timed_out = False
        # A watchdog, not a read-time check: a read of an empty pipe
        # blocks, so only a timer notices an unrar that stays silent.
        self._watchdog = threading.Timer(UNRAR_TIMEOUT_SECONDS, self._expire)
        self._watchdog.daemon = True
        self._watchdog.start()

    def _expire(self) -> None:
        if self._p.poll() is None:
            self._timed_out = True
            _kill_unrar_group(self._p)

    def read(self, n: int = -1) -> bytes:
        data = self._f.read(n)
        if self._timed_out:
            # unrar was killed mid-stream: whatever was read is truncated.
            raise ExtractTimedOutError(
                f"unrar crossed its {UNRAR_TIMEOUT_SECONDS}s deadline"
            )
        return data

    def close(self) -> None:
        try:
            self._f.close()
        finally:
            # The consumer is done (or failed on the emitted-bytes cap);
            # SIGPIPE would end unrar, but the group is killed regardless
            # so close can never hang on a wedged run.
            if self._p.poll() is None:
                _kill_unrar_group(self._p)
            self._p.wait()
            self._watchdog.cancel()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _ZipMember:
    """A member of a nested zip, closing the zip with itself."""

    def __init__(self, zf: zipfile.ZipFile, member):
        self._zf, self._m = zf, member

    def read(self, n: int = -1) -> bytes:
        return self._m.read(n)

    def close(self) -> None:
        try:
            self._m.close()
        finally:
            self._zf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def resolves_inside(root: str, path: str) -> bool:
    """The path is a file inside root once symlinks are resolved, so a
    symlinked entry cannot expose or serve a file from outside it."""
    if not os.path.isfile(path):
        return False
    # join(..., "") adds a trailing separator, except to "/" itself.
    return os.path.realpath(path).startswith(
        os.path.join(os.path.realpath(root), ""))


class LooseContainer:
    """
    A directory of book files behind the ZipFile interface the bot reads
    containers with (namelist, getinfo, open, read, close, context
    manager), so INPX records can point straight at a folder of loose
    files instead of a packed zip.

    A member name is a file's path relative to the directory;
    "<wrapper>/<inner path>" addresses a file inside a rar or zip wrapper
    of the directory, read from the wrapper on demand (unrar for rar,
    zipfile for zip). Names with '..' or absolute paths are refused, and so
    are symlinks that leave the directory, like resolve_container_path
    refuses them for the container itself — by namelist() and
    wrapper_members() as well, so an escaping symlink's existence, size
    or archive members are never indexed or cataloged.
    """

    def __init__(self, root: str):
        self.root = root
        self._names: list[str] | None = None
        self._wrappers: dict[str, list[str]] | None = None
        self._rar: dict[str, set[str]] = {}
        self._rar_sizes: dict[str, dict[str, int]] = {}
        self._magic: dict[str, str] = {}

    def _contained(self, path: str) -> bool:
        """The path is a file inside the root once symlinks are resolved:
        a symlinked member must not serve a file from outside the library."""
        return resolves_inside(self.root, path)

    def _direct(self, name: str) -> str | None:
        if not name or name.startswith("/") or ".." in name.split("/"):
            return None
        path = os.path.join(self.root, *name.split("/"))
        return path if self._contained(path) else None

    def _wrapper_kind(self, path: str) -> str:
        """"rar" or "zip" for a wrapper file: by extension, or — only for
        a file without any — by its first bytes (a bookz name can claim
        "(html)" for what is really an archive)."""
        ext = os.path.splitext(path)[1].lower()
        if ext in (".rar", ".zip"):
            return ext[1:]
        if ext or os.path.basename(path).startswith("."):
            return ""
        kind = self._magic.get(path)
        if kind is None:
            try:
                with open(path, "rb") as f:
                    head = f.read(8)
            except OSError:
                head = b""
            kind = ("rar" if head.startswith(b"Rar!\x1a\x07")
                    else "zip" if head.startswith(b"PK\x03\x04") else "")
            self._magic[path] = kind
        return kind

    def _wrapper_of(self, name: str) -> tuple[str, str] | None:
        """(wrapper path, inner path) when name addresses a file inside a
        rar/zip wrapper file of the directory, else None."""
        if not name or name.startswith("/") or ".." in name.split("/"):
            return None
        parts = name.split("/")
        for i in range(len(parts) - 1, 0, -1):
            cand = os.path.join(self.root, *parts[:i])
            if self._contained(cand) and self._wrapper_kind(cand):
                return cand, "/".join(parts[i:])
        return None

    def _rar_names(self, wrapper: str) -> set[str]:
        cached = self._rar.get(wrapper)
        if cached is None:
            # -idq would suppress the names too; the banner goes to
            # stderr, the names to stdout.
            out = _run_unrar(["unrar", "lb", wrapper],
                             _UNRAR_LIST_CAP_BYTES, f"list {wrapper}")
            if out is None:
                # unwelcome, unrunnable, or past the bounds (logged);
                # an unlistable rar cannot be read at /get either
                cached = set()
            elif out[1] != 0:
                # a rar that cannot even be listed cannot be read at
                # /get either; make_inpx excludes it the same way
                logger.warning("Cannot list %s (unrar rc=%d)",
                               wrapper, out[1])
                cached = set()
            else:
                cached = set(decode_inpx_bytes(out[0]).splitlines())
            self._rar[wrapper] = cached
        return cached

    def _rar_member_sizes(self, wrapper: str) -> dict[str, int]:
        """Declared unpacked size of every member of a rar wrapper, from
        unrar's technical listing: the preflight getinfo() reports, so a
        member declaring more than the caller's cap is refused before
        extraction starts. Empty when the listing is unusable (unrar
        absent or a different implementation); getinfo() then falls back
        to the wrapper's own size."""
        cached = self._rar_sizes.get(wrapper)
        if cached is None:
            cached = {}
            out = _run_unrar(["unrar", "lt", wrapper],
                             _UNRAR_LIST_CAP_BYTES, f"list {wrapper}")
            if out is not None and out[1] == 0:
                name = None
                for line in decode_inpx_bytes(out[0]).splitlines():
                    if line.startswith("Name:"):
                        name = line[5:].strip()
                    elif name and line.startswith("Size:"):
                        try:
                            size = int(line[5:].strip())
                        except ValueError:
                            continue
                        # duplicates: the largest declared copy decides
                        cached[name] = max(cached.get(name, 0), size)
            self._rar_sizes[wrapper] = cached
        return cached

    def _zip_names(self, wrapper: str) -> list[str]:
        try:
            _refuse_oversized_zip(wrapper)
            with zipfile.ZipFile(wrapper) as zf:
                return [i.filename for i in zf.infolist() if not i.is_dir()]
        except (zipfile.BadZipFile, OSError, InpxLimitError) as e:
            logger.warning("Cannot list %s (%s)", wrapper, e)
            return []

    def _resolve(self, name: str):
        """("file", path) / ("wrap", (wrapper, inner)) / (None, None).
        A name whose final extension has no file on disk is retried
        without it: a loose-files catalog keeps the extension in its EXT
        field, not in FILE (files without any extension).

        An ordinary file is served only under a book extension, and an
        extension-less one only when its "(fmt)" tag names the extension
        the record claims: the directory can be a mixed-use one (the
        bot's own /home/library holds bot.conf beside the catalogs), and
        a record must not serve a file that is not library data. Members
        of a rar/zip wrapper are the archive's own contents, like any
        zip container's, and pass as they are."""
        stem, ext = os.path.splitext(name)
        ext = ext.lstrip(".").lower()
        if ext in BOOK_EXTS:
            direct = self._direct(name)
            if direct:
                return "file", direct
        wrap = self._wrapper_of(name)
        if wrap:
            return "wrap", wrap
        if ext:
            m = EXT_TAG_RE.search(stem)
            if m and m.group(1).lower() == ext:
                direct = self._direct(stem)
                if direct:
                    return "file", direct
        return None, None

    def wrapper_members(self) -> dict[str, list[str]]:
        """
        {wrapper rel path: names inside it} for every rar/zip wrapper of
        the directory (by extension, or by magic for a file without one).
        Thousands of wrappers list in a thread pool: unrar is quick, but
        its process startup dominates. Unreadable wrappers map to [].
        """
        if self._wrappers is None:
            entries: list[tuple[str, str, str]] = []
            for dp, dns, fns in os.walk(self.root):
                dns.sort()
                for fn in sorted(fns):
                    path = os.path.join(dp, fn)
                    # a symlink leaving the library is not listed either:
                    # /get would refuse it, and listing it would read the
                    # outside archive it points at
                    if os.path.islink(path) and not self._contained(path):
                        continue
                    kind = self._wrapper_kind(path)
                    if kind:
                        entries.append((
                            os.path.relpath(path, self.root).replace(os.sep, "/"),
                            path, kind))

            def list_one(entry):
                rel, path, kind = entry
                if kind == "rar":
                    return rel, sorted(self._rar_names(path))
                return rel, self._zip_names(path)

            wrappers: dict[str, list[str]] = {}
            with ThreadPoolExecutor(max_workers=8) as pool:
                for rel, names in pool.map(list_one, entries):
                    wrappers[rel] = names
            self._wrappers = wrappers
        return self._wrappers

    def namelist(self) -> list[str]:
        """Every book file of the directory and, inside each rar/zip
        wrapper, every member of it (named "<wrapper>/<inner path>").
        Only what /get could serve is listed: a file of the (possibly
        mixed-use) directory that is not a book must not be indexed as
        one. An extension-less book carries its format in a trailing
        "(fmt)" tag and is listed under that extension, the way
        _resolve() finds it on /get."""
        if self._names is None:
            wrappers = self.wrapper_members()
            names: list[str] = []
            for dp, dns, fns in os.walk(self.root):
                dns.sort()
                for fn in sorted(fns):
                    path = os.path.join(dp, fn)
                    # only what /get could serve is listed (docstring above)
                    if os.path.islink(path) and not self._contained(path):
                        continue
                    rel = os.path.relpath(path, self.root).replace(os.sep, "/")
                    inners = wrappers.get(rel)
                    if inners is not None:
                        names += [f"{rel}/{n}" for n in inners]
                        continue
                    stem, ext = os.path.splitext(fn)
                    ext = ext.lstrip(".").lower()
                    if ext in BOOK_EXTS:
                        names.append(rel)
                    elif not ext and not fn.startswith("."):
                        m = EXT_TAG_RE.search(stem)
                        if m:
                            names.append(f"{rel}.{m.group(1).lower()}")
            self._names = names
        return self._names

    def getinfo(self, name: str) -> zipfile.ZipInfo:
        kind, what = self._resolve(name)
        if kind is None:
            raise KeyError(name)
        info = zipfile.ZipInfo(name)
        if kind == "file":
            info.file_size = os.path.getsize(what)
        else:
            wrapper, inner = what
            if self._wrapper_kind(wrapper) == "zip":
                with zipfile.ZipFile(wrapper) as zf:
                    info.file_size = zf.getinfo(inner).file_size
            else:
                if inner not in self._rar_names(wrapper):
                    raise KeyError(name)
                # The member's declared unpacked size is the preflight
                # against oversized books; when the listing gave none
                # (a different unrar, a broken archive) the wrapper's
                # own size stands in, as before.
                info.file_size = self._rar_member_sizes(wrapper).get(
                    inner, os.path.getsize(wrapper))
        return info

    def open(self, name: str, mode: str = "r"):
        if mode != "r":
            raise io.UnsupportedOperation("LooseContainer is read-only")
        kind, what = self._resolve(name)
        if kind == "file":
            return open(what, "rb")
        if kind == "wrap":
            wrapper, inner = what
            if self._wrapper_kind(wrapper) == "zip":
                _refuse_oversized_zip(wrapper)
                zf = zipfile.ZipFile(wrapper)
                try:
                    return _ZipMember(zf, zf.open(inner))
                except BaseException:
                    zf.close()
                    raise
            if inner not in self._rar_names(wrapper):
                raise KeyError(name)
            return _RarPipe(wrapper, inner)
        raise KeyError(name)

    def read(self, name: str) -> bytes:
        with self.open(name) as f:
            return f.read()

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_container(path: str):
    """
    Open a book container for reading: a directory of loose files (see
    LooseContainer), or a zip archive. Archives with a mis-sized zip64
    record (see _zip64_record_size_fix), which zipfile rejects although
    every other reader takes them, are read with that one field corrected
    in memory; the file is never changed.
    """
    if os.path.isdir(path):
        return LooseContainer(path)
    _refuse_oversized_zip(path)
    try:
        return zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as e:
        offset = _zip64_record_size_fix(path)
        if offset is None:
            raise
        logger.debug("Reading %s with its zip64 record size corrected (%s)", path, e)
    reader = _PatchedReader(open(path, "rb"), offset, struct.pack("<Q", 44))
    try:
        return _OwningZipFile(reader)
    except BaseException:
        reader.close()
        raise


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


def copy_member_stream(src, dst, cap: int = MAX_EXTRACT_BYTES) -> int:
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
        dst.write(chunk)


# --- CSV safety ---

def sanitize_csv_cell(value: str) -> str:
    """
    Neutralise spreadsheet formula injection in CSV cells.

    Cells that start with '=', '+', '-', '@', a tab, CR or LF are prefixed
    with an apostrophe so that Excel/LibreOffice/Sheets treat them as text.
    """
    if value[:1] in ("=", "+", "-", "@", "\t", "\r", "\n"):
        return "'" + value
    return value


# --- bot.conf parsing (shared, so all tools see the same file set) ---

def read_bot_section(config_path) -> configparser.SectionProxy:
    """
    Return the [bot] section of bot.conf. Raises ValueError on any problem.
    """
    # interpolation=None: '%' is a legal character in a file path, and the
    # default interpolation would crash the whole program on it.
    cfg = configparser.ConfigParser(interpolation=None)
    if not cfg.read(config_path):
        raise ValueError(
            f"Could not read config file: {config_path} "
            "(copy bot.conf.example to bot.conf)"
        )
    if "bot" not in cfg:
        raise ValueError("[bot] section missing in config file")
    return cfg["bot"]


def load_inpx_files(section) -> list[str]:
    """
    Parse inpx_files from the [bot] section of bot.conf.

    Accepts comma- and newline-separated entries with optional
    surrounding quotes, and expands '~'. No inline comment handling:
    a path containing '#' or ';' is kept verbatim (it simply will not
    exist if it was meant as a comment). A path listed twice is kept
    once. Raises ValueError if no file is configured.
    """
    files: list[str] = []
    for line in section.get("inpx_files", "").splitlines():
        for part in line.split(","):
            part = part.strip()
            if not part:
                continue
            if len(part) >= 2 and part[0] == part[-1] and part[0] in ("'", '"'):
                part = part[1:-1].strip()
            if not part:
                continue
            files.append(os.path.expanduser(part))
    if not files:
        raise ValueError("inpx_files is missing or empty in [bot] section")
    return list(dict.fromkeys(files))


def load_inpx_files_from_bot_conf(config_path) -> list[str]:
    """
    Read inpx_files from bot.conf. Raises ValueError on any problem.
    """
    return load_inpx_files(read_bot_section(config_path))


# --- state files ---

def write_json_atomic(path: str, obj) -> None:
    """
    Replace `path` with `obj` as JSON: a temp file next to it, on disk
    (fsync) before the rename, mode 0640. Raises on failure; the old file
    then stays as it was.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, mode=0o770, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o640)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


# --- catalog cache (written by generate_catalog.py, read by /dump) ---

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
CATALOG_META_PATH = os.path.join(CACHE_DIR, "catalog_meta.json")
# Written by generate_catalog.py, read by the bot's search (search_index.py).
SEARCH_INDEX_PATH = os.path.join(CACHE_DIR, "search.db")


def get_inpx_signatures(inpx_files: list[str]) -> list[dict]:
    """Size and mtime of every catalog; raises OSError for a missing one."""
    return [
        {"path": path, "size": st.st_size, "mtime": st.st_mtime}
        for path, st in ((p, os.stat(p)) for p in inpx_files)
    ]


def catalog_part_name(part_index: int, generation_stamp: str) -> str:
    return f"catalog-part{part_index:02d}-{generation_stamp}.csv.zip"


def is_catalog_part_name(name: str) -> bool:
    return name.startswith("catalog-part") and name.endswith(".csv.zip")


def load_catalog_meta(path: str) -> dict | None:
    """
    Return the catalog metadata, or None if it is missing or unusable.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:
        logger.warning("Failed to load catalog metadata: %s", e)
        return None
    return meta if isinstance(meta, dict) else None
