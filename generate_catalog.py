#!/usr/bin/env python3
"""
Regenerate the CSV catalog parts consumed by the bot's /dump command,
and the search index used by its search (see search_index.py).

The catalog is written as one or more zip files:

    cache/catalog-part<N>-<generation_stamp>.csv.zip

Parts of the previous generation are only removed after the new catalog
and its metadata have been written successfully, so a failed run never
leaves the bot without a catalog.
"""
from __future__ import annotations

import csv
import fcntl
import io
import logging
import os
import sys
import tempfile
import time
import zipfile
from typing import Any, Dict, List

import inpx_common
import search_index

os.umask(0o027)

# Split a part after this many rows ...
ROWS_PER_PART = 800_000
# ... or after this many uncompressed CSV bytes. Telegram bots cannot
# upload documents larger than 50 MB; book metadata deflates at least 2x,
# so 80 MB uncompressed keeps parts safely below that limit.
MAX_PART_UNCOMPRESSED_BYTES = 80 * 1024 * 1024
# Hard cap on parts per run (a record count far beyond any real catalog,
# and with it the cache a hostile catalog can fill: 32 x 80 MB).
MAX_CATALOG_PARTS = 32

# --- Logging setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("catalog_generator")

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = inpx_common.CACHE_DIR
CATALOG_META_PATH = inpx_common.CATALOG_META_PATH
SEARCH_INDEX_PATH = inpx_common.SEARCH_INDEX_PATH
CATALOG_VERSION = 4  # bump if CSV schema or what gets exported changes


# --- INPX signatures / metadata ---

def catalog_cache_is_valid(
    meta: Dict[str, Any] | None, current_sigs: List[Dict[str, Any]]
) -> bool:
    if not meta:
        return False

    if meta.get("version") != CATALOG_VERSION:
        return False

    prev_sigs = meta.get("inpx_files")
    if not isinstance(prev_sigs, list):
        return False

    # A hand-damaged meta file must count as "cache invalid" (the run
    # below then regenerates and overwrites it), not crash the hourly
    # job forever.
    prev_map = {
        e["path"]: (e["size"], e["mtime"])
        for e in prev_sigs
        if isinstance(e, dict) and all(k in e for k in ("path", "size", "mtime"))
    }
    curr_map = {e["path"]: (e["size"], e["mtime"]) for e in current_sigs if "path" in e}

    if prev_map != curr_map:
        return False

    parts = meta.get("parts")
    if not isinstance(parts, list) or not parts:
        return False

    # The part files must still be there (e.g. after a cache cleanup).
    return all(os.path.isfile(os.path.join(CACHE_DIR, str(p))) for p in parts)


def cleanup_old_parts(current_parts: List[str]) -> None:
    """
    Remove catalog parts (and stray temp files) that do not belong to the
    current generation. Called only after the new metadata is in place.
    """
    try:
        existing = os.listdir(CACHE_DIR)
    except OSError:
        return
    keep = set(current_parts)
    for name in existing:
        is_part = inpx_common.is_catalog_part_name(name)
        # .catalog_meta.*.tmp: a run hard-killed between mkstemp and
        # os.replace; nothing else would ever remove it.
        is_tmp = (name.startswith(".catalog-part") and name.endswith(".zip.tmp")) or (
            name.startswith(".catalog_meta.") and name.endswith(".tmp")
        )
        if (is_part and name not in keep) or is_tmp:
            try:
                os.remove(os.path.join(CACHE_DIR, name))
            except OSError:
                pass


# --- Column naming ---

def inpx_columns_and_undeleted(
    inpx_files: List[str],
) -> tuple[Dict[str, List[str]], set]:
    """
    One read of every INPX for what the write pass needs up front:

    * per catalog, its column names: one per field position, as many as its
      longest record has — the structure.info name (upper-cased, the way
      field_index_from_names reads it), or 'FieldN' where there is none.
      Rows are written by these names, so two libraries with different
      layouts each land in the right columns of the shared CSV.
    * across all of them, the title keys of every undeleted record: a
      deleted record with one of them is a version replaced by another and
      is left out of the export; without one it was taken off its library's
      site (often on a copyright complaint) and is kept, its DEL column
      saying so (see _catalog_rows).

    Column names are formula-sanitised: structure.info is third-party
    data, exactly like the record values.
    """
    # shortcut: each INPX is decompressed once here and once more in the
    # write pass (_catalog_rows reads it again); merging those two would
    # need positional rows (which break by-name column mapping across
    # libraries) or the whole catalog buffered on disk. Runs only when a
    # catalog changed.
    columns: Dict[str, List[str]] = {}
    undeleted: set = set()
    for inpx_path in inpx_files:
        # No isfile() filter here or in the write pass: a catalog that
        # vanished since main() checked must fail the run, not be left out
        # of a catalog marked valid.
        logger.info("Reading the column layout of INPX: %s", inpx_path)
        names = inpx_common.read_inpx_field_names(inpx_path) or []
        del_index = inpx_common.field_index_from_names(
            names, "DEL", inpx_common.DEFAULT_DEL_INDEX
        )
        max_fields = 0
        for _, line in inpx_common.iter_inpx_lines(inpx_path):
            parts = inpx_common.split_record(line)
            if parts is None:
                continue
            if len(parts) > max_fields:
                max_fields = len(parts)
            if not inpx_common.is_deleted_record(line, del_index) and len(parts) > 2:
                undeleted.add(inpx_common.title_key(parts[0], parts[2]))
        # A record with more fields than any layout has is not metadata
        # but an attack on the export: every extra field becomes a CSV
        # column that every row of every catalog is padded to.
        if max_fields > inpx_common.MAX_STRUCTURE_INFO_FIELDS:
            raise inpx_common.InpxLimitError(
                f"{inpx_path}: a record has {max_fields} fields "
                f"(max {inpx_common.MAX_STRUCTURE_INFO_FIELDS})"
            )
        columns[inpx_path] = [
            inpx_common.sanitize_csv_cell(
                (names[i].strip().upper() if i < len(names) else "") or f"Field{i + 1}"
            )
            for i in range(max_fields)
        ]
    return columns, undeleted


# --- Catalog generation ---

class _CountingCsvWriter:
    """File-like wrapper for the csv module that counts UTF-8 bytes written."""

    def __init__(self, fp):
        self._fp = fp
        self.bytes_written = 0

    def write(self, s):
        self.bytes_written += len(s.encode("utf-8"))
        return self._fp.write(s)


def _catalog_rows(inpx_files: List[str], columns: Dict[str, List[str]], undeleted: set):
    """Every exported record of every catalog, as a row by column name."""
    for inpx_path in inpx_files:
        logger.info("Processing INPX: %s", inpx_path)
        # Folder and file name only: the CSV goes to users, who need to
        # tell libraries apart but not to see the server's full paths.
        source_name = "/".join(inpx_path.split(os.sep)[-2:])
        cols = columns[inpx_path]

        # Replaced versions are left out, books taken off the site are kept
        # (their DEL column says so). Unlike the search index, which lists
        # only books on disk, any undeleted twin counts as the replacement.
        # `undeleted`: the title keys of inpx_columns_and_undeleted.
        del_index = inpx_common.catalog_layout(inpx_path)[0]

        # No try/except here on purpose: a read or write error must
        # fail the whole run so the previous catalog is kept, instead
        # of saving a catalog with silently missing rows.
        for inner_name, line in inpx_common.iter_inpx_lines(inpx_path):
            parts = inpx_common.split_record(line)
            if parts is None:
                continue
            if inpx_common.is_deleted_record(line, del_index) and (
                len(parts) < 3
                or inpx_common.title_key(parts[0], parts[2]) in undeleted
            ):
                continue

            # By column name; zip() drops fields beyond the known columns.
            # shortcut: if a structure.info repeats a column name, only
            # the last of those values is kept; number them if that shows up.
            row = dict(
                zip(cols, (inpx_common.sanitize_csv_cell(p.strip()) for p in parts))
            )
            # The last path components can still begin with '=', '+', '-'
            # or '@' in a crafted catalog placement: same cell rules.
            row["source_inpx"] = inpx_common.sanitize_csv_cell(source_name)
            # An index file's name is a zip entry name, i.e. also
            # third-party data: sanitise it like the record fields.
            row["index_inner_name"] = inpx_common.sanitize_csv_cell(inner_name)
            yield row


def generate_catalog_parts(
    inpx_files: List[str],
    generation_stamp: str,
    columns: Dict[str, List[str]],
    undeleted: set,
) -> List[str]:
    """
    Generate catalog in multiple parts:
      cache/catalog-part01-<generation_stamp>.csv.zip
      cache/catalog-part02-<generation_stamp>.csv.zip
      ...

    `columns` and `undeleted` come from inpx_columns_and_undeleted: the
    column layout of every INPX and the title keys of its undeleted
    records, read before the write pass begins.

    Returns a list of absolute paths to the zip files. Old-generation
    parts are NOT touched here; they are cleaned up only after the new
    metadata has been saved (see cleanup_old_parts).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    if not any(columns.values()):
        logger.warning("No INPX records found; catalog will be empty.")

    # Every column name once, in the order first seen.
    header = list(dict.fromkeys(c for cols in columns.values() for c in cols))
    header += ["source_inpx", "index_inner_name"]

    rows = _catalog_rows(inpx_files, columns, undeleted)
    row = next(rows, None)
    part_paths: List[str] = []
    total_records = 0
    while row is not None:
        index = len(part_paths) + 1
        if index > MAX_CATALOG_PARTS:
            raise inpx_common.InpxLimitError(
                f"catalog needs more than {MAX_CATALOG_PARTS} parts "
                f"({MAX_PART_UNCOMPRESSED_BYTES} bytes each)"
            )
        fd, tmp_zip_path = tempfile.mkstemp(
            prefix=f".catalog-part{index:02d}.", suffix=".zip.tmp", dir=CACHE_DIR
        )
        os.close(fd)
        try:
            count = 0
            # The CSV is written straight into its zip entry, never to disk whole.
            with zipfile.ZipFile(tmp_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf, \
                    zf.open(f"catalog-part{index:02d}.csv", "w") as entry, \
                    io.TextIOWrapper(entry, encoding="utf-8", newline="") as text:
                out = _CountingCsvWriter(text)
                writer = csv.DictWriter(out, fieldnames=header, restval="")
                writer.writeheader()
                # At least one row per part, or a header over the limit loops forever.
                while row is not None and (count == 0 or (
                        count < ROWS_PER_PART
                        and out.bytes_written < MAX_PART_UNCOMPRESSED_BYTES)):
                    writer.writerow(row)
                    count += 1
                    row = next(rows, None)
            # On disk before the rename: after a crash the metadata must not
            # list empty parts, which would count as valid until a catalog changes.
            with open(tmp_zip_path, "rb") as f:
                os.fsync(f.fileno())
            os.chmod(tmp_zip_path, 0o640)
            part_path = os.path.join(
                CACHE_DIR, inpx_common.catalog_part_name(index, generation_stamp)
            )
            os.replace(tmp_zip_path, part_path)
        except BaseException:
            try:
                os.remove(tmp_zip_path)
            except OSError:
                pass
            raise
        part_paths.append(part_path)
        total_records += count
        logger.info("Finalized part %d -> %s (rows: %d)", index, part_path, count)

    logger.info(
        "Catalog generation finished, total records: %d, parts: %d",
        total_records,
        len(part_paths),
    )
    return part_paths


def update_search_index(inpx_files: List[str], sigs: List[Dict[str, Any]]) -> None:
    """Rebuild the bot's search index if the catalogs changed since it was built."""
    if search_index.is_current(SEARCH_INDEX_PATH, sigs):
        logger.info("Search index is already current.")
        return
    logger.info("Building the search index...")
    search_index.build(SEARCH_INDEX_PATH, inpx_files, sigs)


# --- Main entry point ---

def main() -> None:
    config_path = os.path.join(BASE_DIR, "bot.conf")
    try:
        inpx_files = inpx_common.load_inpx_files_from_bot_conf(config_path)
    except ValueError as e:
        logger.error("%s", e)
        sys.exit(1)

    # One run at a time: each run deletes the temp files and parts it does
    # not own. The lock is on the cache directory, so no file is added to it.
    os.makedirs(CACHE_DIR, mode=0o770, exist_ok=True)
    lock = os.open(CACHE_DIR, os.O_RDONLY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.error("Another catalog run is in progress; leaving the cache to it.")
            sys.exit(1)
        regenerate(inpx_files)
    finally:
        os.close(lock)


def regenerate(inpx_files: List[str]) -> None:
    # Refuse to build a partial catalog: if a configured INPX is (even
    # temporarily) unavailable, keep the previous catalog instead of
    # silently dropping a whole library from the export.
    missing = [p for p in inpx_files if not os.path.isfile(p)]
    if missing:
        logger.error(
            "Configured INPX file(s) not found; keeping the existing catalog: %s",
            ", ".join(missing),
        )
        sys.exit(1)

    # os.stat raises for a vanished file: that must fail the run anyway.
    sigs = inpx_common.get_inpx_signatures(inpx_files)

    meta = inpx_common.load_catalog_meta(CATALOG_META_PATH)
    if catalog_cache_is_valid(meta, sigs):
        logger.info("Catalog cache is already valid.")
        update_search_index(inpx_files, sigs)
        return

    logger.info("Catalog cache is missing or outdated; regenerating...")
    # Everything already in the cache survives a failed run, whether or not
    # the old metadata could be read.
    before = os.listdir(CACHE_DIR) if os.path.isdir(CACHE_DIR) else []
    generation_stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    try:
        columns, undeleted = inpx_columns_and_undeleted(inpx_files)
        part_paths = generate_catalog_parts(
            inpx_files, generation_stamp, columns, undeleted
        )
        if not part_paths:
            logger.error("Failed to generate any catalog parts.")
            sys.exit(1)

        meta = {
            "version": CATALOG_VERSION,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "inpx_files": sigs,
            "parts": [os.path.basename(p) for p in part_paths],
        }
        # Atomic and on disk like the parts it lists; raises on failure, so
        # old parts are only cleaned up after it worked.
        inpx_common.write_json_atomic(CATALOG_META_PATH, meta)
    except BaseException:
        # Failed run: remove only what it wrote, so the previous catalog
        # stays complete and failed runs do not pile up on disk.
        cleanup_old_parts(before)
        raise

    # Only now, with the new catalog and metadata in place, remove parts
    # left over from previous generations (or failed runs).
    cleanup_old_parts(meta["parts"])
    update_search_index(inpx_files, sigs)
    logger.info("Done.")


if __name__ == "__main__":
    main()
