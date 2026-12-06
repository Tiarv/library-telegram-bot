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
import functools
import json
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

def save_catalog_meta(meta: Dict[str, Any]) -> None:
    """
    Write catalog metadata atomically (mkstemp + rename, mode 0640).
    Raises on failure: the caller must not clean up old parts after that.
    """
    os.makedirs(CACHE_DIR, mode=0o770, exist_ok=True)
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            prefix=".catalog_meta.", suffix=".tmp", dir=CACHE_DIR
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        os.chmod(tmp_path, 0o640)
        os.replace(tmp_path, CATALOG_META_PATH)
        tmp_path = None
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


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

def inpx_columns(inpx_path: str) -> List[str]:
    """
    Column names for one INPX, one per field position, as many as its
    longest record has: the structure.info name (upper-cased, the way
    find_field_index reads it), or 'FieldN' where there is none.

    Rows are written by these names, so two libraries with different
    layouts each land in the right columns of the shared CSV.

    Names are formula-sanitised: structure.info is third-party data,
    exactly like the record values.
    """
    # shortcut: decompresses the whole INPX a second time (the write pass
    # reads it again); merging the passes would need positional rows (which
    # break by-name column mapping across libraries) or the whole catalog
    # buffered on disk. Runs only when a catalog changed.
    max_fields = 0
    for _, _, line in inpx_common.iter_inpx_lines(inpx_path):
        parts = inpx_common.split_record(line)
        if parts is not None and len(parts) > max_fields:
            max_fields = len(parts)

    names = inpx_common.read_inpx_field_names(inpx_path) or []
    return [
        inpx_common.sanitize_csv_cell(
            (names[i].strip().upper() if i < len(names) else "") or f"Field{i + 1}"
        )
        for i in range(max_fields)
    ]


# --- Catalog generation ---

class _CountingCsvWriter:
    """File-like wrapper for the csv module that counts UTF-8 bytes written."""

    def __init__(self, fp):
        self._fp = fp
        self.bytes_written = 0

    def write(self, s):
        self.bytes_written += len(s.encode("utf-8"))
        return self._fp.write(s)


def generate_catalog_parts(
    inpx_files: List[str], generation_stamp: str, undeleted: set
) -> List[str]:
    """
    Generate catalog in multiple parts:
      cache/catalog-part01-<generation_stamp>.csv.zip
      cache/catalog-part02-<generation_stamp>.csv.zip
      ...

    Returns a list of absolute paths to the zip files. Old-generation
    parts are NOT touched here; they are cleaned up only after the new
    metadata has been saved (see cleanup_old_parts).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    logger.info("Reading the column layout of every INPX...")
    # No isfile() filter here or below: a catalog that vanished since main()
    # checked must fail the run, not be left out of a catalog marked valid.
    columns = {path: inpx_columns(path) for path in inpx_files}
    if not any(columns.values()):
        logger.warning("No INPX records found; catalog will be empty.")

    # Every column name once, in the order first seen.
    header = list(dict.fromkeys(c for cols in columns.values() for c in cols))
    header += ["source_inpx", "index_inner_name"]

    part_paths: List[str] = []

    part_index = 1
    rows_in_part = 0
    csv_file = None
    writer = None
    counting_writer = None
    tmp_csv_path = None

    def start_new_part():
        nonlocal part_index, rows_in_part, csv_file, writer, counting_writer, tmp_csv_path
        fd, tmp_csv_local = tempfile.mkstemp(suffix=f"-part{part_index:02d}.csv")
        os.close(fd)
        csv_file_local = open(tmp_csv_local, "w", encoding="utf-8", newline="")
        counting_writer_local = _CountingCsvWriter(csv_file_local)
        csv_writer = csv.DictWriter(
            counting_writer_local, fieldnames=header, restval=""
        )
        csv_writer.writeheader()

        csv_file = csv_file_local
        writer = csv_writer
        counting_writer = counting_writer_local
        tmp_csv_path = tmp_csv_local
        rows_in_part = 0
        logger.info("Started new CSV part %d", part_index)

    def finalize_part():
        nonlocal part_index, rows_in_part, csv_file, writer, counting_writer, tmp_csv_path, part_paths
        if not csv_file or not tmp_csv_path:
            return

        csv_file.close()
        csv_file = None

        part_zip_name = inpx_common.catalog_part_name(part_index, generation_stamp)
        part_zip_path = os.path.join(CACHE_DIR, part_zip_name)

        fd, tmp_zip_path = tempfile.mkstemp(
            prefix=f".catalog-part{part_index:02d}.",
            suffix=".zip.tmp",
            dir=CACHE_DIR,
        )
        os.close(fd)

        try:
            with zipfile.ZipFile(
                tmp_zip_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                zf.write(tmp_csv_path, arcname=f"catalog-part{part_index:02d}.csv")
            os.chmod(tmp_zip_path, 0o640)
            os.replace(tmp_zip_path, part_zip_path)
            part_paths.append(part_zip_path)
            logger.info(
                "Finalized part %d -> %s (rows: %d)",
                part_index,
                part_zip_path,
                rows_in_part,
            )
        except BaseException:
            try:
                os.remove(tmp_zip_path)
            except OSError:
                pass
            raise
        finally:
            try:
                os.remove(tmp_csv_path)
            except OSError:
                pass
            tmp_csv_path = None
            writer = None
            counting_writer = None
            rows_in_part = 0
            part_index += 1

    start_new_part()
    total_records = 0

    try:
        for inpx_path in inpx_files:
            logger.info("Processing INPX: %s", inpx_path)
            # Folder and file name only: the CSV goes to users, who need to
            # tell libraries apart but not to see the server's full paths.
            source_name = "/".join(inpx_path.split(os.sep)[-2:])
            cols = columns[inpx_path]

            # Deleted records like the bot's search index has them: replaced
            # versions are left out, books taken off the site are kept (their
            # DEL column says so). `undeleted`: inpx_common.undeleted_title_keys.
            del_index = inpx_common.find_field_index(
                inpx_path, "DEL", inpx_common.DEFAULT_DEL_INDEX
            )

            # No try/except here on purpose: a read or write error must
            # fail the whole run so the previous catalog is kept, instead
            # of saving a catalog with silently missing rows.
            for inner_name, _, line in inpx_common.iter_inpx_lines(inpx_path):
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
                row["source_inpx"] = source_name
                # An index file's name is a zip entry name, i.e. also
                # third-party data: sanitise it like the record fields.
                row["index_inner_name"] = inpx_common.sanitize_csv_cell(inner_name)
                writer.writerow(row)
                rows_in_part += 1
                total_records += 1

                if (
                    rows_in_part >= ROWS_PER_PART
                    or counting_writer.bytes_written >= MAX_PART_UNCOMPRESSED_BYTES
                ):
                    finalize_part()
                    start_new_part()

        # Finalize last part if it has any rows
        if rows_in_part > 0 and csv_file:
            finalize_part()
    finally:
        if csv_file:
            csv_file.close()
        if tmp_csv_path:
            try:
                os.remove(tmp_csv_path)
            except OSError:
                pass

    logger.info(
        "Catalog generation finished, total records: %d, parts: %d",
        total_records,
        len(part_paths),
    )
    return part_paths


def update_search_index(inpx_files: List[str], sigs: List[Dict[str, Any]], undeleted) -> None:
    """Rebuild the bot's search index if the catalogs changed since it was built."""
    if search_index.is_current(SEARCH_INDEX_PATH, sigs):
        logger.info("Search index is already current.")
        return
    logger.info("Building the search index...")
    search_index.build(SEARCH_INDEX_PATH, inpx_files, sigs, undeleted())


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
    # One pass over every catalog, only if the CSV or the index is rebuilt.
    undeleted = functools.cache(lambda: inpx_common.undeleted_title_keys(inpx_files))

    meta = inpx_common.load_catalog_meta(CATALOG_META_PATH)
    if catalog_cache_is_valid(meta, sigs):
        logger.info("Catalog cache is already valid.")
        update_search_index(inpx_files, sigs, undeleted)
        return

    logger.info("Catalog cache is missing or outdated; regenerating...")
    # Everything already in the cache survives a failed run, whether or not
    # the old metadata could be read.
    before = os.listdir(CACHE_DIR) if os.path.isdir(CACHE_DIR) else []
    generation_stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    try:
        part_paths = generate_catalog_parts(inpx_files, generation_stamp, undeleted())
        if not part_paths:
            logger.error("Failed to generate any catalog parts.")
            sys.exit(1)

        meta = {
            "version": CATALOG_VERSION,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "inpx_files": sigs,
            "parts": [os.path.basename(p) for p in part_paths],
        }
        save_catalog_meta(meta)
    except BaseException:
        # Failed run: remove only what it wrote, so the previous catalog
        # stays complete and failed runs do not pile up on disk.
        cleanup_old_parts(before)
        raise

    # Only now, with the new catalog and metadata in place, remove parts
    # left over from previous generations (or failed runs).
    cleanup_old_parts(meta["parts"])
    update_search_index(inpx_files, sigs, undeleted)
    logger.info("Done.")


if __name__ == "__main__":
    main()
