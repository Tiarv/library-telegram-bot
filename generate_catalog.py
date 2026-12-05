#!/usr/bin/env python3
"""
Regenerate the CSV catalog parts consumed by the bot's /dump command.

The catalog is written as one or more zip files:

    cache/catalog-part<N>-<generation_stamp>.csv.zip

Parts of the previous generation are only removed after the new catalog
and its metadata have been written successfully, so a failed run never
leaves the bot without a catalog.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
import tempfile
import time
import zipfile
from collections import Counter
from typing import Any, Dict, List

import inpx_common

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
CACHE_DIR = os.path.join(BASE_DIR, "cache")
CATALOG_META_PATH = os.path.join(CACHE_DIR, "catalog_meta.json")
CATALOG_VERSION = 1  # bump if CSV schema changes


# --- INPX signatures / metadata ---

def get_inpx_signatures(inpx_files: List[str]) -> List[Dict[str, Any]]:
    sigs: List[Dict[str, Any]] = []
    for path in inpx_files:
        path = path.strip()
        if not path:
            continue
        if not os.path.isfile(path):
            logger.warning("INPX file not found while scanning: %s", path)
            continue
        try:
            st = os.stat(path)
        except OSError as e:
            logger.warning("Failed to stat INPX file %s: %s", path, e)
            continue
        sigs.append(
            {
                "path": path,
                "size": st.st_size,
                "mtime": st.st_mtime,
            }
        )
    return sigs


def load_catalog_meta() -> Dict[str, Any] | None:
    if not os.path.isfile(CATALOG_META_PATH):
        return None
    try:
        with open(CATALOG_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if not isinstance(meta, dict):
            return None
        return meta
    except Exception as e:
        logger.warning("Failed to load catalog metadata: %s", e)
        return None


def save_catalog_meta(meta: Dict[str, Any]) -> None:
    """Write catalog metadata atomically (mkstemp + rename, mode 0640)."""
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
    except Exception as e:
        logger.error("Failed to save catalog metadata: %s", e)
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def catalog_cache_is_valid(current_sigs: List[Dict[str, Any]]) -> bool:
    meta = load_catalog_meta()
    if not meta:
        return False

    if meta.get("version") != CATALOG_VERSION:
        return False

    prev_sigs = meta.get("inpx_files")
    if not isinstance(prev_sigs, list):
        return False

    prev_map = {e["path"]: (e["size"], e["mtime"]) for e in prev_sigs if "path" in e}
    curr_map = {e["path"]: (e["size"], e["mtime"]) for e in current_sigs if "path" in e}

    if prev_map.keys() != curr_map.keys():
        return False

    for path, sig in curr_map.items():
        if prev_map.get(path) != sig:
            return False

    # Optional: require at least some parts info
    parts = meta.get("parts")
    if not isinstance(parts, list) or not parts:
        return False

    return True


def cleanup_old_parts(current_parts: List[str]) -> None:
    """
    Remove catalog parts (and stray temp zips) that do not belong to the
    current generation. Called only after the new metadata is in place.
    """
    try:
        existing = os.listdir(CACHE_DIR)
    except OSError:
        return
    keep = set(current_parts)
    for name in existing:
        is_part = name.startswith("catalog-part") and name.endswith(".csv.zip")
        is_tmp = name.startswith(".catalog-part") and name.endswith(".zip.tmp")
        if (is_part and name not in keep) or is_tmp:
            try:
                os.remove(os.path.join(CACHE_DIR, name))
            except OSError:
                pass


# --- Column naming ---

def build_global_field_names(inpx_files: List[str], max_fields: int) -> List[str]:
    """
    Build a global list of column names for positions 1..max_fields.

    Field names come from structure.info via the shared module, which
    preserves positional information: empty positions stay empty instead
    of shifting all following columns left.

    For each field index i, look at all structure.info definitions across
    all INPX that have a name at that position, and pick the most frequent
    name. If no name is known for that index, fall back to 'FieldN'.
    """
    if max_fields <= 0:
        return []

    counters: List[Counter] = [Counter() for _ in range(max_fields)]

    for path in inpx_files:
        path = path.strip()
        if not path or not os.path.isfile(path):
            continue
        names = inpx_common.read_inpx_field_names(path)
        if not names:
            continue

        for idx, raw_name in enumerate(names):
            if idx >= max_fields:
                break
            name = raw_name.strip()
            if name:
                counters[idx][name] += 1

    columns: List[str] = []
    for i in range(max_fields):
        if counters[i]:
            # Most common name for this position
            name, _ = counters[i].most_common(1)[0]
            columns.append(name)
        else:
            columns.append(f"Field{i + 1}")

    return columns


# --- Catalog generation ---

class _CountingCsvWriter:
    """csv.writer-compatible wrapper that counts UTF-8 bytes written."""

    def __init__(self, fp):
        self._fp = fp
        self.bytes_written = 0

    def write(self, s):
        self.bytes_written += len(s.encode("utf-8"))
        return self._fp.write(s)


def discover_max_fields(inpx_files: List[str]) -> int:
    max_fields = 0
    for inpx_path in inpx_files:
        inpx_path = inpx_path.strip()
        if not inpx_path or not os.path.isfile(inpx_path):
            continue
        try:
            with zipfile.ZipFile(inpx_path, "r") as zf:
                for inner_name in zf.namelist():
                    if (
                        os.path.basename(inner_name)
                        in inpx_common.INPX_METADATA_BASENAMES
                    ):
                        continue
                    try:
                        with zf.open(inner_name, "r") as f:
                            for raw_line in f:
                                line = inpx_common.decode_inpx_bytes(raw_line)
                                if not line.strip():
                                    continue
                                _, parts = inpx_common.split_record(line)
                                if parts is None:
                                    continue
                                if len(parts) > max_fields:
                                    max_fields = len(parts)
                    except Exception:
                        continue
        except Exception as e:
            logger.warning(
                "Failed to open INPX file %s during discovery: %s",
                inpx_path,
                e,
            )
            continue
    return max_fields


def generate_catalog_parts(
    inpx_files: List[str], generation_stamp: str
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

    logger.info("Discovering max number of fields across all INPX...")
    max_fields = discover_max_fields(inpx_files)
    if max_fields <= 0:
        logger.warning("No INPX records found; catalog will be empty.")
        max_fields = 0

    # Build smarter column names using structure.info where available
    field_columns = build_global_field_names(inpx_files, max_fields)
    header = field_columns + ["source_inpx", "index_inner_name"]

    part_paths: List[str] = []

    part_index = 1
    rows_in_part = 0
    csv_file = None
    writer = None
    counting_writer = None
    tmp_csv_path = None

    def start_new_part():
        nonlocal part_index, rows_in_part, csv_file, writer, counting_writer, tmp_csv_path
        # Close/remove leftover temp from previous part
        if csv_file:
            csv_file.close()
            csv_file = None
        if tmp_csv_path:
            try:
                os.remove(tmp_csv_path)
            except OSError:
                pass
            tmp_csv_path = None

        fd, tmp_csv_local = tempfile.mkstemp(suffix=f"-part{part_index:02d}.csv")
        os.close(fd)
        csv_file_local = open(tmp_csv_local, "w", encoding="utf-8", newline="")
        counting_writer_local = _CountingCsvWriter(csv_file_local)
        csv_writer = csv.writer(counting_writer_local)
        csv_writer.writerow(header)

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

        part_zip_name = f"catalog-part{part_index:02d}-{generation_stamp}.csv.zip"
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
        except Exception as e:
            logger.error("Failed to create catalog zip for part %d: %s", part_index, e)
            try:
                os.remove(tmp_zip_path)
            except OSError:
                pass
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
            inpx_path = inpx_path.strip()
            if not inpx_path or not os.path.isfile(inpx_path):
                continue

            logger.info("Processing INPX: %s", inpx_path)

            # Skip deleted records exactly like the bot's search does.
            del_index = inpx_common.find_del_index(inpx_path)

            try:
                with zipfile.ZipFile(inpx_path, "r") as zf:
                    for inner_name in zf.namelist():
                        if (
                            os.path.basename(inner_name)
                            in inpx_common.INPX_METADATA_BASENAMES
                        ):
                            continue
                        try:
                            with zf.open(inner_name, "r") as f:
                                for raw_line in f:
                                    line = inpx_common.decode_inpx_bytes(raw_line)
                                    if not line.strip():
                                        continue

                                    is_deleted, _ = inpx_common.check_deleted_and_maybe_parse(
                                        inpx_path=inpx_path,
                                        line=line,
                                        line_stripped=line.strip(),
                                        del_index=del_index,
                                    )
                                    if is_deleted:
                                        continue

                                    _, parts = inpx_common.split_record(line)
                                    if parts is None:
                                        continue

                                    # Neutralise spreadsheet formula injection
                                    row_fields = [
                                        inpx_common.sanitize_csv_cell(p.strip())
                                        for p in parts
                                    ]
                                    if len(row_fields) < max_fields:
                                        row_fields.extend(
                                            [""] * (max_fields - len(row_fields))
                                        )
                                    elif len(row_fields) > max_fields:
                                        row_fields = row_fields[:max_fields]

                                    meta = [inpx_path, inner_name]
                                    writer.writerow(row_fields + meta)
                                    rows_in_part += 1
                                    total_records += 1

                                    if (
                                        rows_in_part >= ROWS_PER_PART
                                        or counting_writer.bytes_written
                                        >= MAX_PART_UNCOMPRESSED_BYTES
                                    ):
                                        finalize_part()
                                        start_new_part()
                        except Exception as e:
                            logger.warning(
                                "Failed to read inner file %s in %s: %s",
                                inner_name,
                                inpx_path,
                                e,
                            )
                            continue
            except Exception as e:
                logger.warning(
                    "Failed to open INPX file %s during catalog generation: %s",
                    inpx_path,
                    e,
                )
                continue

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


# --- Main entry point ---

def main() -> None:
    config_path = os.path.join(BASE_DIR, "bot.conf")
    try:
        inpx_files = inpx_common.load_inpx_files_from_bot_conf(config_path)
    except ValueError as e:
        logger.error("%s", e)
        sys.exit(1)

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

    sigs = get_inpx_signatures(inpx_files)
    if not sigs:
        logger.error("No valid INPX files found. Nothing to do.")
        sys.exit(1)

    meta = load_catalog_meta()
    if meta and catalog_cache_is_valid(sigs):
        logger.info("Catalog cache is already valid. Nothing to do.")
        return

    logger.info("Catalog cache is missing or outdated; regenerating...")
    generation_stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    part_paths = generate_catalog_parts(inpx_files, generation_stamp)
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

    # Only now, with the new catalog and metadata in place, remove parts
    # left over from previous generations (or failed runs).
    cleanup_old_parts(meta["parts"])
    logger.info("Done.")


if __name__ == "__main__":
    main()
