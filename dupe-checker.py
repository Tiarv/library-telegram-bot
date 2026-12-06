#!/usr/bin/env python3
"""
Report exact duplicate records across the configured INPX catalogs.

Reads the INPX file list from bot.conf exactly like the bot does, skips
deleted records and decodes them the same way, and keys duplicates by a
digest of the full field list (same detection as comparing tuples, far
less memory).
"""
from __future__ import annotations

import hashlib
import os
import sys

import inpx_common

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def check_duplicates() -> int:
    config_path = os.path.join(BASE_DIR, "bot.conf")
    try:
        inpx_files = inpx_common.load_inpx_files_from_bot_conf(config_path)
    except ValueError as e:
        print(f"Configuration error: {e}")
        return 1

    seen: dict[bytes, tuple[str, str, int]] = {}
    dup_count = 0

    for inpx_path in inpx_files:
        if not os.path.isfile(inpx_path):
            print(f"INPX not found: {inpx_path}")
            continue

        print(f"Scanning {inpx_path}...")
        names = inpx_common.read_inpx_field_names(inpx_path)
        folder_index = inpx_common.field_index_from_names(
            names, "FOLDER", inpx_common.DEFAULT_FOLDER_INDEX
        )
        del_index = inpx_common.field_index_from_names(
            names, "DEL", inpx_common.DEFAULT_DEL_INDEX
        )
        for inner_name, lineno, line in inpx_common.iter_inpx_lines(inpx_path):
            # Deleted records are invisible to the bot's search and to
            # the catalog export; reporting their duplicates would be
            # noise about records nobody can see.
            if inpx_common.is_deleted_record(line, del_index):
                continue
            parsed = inpx_common.parse_inpx_record(line, folder_index, inner_name)
            if not parsed:
                continue

            # Digest of the full field list: identical duplicate
            # detection to a tuple key, with ~10x less memory. The raw
            # 20 digest bytes (not their 40-char hex form) shave another
            # ~15% off the dict on multi-million-record catalogs.
            digest = hashlib.sha1(
                "\x04".join(parsed["fields"]).encode("utf-8", errors="replace"),
                usedforsecurity=False,
            ).digest()
            where = (inpx_path, inner_name, lineno)

            if digest in seen:
                first_where = seen[digest]
                dup_count += 1
                print("DUPLICATE RECORD:")
                print(
                    f"  First: {first_where[0]} -> "
                    f"{first_where[1]} (line {first_where[2]})"
                )
                print(f"  Again: {where[0]} -> {where[1]} (line {where[2]})")
            else:
                seen[digest] = where

    print(f"Total exact duplicate records: {dup_count}")
    return 0


if __name__ == "__main__":
    sys.exit(check_duplicates())
