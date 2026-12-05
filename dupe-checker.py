#!/usr/bin/env python3
"""
Report exact duplicate records across the configured INPX catalogs.

Reads the INPX file list from bot.conf exactly like the bot does, decodes
records the same way, and keys duplicates by a digest of the full field
list (same detection as comparing tuples, far less memory).
"""
from __future__ import annotations

import hashlib
import os
import sys
import zipfile

import inpx_common

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def check_duplicates() -> int:
    config_path = os.path.join(BASE_DIR, "bot.conf")
    try:
        inpx_files = inpx_common.load_inpx_files_from_bot_conf(config_path)
    except ValueError as e:
        print(f"Configuration error: {e}")
        return 1

    seen: dict[str, tuple[str, str, int]] = {}
    dup_count = 0

    for inpx_path in inpx_files:
        if not os.path.isfile(inpx_path):
            print(f"INPX not found: {inpx_path}")
            continue

        print(f"Scanning {inpx_path}...")
        with zipfile.ZipFile(inpx_path, "r") as zf:
            for inner_name in zf.namelist():
                if (
                    os.path.basename(inner_name)
                    in inpx_common.INPX_METADATA_BASENAMES
                ):
                    continue
                with zf.open(inner_name, "r") as f:
                    for lineno, raw_line in enumerate(f, start=1):
                        line = inpx_common.decode_inpx_bytes(raw_line)
                        if not line.strip():
                            continue

                        parsed = inpx_common.parse_inpx_record(line)
                        if not parsed:
                            continue

                        # Digest of the full field list: identical duplicate
                        # detection to a tuple key, with ~10x less memory.
                        digest = hashlib.sha1(
                            "\x04".join(parsed["fields"]).encode(
                                "utf-8", errors="replace"
                            ),
                            usedforsecurity=False,
                        ).hexdigest()
                        where = (inpx_path, inner_name, lineno)

                        if digest in seen:
                            first_where = seen[digest]
                            dup_count += 1
                            print("DUPLICATE RECORD:")
                            print(
                                f"  First: {first_where[0]} -> "
                                f"{first_where[1]} (line {first_where[2]})"
                            )
                            print(
                                f"  Again: {where[0]} -> "
                                f"{where[1]} (line {where[2]})"
                            )
                        else:
                            seen[digest] = where

    print(f"Total exact duplicate records: {dup_count}")
    return 0


if __name__ == "__main__":
    sys.exit(check_duplicates())
