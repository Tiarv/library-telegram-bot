"""
SQLite FTS5 trigram index over the configured INPX catalogs.

generate_catalog.py builds it next to the CSV catalog; the bot's search
uses it while it still matches the catalogs on disk and falls back to the
full scan otherwise. Trigrams keep the scan's semantics: any casefolded
substring of 3+ characters is looked up in the index, and every word
(shorter ones and NOT words included) is then checked on the candidate
lines exactly like the scan checks them.
"""
from __future__ import annotations

import json
import logging
import os
import pathlib
import sqlite3
import tempfile

import inpx_common

logger = logging.getLogger(__name__)

# Bump when the schema or what gets indexed changes (2: no default FOLDER).
INDEX_VERSION = 2
# The trigram tokenizer cannot look up shorter strings.
MIN_INDEXED_LEN = 3
_TMP_PREFIX, _TMP_SUFFIX = ".search-", ".db.tmp"
_BATCH = 50_000


def _state(sigs: list[dict]) -> dict:
    return {"version": INDEX_VERSION, "inpx_files": sigs}


def _connect_ro(path: str) -> sqlite3.Connection:
    # immutable: the file is only ever replaced by rename, never changed in
    # place, and the bot's sandbox mounts it read-only (no lock files).
    uri = pathlib.Path(os.path.abspath(path)).as_uri() + "?mode=ro&immutable=1"
    return sqlite3.connect(uri, uri=True)


def _matches_catalogs(con: sqlite3.Connection, sigs: list[dict]) -> bool:
    row = con.execute("SELECT value FROM meta WHERE key = 'state'").fetchone()
    return row is not None and json.loads(row[0]) == _state(sigs)


def is_current(path: str, sigs: list[dict]) -> bool:
    """True if the index at `path` was built from exactly these catalogs."""
    if not os.path.isfile(path):
        return False
    try:
        con = _connect_ro(path)
        try:
            return _matches_catalogs(con, sigs)
        finally:
            con.close()
    except (sqlite3.Error, ValueError) as e:
        logger.warning("Search index %s is unreadable: %s", path, e)
        return False


def _insert(con: sqlite3.Connection, batch: list[tuple]) -> None:
    con.executemany("INSERT INTO rec VALUES (?, ?, ?, ?)", batch)
    con.executemany(
        "INSERT INTO fts(rowid, lc) VALUES (?, ?)",
        ((rowid, line.casefold()) for rowid, _, _, line in batch),
    )


def build(path: str, inpx_files: list[str], sigs: list[dict]) -> None:
    """
    Build the index into a temp file and rename it over `path`. Raises on
    any read or write error; the previous index then stays in place.
    `sigs` must be taken before the catalogs are read: a catalog changed
    during the build then leaves an index that no longer matches it.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, mode=0o770, exist_ok=True)
    # Leftovers of a hard-killed build; nothing else would remove them.
    for name in os.listdir(directory):
        if name.startswith(_TMP_PREFIX) and name.endswith(_TMP_SUFFIX):
            try:
                os.remove(os.path.join(directory, name))
            except OSError:
                pass

    fd, tmp = tempfile.mkstemp(prefix=_TMP_PREFIX, suffix=_TMP_SUFFIX, dir=directory)
    os.close(fd)
    try:
        con = sqlite3.connect(tmp)
        try:
            # No journal or syncs: a failed build is thrown away whole.
            con.executescript(
                """
                PRAGMA journal_mode = OFF;
                PRAGMA synchronous = OFF;
                CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE src(id INTEGER PRIMARY KEY, path TEXT, folder_index INTEGER);
                CREATE TABLE rec(id INTEGER PRIMARY KEY, src INTEGER, inner TEXT, line TEXT);
                CREATE VIRTUAL TABLE fts USING fts5(
                    lc, tokenize = 'trigram case_sensitive 1', content = '', detail = full
                );
                """
            )
            rowid = 0
            for src_id, inpx_path in enumerate(inpx_files):
                # shortcut: a structure.info that fails to read while the rest
                # of the INPX reads fine bakes the default positions in until
                # the catalog changes; read it twice and compare if that shows up.
                names = inpx_common.read_inpx_field_names(inpx_path)
                del_index = inpx_common.field_index_from_names(
                    names, "DEL", inpx_common.DEFAULT_DEL_INDEX
                )
                folder_index = inpx_common.field_index_from_names(
                    names, "FOLDER", inpx_common.DEFAULT_FOLDER_INDEX
                )
                con.execute(
                    "INSERT INTO src VALUES (?, ?, ?)", (src_id, inpx_path, folder_index)
                )
                batch: list[tuple] = []
                for inner, _, line in inpx_common.iter_inpx_lines(inpx_path):
                    # Deleted records are never found by the search: leave them out.
                    if inpx_common.is_deleted_record(line, del_index):
                        continue
                    rowid += 1
                    batch.append((rowid, src_id, inner, line.rstrip("\r\n")))
                    if len(batch) >= _BATCH:
                        _insert(con, batch)
                        batch.clear()
                _insert(con, batch)
            con.execute(
                "INSERT INTO meta VALUES ('state', ?)", (json.dumps(_state(sigs)),)
            )
            con.commit()
            con.execute("INSERT INTO fts(fts) VALUES ('optimize')")
            con.commit()
        finally:
            con.close()
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())  # synchronous=OFF: on disk before the rename
        os.chmod(tmp, 0o640)
        os.replace(tmp, path)
        tmp = None
        logger.info("Search index built: %d records -> %s", rowid, path)
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass


def search(
    path: str,
    inpx_files: list[str],
    positive: list[str],
    negative: list[str],
    max_collect: int,
) -> tuple[list[dict], bool] | None:
    """
    Search like bot.search_in_inpx_records, from the index. Takes the
    casefolded words of inpx_common.tokenize_query and returns
    (matches, truncated), or None when the index cannot answer: no word
    is long enough to look up, or the index is missing, unreadable or
    built from other catalogs than the ones on disk now.
    """
    looked_up = [n for n in positive if len(n) >= MIN_INDEXED_LEN]
    if not looked_up:
        return None
    try:
        sigs = inpx_common.get_inpx_signatures(inpx_files)
    except OSError:
        return None  # a catalog is missing: the scan reports it
    if not os.path.isfile(path):
        logger.info("No search index at %s; scanning the catalogs", path)
        return None

    try:
        con = _connect_ro(path)
        try:
            if not _matches_catalogs(con, sigs):
                logger.info("Search index is outdated; scanning the catalogs")
                return None
            sources = {
                sid: (p, folder) for sid, p, folder in con.execute("SELECT * FROM src")
            }
            # Quoted strings are literal in FTS5; a quote is escaped by doubling.
            query = " AND ".join('"' + n.replace('"', '""') + '"' for n in looked_up)
            rows = con.execute(
                "SELECT r.src, r.inner, r.line FROM fts JOIN rec r ON r.id = fts.rowid "
                "WHERE fts MATCH ? ORDER BY fts.rowid",
                (query,),
            )
            matches: list[dict] = []
            for src, inner, line in rows:
                line_cf = line.casefold()
                if not all(n in line_cf for n in positive):
                    continue
                if negative and any(n in line_cf for n in negative):
                    continue
                inpx_path, folder_index = sources[src]
                parsed = inpx_common.parse_inpx_record(line, folder_index, inner)
                if not parsed:
                    continue
                # Same limit rule as the scan: one more match proves truncation.
                if len(matches) >= max_collect:
                    return matches, True
                matches.append(
                    {**parsed, "inpx_path": inpx_path, "index_inner_name": inner}
                )
            return matches, False
        finally:
            con.close()
    except (sqlite3.Error, ValueError) as e:
        logger.warning("Search index %s failed (%s); scanning the catalogs", path, e)
        return None
