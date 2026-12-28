"""
SQLite FTS5 trigram index over the configured INPX catalogs.

generate_catalog.py builds it next to the CSV catalog; the bot's search
uses it while it was built from the configured catalog list (also from
older versions of those catalogs, until the hourly job rebuilds it) and
falls back to the full scan otherwise. Trigrams keep the scan's semantics: any casefolded
substring of 3+ characters is looked up in the index, and every word
(shorter ones and NOT words included) is then checked on the candidate
lines exactly like the scan checks them.

Only records whose book file is on disk and readable (the way /get finds
it) are indexed. Deleted records are left out when another, undeleted
record with its book file on disk has the same author and title (a
replaced version), and indexed
as "withdrawn" otherwise: taken off the library's site, file still here.
The same file in several catalogs (same author, title, format and size:
Flibusta was forked from Lib.rus.ec, and a library can come as several
INPX files) is indexed once, from the first catalog whose copy is on disk.
The index remembers every container's size and ctime, so
the hourly job rebuilds it when an archive appears, changes or vanishes,
not only when a catalog does.
"""
from __future__ import annotations

import json
import logging
import os
import pathlib
import sqlite3
import tempfile
import zipfile

import inpx_common

logger = logging.getLogger(__name__)

# Bump when the schema or what gets indexed changes (2: no default FOLDER,
# 3: only records whose book file is on disk, 4: books taken off the site,
# 5: one record per file across catalogs, 6: a replacement counts only with
# its book file on disk, 7: loose containers list extension-less files
# under each possible EXT, so those records index too, 8: unrar runs in a
# UTF-8 locale, so members with non-ASCII names index too, 9: the catalogs
# are read once per build: rec gained tkey/fkey for the cleanup DELETEs,
# 10: a loose container lists only book files, so a record can no longer
# index an ordinary file of a mixed-use directory).
INDEX_VERSION = 10
# The trigram tokenizer cannot look up shorter strings.
MIN_INDEXED_LEN = 3
_TMP_PREFIX, _TMP_SUFFIX = ".search-", ".db.tmp"
_BATCH = 50_000
# Caps on what one build indexes: the INPX files are third-party data,
# and without these a catalog naming endless fresh containers, or holding
# endless on-disk records, would grow the index (and the journal) without
# bound. Real libraries sit far below (see README: ~2M records); crossing
# a cap fails the build and keeps the previous index.
MAX_INDEX_RECORDS = 10_000_000
MAX_INDEX_CONTAINERS = 100_000


def _state(sigs: list[dict]) -> dict:
    return {"version": INDEX_VERSION, "inpx_files": sigs}


def _connect_ro(path: str) -> sqlite3.Connection:
    # immutable: the file is only ever replaced by rename, never changed in
    # place, and the bot's sandbox mounts it read-only (no lock files).
    uri = pathlib.Path(os.path.abspath(path)).as_uri() + "?mode=ro&immutable=1"
    return sqlite3.connect(uri, uri=True)


def _built_from(con: sqlite3.Connection) -> dict | None:
    row = con.execute("SELECT value FROM meta WHERE key = 'state'").fetchone()
    return json.loads(row[0]) if row else None


def _container_sig(inpx_path: str, relpath: str, real: str | None = None) -> tuple[int, float]:
    """(size, ctime) of a record's container, (-1, 0.0) when there is none.
    ctime, not mtime: a chmod that makes an unreadable archive readable must
    also trigger a rebuild. `real` skips resolving a path the caller
    already resolved."""
    if real is None:
        real = inpx_common.resolve_container_path(inpx_path, relpath)
        if not real:
            return -1, 0.0
    st = os.stat(real)
    return st.st_size, st.st_ctime


def is_current(path: str, sigs: list[dict]) -> bool:
    """
    True if the index at `path` was built from exactly these catalogs and
    every container is still as it was then (the bot's search only needs
    the same catalog list: a changed catalog or archive is the hourly job's
    business).
    """
    if not os.path.isfile(path):
        return False
    try:
        con = _connect_ro(path)
        try:
            if _built_from(con) != _state(sigs):
                return False
            paths = dict(con.execute("SELECT id, path FROM src"))
            for src, relpath, size, ctime in con.execute("SELECT * FROM container"):
                if _container_sig(paths[src], relpath) != (size, ctime):
                    logger.info("Container %s changed since the index was built", relpath)
                    return False
            return True
        finally:
            con.close()
    except (sqlite3.Error, ValueError) as e:
        logger.warning("Search index %s is unreadable: %s", path, e)
        return False


def _insert(con: sqlite3.Connection, batch: list[tuple]) -> None:
    con.executemany("INSERT INTO rec VALUES (?, ?, ?, ?, ?, ?, ?)", batch)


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
                -- tkey/fkey: a record's identity hashes (title_key; author,
                -- title, ext, size), read only by the two DELETEs below.
                CREATE TABLE rec(id INTEGER PRIMARY KEY, src INTEGER, inner TEXT, line TEXT,
                                 withdrawn INTEGER, tkey INTEGER, fkey INTEGER);
                -- size -1: no such file when the index was built
                CREATE TABLE container(src INTEGER, relpath TEXT, size INTEGER, ctime REAL);
                CREATE VIRTUAL TABLE fts USING fts5(
                    lc, tokenize = 'trigram case_sensitive 1', content = '', detail = full
                );
                """
            )
            catalogs = []  # (src id, path, DEL index, FOLDER index)
            for src_id, inpx_path in enumerate(inpx_files):
                # shortcut: a structure.info that fails to read while the rest
                # of the INPX reads fine bakes the default positions in until
                # the catalog changes; read it twice and compare if that shows up.
                del_index, folder_index, _ = inpx_common.catalog_layout(inpx_path)
                catalogs.append((src_id, inpx_path, del_index, folder_index))
                con.execute(
                    "INSERT INTO src VALUES (?, ?, ?)", (src_id, inpx_path, folder_index)
                )

            def records(inpx_path, del_index, folder_index):
                """(index file, line, deleted, parsed record) of every usable record."""
                for inner, line in inpx_common.iter_inpx_lines(inpx_path):
                    rec = inpx_common.parse_inpx_record(line, folder_index, inner)
                    if rec:
                        yield inner, line, inpx_common.is_deleted_record(line, del_index), rec

            # (catalog, relpath) -> (member names, member basenames), None if unusable
            books: dict[tuple[str, str], tuple[set, set] | None] = {}

            def book_on_disk(src_id: int, inpx_path: str, rec: dict) -> bool:
                relpath = rec["container_relpath"]
                if (inpx_path, relpath) not in books:
                    if len(books) >= MAX_INDEX_CONTAINERS:
                        raise inpx_common.InpxLimitError(
                            "records name more than "
                            f"{MAX_INDEX_CONTAINERS} containers"
                        )
                    entry = _container_members(inpx_path, relpath)
                    books[inpx_path, relpath] = entry[0] if entry else None
                    con.execute(
                        "INSERT INTO container VALUES (?, ?, ?, ?)",
                        (src_id, relpath,
                         *_container_sig(inpx_path, relpath,
                                         entry[1] if entry else None)),
                    )
                members = books[inpx_path, relpath]
                # Like inpx_common.locate_book_member: exact name, then basename.
                name = rec["inner_book_name"]
                return members is not None and (name in members[0] or name in members[1])

            # One read of the catalogs: every record whose book /get could
            # send goes in. Which of them replace a deleted version or repeat
            # an already indexed file can only be known once all of them are.
            indexed = left_out = 0
            for src_id, inpx_path, del_index, folder_index in catalogs:
                batch: list[tuple] = []
                for inner, line, deleted, rec in records(inpx_path, del_index, folder_index):
                    # Records whose book /get could not send are never shown.
                    # Checked first: a copy without its file must never hide one with it.
                    if not book_on_disk(src_id, inpx_path, rec):
                        left_out += 1
                        continue
                    size = rec["fields"][6].strip()  # SIZE, field 7 in every known layout
                    indexed += 1
                    if indexed > MAX_INDEX_RECORDS:
                        raise inpx_common.InpxLimitError(
                            f"more than {MAX_INDEX_RECORDS} records have "
                            "their book file on disk"
                        )
                    batch.append((
                        indexed, src_id, inner, line.rstrip("\r\n"), int(deleted),
                        inpx_common.title_key(rec["author"], rec["title"]),
                        # No size: no file identity, every version stays its own record.
                        hash((rec["author"].casefold(), rec["title"].casefold(),
                              rec["ext"].casefold(), size)) if size else None,
                    ))
                    if len(batch) >= _BATCH:
                        _insert(con, batch)
                        batch.clear()
                _insert(con, batch)
            # A deleted record is a replaced version only if a record
            # replacing it can be sent: both are in; drop the deleted ones.
            replaced = con.execute(
                "DELETE FROM rec WHERE withdrawn AND tkey IN "
                "(SELECT tkey FROM rec WHERE NOT withdrawn)"
            ).rowcount
            # The same file (same author, title, format and size) in several
            # catalogs is one record: the first copy indexed stays.
            same_file = con.execute(
                "DELETE FROM rec WHERE fkey IS NOT NULL AND id NOT IN "
                "(SELECT MIN(id) FROM rec WHERE fkey IS NOT NULL GROUP BY fkey)"
            ).rowcount
            # The trigram index over what survived, straight out of the database.
            con.executemany(
                "INSERT INTO fts(rowid, lc) VALUES (?, ?)",
                ((rid, line.casefold())
                 for rid, line in con.execute("SELECT id, line FROM rec ORDER BY id")),
            )
            kept, withdrawn = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(withdrawn), 0) FROM rec"
            ).fetchone()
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
        logger.info(
            "Search index built: %d records (%d of them taken off their library's site); "
            "left out: %d replaced versions, %d without a book file on disk, "
            "%d copies of a file already indexed -> %s",
            kept, withdrawn, replaced, left_out, same_file, path,
        )
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass


def _container_members(inpx_path: str, relpath: str) -> tuple[tuple[set, set], str] | None:
    """
    ((member names, member basenames), resolved container path) of a
    record's container, or None when it is missing, not a readable zip, or
    not readable by this user (a lasting state: failing on it would stop
    every later build). Other read errors propagate: a passing I/O hiccup
    must fail the build, not drop a whole archive.
    """
    real = inpx_common.resolve_container_path(inpx_path, relpath)
    if not real:
        logger.warning("Container %s of %s is missing: its records are left out",
                       relpath, inpx_path)
        return None
    try:
        with inpx_common.open_container(real) as zf:
            names = zf.namelist()
    except (zipfile.BadZipFile, PermissionError) as e:
        logger.warning("Container %s is not a readable zip (%s): its records are left out",
                       real, e)
        return None
    return (set(names), {os.path.basename(n) for n in names}), real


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
    built from another catalog list. Records of a catalog that is missing
    now are left out: /get could not send them.
    """
    looked_up = [n for n in positive if len(n) >= MIN_INDEXED_LEN]
    if not looked_up:
        return None
    if not os.path.isfile(path):
        logger.info("No search index at %s; scanning the catalogs", path)
        return None

    try:
        con = _connect_ro(path)
        try:
            state = _built_from(con)
            # shortcut: an index built from older versions of these catalogs
            # still answers, without the records added since, until the hourly
            # job rebuilds it: a scan takes ~15 s a search, too slow for /ask's
            # many searches. Start the job when a catalog changes if that hour matters.
            if (not state or state["version"] != INDEX_VERSION
                    or [e["path"] for e in state["inpx_files"]] != inpx_files):
                logger.info("Search index is from another catalog list; scanning the catalogs")
                return None
            sources = {
                sid: (p, folder) for sid, p, folder in con.execute("SELECT * FROM src")
                if os.path.isfile(p)
            }
            # Quoted strings are literal in FTS5; a quote is escaped by doubling.
            query = " AND ".join('"' + n.replace('"', '""') + '"' for n in looked_up)
            rows = con.execute(
                "SELECT r.src, r.inner, r.line, r.withdrawn FROM fts JOIN rec r ON r.id = fts.rowid "
                "WHERE fts MATCH ? ORDER BY fts.rowid",
                (query,),
            )
            matches: list[dict] = []
            for src, inner, line, withdrawn in rows:
                if src not in sources:
                    continue
                if not inpx_common.line_matches(line.casefold(), positive, negative):
                    continue
                inpx_path, folder_index = sources[src]
                parsed = inpx_common.parse_inpx_record(line, folder_index, inner)
                if not parsed:
                    continue
                # Same limit rule as the scan: one more match proves truncation.
                if len(matches) >= max_collect:
                    return matches, True
                matches.append({**parsed, "inpx_path": inpx_path, "index_inner_name": inner,
                                "withdrawn": bool(withdrawn)})
            return matches, False
        finally:
            con.close()
    except (sqlite3.Error, ValueError, KeyError, TypeError) as e:
        logger.warning("Search index %s failed (%s); scanning the catalogs", path, e)
        return None


def random_record(path: str, inpx_files: list[str]) -> dict | None:
    """
    One uniformly random record from the index, as a match dict shaped
    like search()'s, or None when the index cannot serve: missing,
    unreadable or built from another catalog list. The index only holds
    records whose book file was on disk and readable when it was built,
    so every pick is sendable the way /get needs. Like search, records
    of a catalog that has gone missing since are never returned. A draw
    that no longer parses (a catalog's structure.info changed under the
    index) is redrawn, up to eight times, not returned.
    """
    if not os.path.isfile(path):
        logger.info("No search index at %s; no random pick from it", path)
        return None
    try:
        con = _connect_ro(path)
        try:
            state = _built_from(con)
            if (not state or state["version"] != INDEX_VERSION
                    or [e["path"] for e in state["inpx_files"]] != inpx_files):
                logger.info("Search index is from another catalog list; no random pick")
                return None
            sources = {
                sid: (p, folder) for sid, p, folder in con.execute("SELECT * FROM src")
                if os.path.isfile(p)
            }
            total = con.execute("SELECT COUNT(*) FROM rec").fetchone()[0]
            if not total:
                return None
            for _ in range(8):
                row = con.execute(
                    "SELECT src, inner, line FROM rec LIMIT 1 OFFSET abs(random()) % ?",
                    (total,),
                ).fetchone()
                if row is None or row[0] not in sources:
                    continue
                parsed = inpx_common.parse_inpx_record(row[2], sources[row[0]][1], row[1])
                if parsed:
                    return {**parsed, "inpx_path": sources[row[0]][0],
                            "index_inner_name": row[1]}
            return None
        finally:
            con.close()
    except (sqlite3.Error, ValueError, KeyError, TypeError) as e:
        logger.warning("Search index %s failed (%s); no random pick from it", path, e)
        return None
