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
# its book file on disk).
INDEX_VERSION = 6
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


def _built_from(con: sqlite3.Connection) -> dict | None:
    row = con.execute("SELECT value FROM meta WHERE key = 'state'").fetchone()
    return json.loads(row[0]) if row else None


def _container_sig(inpx_path: str, relpath: str) -> tuple[int, float]:
    """(size, ctime) of a record's container, (-1, 0.0) when there is none.
    ctime, not mtime: a chmod that makes an unreadable archive readable must
    also trigger a rebuild."""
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
    con.executemany("INSERT INTO rec VALUES (?, ?, ?, ?, ?)", batch)
    con.executemany(
        "INSERT INTO fts(rowid, lc) VALUES (?, ?)",
        ((rowid, line.casefold()) for rowid, _, _, line, _ in batch),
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
                CREATE TABLE rec(id INTEGER PRIMARY KEY, src INTEGER, inner TEXT, line TEXT,
                                 withdrawn INTEGER);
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
                names = inpx_common.read_inpx_field_names(inpx_path)
                del_index = inpx_common.field_index_from_names(
                    names, "DEL", inpx_common.DEFAULT_DEL_INDEX
                )
                folder_index = inpx_common.field_index_from_names(
                    names, "FOLDER", inpx_common.DEFAULT_FOLDER_INDEX
                )
                catalogs.append((src_id, inpx_path, del_index, folder_index))
                con.execute(
                    "INSERT INTO src VALUES (?, ?, ?)", (src_id, inpx_path, folder_index)
                )

            def records(inpx_path, del_index, folder_index):
                """(index file, line, deleted, parsed record) of every usable record."""
                for inner, _, line in inpx_common.iter_inpx_lines(inpx_path):
                    rec = inpx_common.parse_inpx_record(line, folder_index, inner)
                    if rec:
                        yield inner, line, inpx_common.is_deleted_record(line, del_index), rec

            # (catalog, relpath) -> (member names, member basenames), None if unusable
            books: dict[tuple[str, str], tuple[set, set] | None] = {}

            def book_on_disk(src_id: int, inpx_path: str, rec: dict) -> bool:
                relpath = rec["container_relpath"]
                if (inpx_path, relpath) not in books:
                    books[inpx_path, relpath] = _container_members(inpx_path, relpath)
                    con.execute(
                        "INSERT INTO container VALUES (?, ?, ?, ?)",
                        (src_id, relpath, *_container_sig(inpx_path, relpath)),
                    )
                members = books[inpx_path, relpath]
                # Like inpx_common.locate_book_member: exact name, then basename.
                name = rec["inner_book_name"]
                return members is not None and (name in members[0] or name in members[1])

            # A deleted record is a replaced version only if a record replacing
            # it can be sent: without that file the deleted copy is the book here.
            undeleted = {
                inpx_common.title_key(rec["author"], rec["title"])
                for src_id, inpx_path, del_index, folder_index in catalogs
                for _, _, deleted, rec in records(inpx_path, del_index, folder_index)
                if not deleted and book_on_disk(src_id, inpx_path, rec)
            }

            rowid = left_out = replaced = withdrawn = same_file = 0
            # (author, title, ext, size) of every record indexed so far, as hashes
            indexed_files: set[int] = set()
            for src_id, inpx_path, del_index, folder_index in catalogs:
                batch: list[tuple] = []
                for inner, line, deleted, rec in records(inpx_path, del_index, folder_index):
                    # A deleted version replaced by another would only add a duplicate.
                    if deleted and inpx_common.title_key(rec["author"], rec["title"]) in undeleted:
                        replaced += 1
                        continue
                    # Records whose book /get could not send are never shown.
                    if not book_on_disk(src_id, inpx_path, rec):
                        left_out += 1
                        continue
                    # Checked only now: a copy without its file must never hide one with it.
                    size = rec["fields"][6].strip()  # SIZE, field 7 in every known layout
                    if size:
                        file_key = hash((rec["author"].casefold(), rec["title"].casefold(),
                                         rec["ext"].casefold(), size))
                        if file_key in indexed_files:
                            same_file += 1
                            continue
                        indexed_files.add(file_key)
                    rowid += 1
                    withdrawn += deleted
                    batch.append((rowid, src_id, inner, line.rstrip("\r\n"), int(deleted)))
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
        logger.info(
            "Search index built: %d records (%d of them taken off their library's site); "
            "left out: %d replaced versions, %d without a book file on disk, "
            "%d copies of a file already indexed -> %s",
            rowid, withdrawn, replaced, left_out, same_file, path,
        )
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass


def _container_members(inpx_path: str, relpath: str) -> tuple[set, set] | None:
    """
    The member names (whole and basenames) of a record's container, or None
    when it is missing, not a readable zip, or not readable by this user (a
    lasting state: failing on it would stop every later build). Other read
    errors propagate: a passing I/O hiccup must fail the build, not drop a
    whole archive.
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
    return set(names), {os.path.basename(n) for n in names}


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
