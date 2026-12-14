#!/usr/bin/env python3
"""
Build an INPX catalog for the bot from a folder of loose book files,
the IRC #bookz "lost&found" kind of tree:

    <year>/<date>/Author - Title.ext
    <year>/<date>/Author - [Series 02] - Title (fmt).ext
    <year>/<date>/Author - Title (html).rar|zip    (the book is inside)

Usage:
    python3 make_inpx.py SOURCE_DIR OUTPUT.inpx

The records point straight into SOURCE_DIR (a FOLDER field; the
structure.info inside declares it), so the bot reads the books in place
through inpx_common.LooseContainer: nothing is copied or repacked and
the folder can be read-only. SOURCE_DIR must live inside OUTPUT's own
directory or that directory's parent — the FOLDER field is the path from
there back to SOURCE_DIR.

rar/zip wrappers are listed (not unpacked) to pick the one book file
inside; the unrar binary is needed for .rar. A file with no extension is
treated as its trailing "(fmt)" hint.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from collections import Counter

from inpx_common import BOOK_EXTS, LooseContainer, resolves_inside

SEP = "\x04"
LANG = "en"
GENRE = "unknown"

# Which file inside a rar/zip wrapper is the book: BOOK_EXTS order.
# Files that travel inside wrappers but are never the book itself.
SIDECAR_EXTS = {"jpg", "jpeg", "gif", "png", "css", "opf", "ncx", "nfo"}

DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
GUESS_EXT_RE = re.compile(r"\((%s)\)$" % "|".join(BOOK_EXTS), re.IGNORECASE)
BRACKET_RE = re.compile(r"\[([^\[\]]*)\]")

# The record layout, declared to the bot by the structure.info written
# next to the .inp: the plain MyHomeLib fields, an empty INSNO slot, then
# FOLDER (the loose container) and LANG.
STRUCTURE_INFO = "AUTHOR;GENRE;TITLE;SERIES;SERNO;FILE;SIZE;LIBID;DEL;EXT;DATE;;FOLDER;LANG"


class Skip(Exception):
    """A file that cannot become a record; str(e) says why."""


def clean_ws(s: str) -> str:
    return " ".join(s.split())


def _is_tag(bracket: str) -> bool:
    """A bracket naming formats or a short publisher tag, not a series."""
    parts = [p.strip() for p in bracket.split(",")]
    if parts and all(p.lower() in set(BOOK_EXTS) | SIDECAR_EXTS for p in parts):
        return True
    if bracket.lower() in {"anthology", "novelette", "novella", "collection"}:
        return True
    if re.fullmatch(r"(?:com\s+)?[vV]\d+(?:\.\d+)?", bracket):
        return True
    return bool(re.fullmatch(r"[A-Z0-9&!./-]{1,6}", bracket))


def strip_parens(title: str) -> str:
    # Bookz titles trail release tags: (v1.0) (com v4.0) (1918) (html)
    # (BAEN). "(aka ...)" carries real title information and stays.
    while True:
        m = re.search(r"\s*\([^()]*\)\s*$", title)
        if not m or "aka" in m.group(0).lower():
            return title.rstrip()
        title = title[:m.start()]


def parse_name(stem: str) -> tuple[str, str, str, str]:
    """
    (author, title, series, serno) from a bookz file name without its
    extension. "Author - " is the author; a "[Series 03]" bracket or a
    numbered "Series Name 03 -" segment gives series and number.
    """
    if " - " in stem:
        author, rest = stem.split(" - ", 1)
    else:
        author, rest = "", stem.replace("_", " ")
    author = clean_ws(author.strip())

    series = serno = ""
    # brackets first: their content can contain " - " itself
    brackets = [m.group(1).strip() for m in BRACKET_RE.finditer(rest)]
    for b in brackets:
        m = re.fullmatch(r"(.*\S)\s+(\d{1,4})", b)
        if m:  # "[Jack Foley 02]", "[Dynasties - The Elliotts 06]"
            series, serno = clean_ws(m.group(1)), m.group(2)
            break
    if not series:
        for b in brackets:  # "[The Gemini Men]"; [EC]-style tags stay out
            if not _is_tag(b):
                series = clean_ws(b)
                break
    rest = BRACKET_RE.sub(" ", rest)

    kept = []
    for seg in rest.split(" - "):
        seg = clean_ws(seg)
        if seg:
            kept.append(seg)
    if not series and not serno and len(kept) > 1:
        m = re.fullmatch(r"(?:(.*\S)\s+)?(\d{1,4})", kept[0])
        if m:  # "The Dark Elf 2 - Exile", "1 - The Fight To Survive"
            series, serno = clean_ws(m.group(1) or ""), m.group(2)
            kept = kept[1:]

    title = " - ".join(kept)
    title = re.sub(r",\s*(?:19|20)\d{2}\s*$", "", title)  # "(Pg),1928 [Txt]"
    title = strip_parens(title)
    title = re.sub(r"\s*-\s*[vV]\d+(\.\d+)?$", "", title)  # "... - V3.0"
    title = re.sub(r"\s+[vV]\d+(\.\d+)?$", "", title)      # "Exile v2"
    return author, title or clean_ws(stem), series, serno


def _ext(path: str) -> str:
    """The extension of a file name; ".html" (the whole name after the
    leading dot) counts as one, unlike os.path.splitext."""
    base = os.path.basename(path)
    stem = base[1:] if base.startswith(".") else base
    if "." in stem:
        return stem.rsplit(".", 1)[-1]
    return stem if base.startswith(".") else ""


def iter_source_files(source: str):
    """Yield (path, posix relpath, release date) for every file under a
    date-named folder: 2003-05-19, 2005-07-29&30&31, 2010-10-UNKNOWN,
    the bare year of an "uns" tree (2011/uns/07/...), and any author
    subfolders inside them. Only directory names carry the date: a file
    named after a year in an undated folder stays out. Files are yielded
    as found, symlinks included; build() drops the ones whose resolved
    path leaves the source folder, which the bot would refuse to serve."""
    for dp, dns, fns in os.walk(source):
        dns.sort()
        if not fns:
            continue
        rel = os.path.relpath(dp, source).replace(os.sep, "/")
        date = ""
        for part in rel.split("/"):
            m = (DATE_RE.search(part) or re.search(r"\d{4}-\d{2}", part)
                 or re.search(r"(?:19|20)\d{2}", part))
            # the most specific wins: 2003-05-19 over 2010-10 over 2011
            if m and len(m.group(0)) > len(date):
                date = m.group(0)
        if not date:
            continue
        for fn in sorted(fns):
            yield os.path.join(dp, fn), f"{rel}/{fn}", date


def _pick_member(names: list[str]) -> str | None:
    """The one book file of a wrapper: best extension first, then
    alphabetically (listing a rar gives no sizes to rank by)."""
    def rank(n: str):
        ext = _ext(os.path.basename(n)).lower()
        pri = BOOK_EXTS.index(ext) if ext in BOOK_EXTS else len(BOOK_EXTS)
        return (pri, n)

    books = [n for n in names if "." in os.path.basename(n)]
    return min(books, key=rank) if books else None


def describe(path: str, rel: str,
             wrappers: dict[str, list[str]]) -> tuple[str, int, str]:
    """(member name, size, extension) of the book this file is or holds.
    The member name is the file's path from the source root, with its
    extension (the bot strips only surrounding whitespace, so names with
    inner spaces survive); a wrapper's member is "<wrapper>/<inner>".
    `wrappers` is LooseContainer(source).wrapper_members()."""
    base, dot_ext = os.path.splitext(os.path.basename(path))
    ext = dot_ext.lstrip(".").lower()
    if ext in BOOK_EXTS:
        return rel, os.path.getsize(path), ext
    if ext in ("rar", "zip") or (not ext and rel in wrappers):
        names = wrappers.get(rel) or []
        best = _pick_member(names)
        if best is None:
            raise Skip("nothing readable inside " + (ext or "archive"))
        # The wrapper's size stands in for the member's here; the bot's
        # getinfo() preflights with the member's declared unpacked size
        # instead (unrar's listing), falling back to this stand-in.
        return f"{rel}/{best}", os.path.getsize(path), _ext(best).lower()
    if not ext:
        m = GUESS_EXT_RE.search(base)
        if not m:
            raise Skip("no extension")
        return rel, os.path.getsize(path), m.group(1).lower()
    raise Skip("unsupported ." + ext)


def build(source: str, out_inpx: str) -> dict:
    """Scan SOURCE_DIR and write OUTPUT.inpx pointing into it."""
    source = os.path.abspath(source)
    out_inpx = os.path.abspath(out_inpx)
    if not os.path.isdir(source):
        sys.exit(f"not a directory: {source}")
    if os.path.commonpath([out_inpx, source]) == source:
        sys.exit("output must live outside the source folder")

    folder = None
    for base in (os.path.dirname(out_inpx), os.path.dirname(os.path.dirname(out_inpx))):
        rel = os.path.relpath(source, base)
        if not rel.startswith(".."):
            folder = rel.replace(os.sep, "/")
            break
    if folder is None:
        sys.exit("SOURCE_DIR must sit inside the output's directory "
                 "or that directory's parent (the FOLDER field is the "
                 "path from there)")

    records: list[str] = []
    skipped: Counter = Counter()
    wrappers = LooseContainer(source).wrapper_members()
    for path, rel, date in iter_source_files(source):
        if os.path.islink(path) and not resolves_inside(source, path):
            # the bot refuses such a file at /get; a record for it would
            # only publish the outside target's size — or, for a
            # wrapper, its member names — through /info and /dump
            skipped["symlink outside the source folder"] += 1
            continue
        try:
            member, size, ext = describe(path, rel, wrappers)
        except Skip as e:
            skipped[str(e)] += 1
            continue
        except Exception as e:  # one broken file must not stop the run
            skipped[f"error: {e!r}"] += 1
            continue
        author, title, series, serno = parse_name(
            os.path.splitext(os.path.basename(path))[0])
        fields = (author, GENRE, title, series, serno, member, str(size),
                  str(len(records) + 1), "0", ext, date, "", folder, LANG)
        # File and archive member names are supplier data ending up in a
        # delimiter-separated record: a \x04 or CRLF inside one could
        # forge extra fields or whole catalog records.
        if any(c in f for f in fields for c in (SEP, "\r", "\n")):
            skipped["control delimiters in name"] += 1
            continue
        records.append(SEP.join(fields))

    stem = os.path.splitext(os.path.basename(out_inpx))[0]
    os.makedirs(os.path.dirname(out_inpx) or ".", exist_ok=True)
    with zipfile.ZipFile(out_inpx + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("structure.info", STRUCTURE_INFO + "\r\n")
        z.writestr(stem + ".inp", "".join(r + "\r\n" for r in records))
    os.replace(out_inpx + ".tmp", out_inpx)

    return {"records": len(records), "skipped": skipped, "folder": folder,
            "output": out_inpx}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Build an INPX catalog pointing into a folder of "
                    "loose book files, for the bot.")
    ap.add_argument("source", help="the folder of books (only ever read)")
    ap.add_argument("output", help="output .inpx path")
    args = ap.parse_args(argv)
    res = build(args.source, args.output)
    print(f"{res['records']} records -> {res['output']} "
          f"(FOLDER {res['folder']!r})")
    for reason, n in res["skipped"].most_common():
        print(f"skipped {n:5d}  {reason}")


if __name__ == "__main__":
    main()
