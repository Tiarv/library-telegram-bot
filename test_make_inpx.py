"""Run with: python3 -m unittest"""
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from unittest import mock

import inpx_common as ic
import make_inpx


def write(root, rel, data=b"book"):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


class ParseName(unittest.TestCase):
    """Real file names from the IRC bookz lost&found tree."""

    CASES = [
        ("John Grisham - The King of Torts",
         ("John Grisham", "The King of Torts", "", "")),
        ("Mundy, Talbot - The Lady and The Lord (pdf)",
         ("Mundy, Talbot", "The Lady and The Lord", "", "")),
        ("Elmore Leonard - [Jack Foley 02] - Road Dogs (2009) (mobi)",
         ("Elmore Leonard", "Road Dogs", "Jack Foley", "02")),
        ("R. A. Salvatore - [The Dark Elf Trilogy 02] - Exile v2",
         ("R. A. Salvatore", "Exile", "The Dark Elf Trilogy", "02")),
        ("R.A. Salvatore - The Dark Elf 2 - Exile",
         ("R.A. Salvatore", "Exile", "The Dark Elf", "2")),
        ("Boba Fett - 1 - The Fight To Survive",
         ("Boba Fett", "The Fight To Survive", "", "1")),
        ("Marks, Laurie - Elemental Logic 03 - Water Logic-3S(v2)(html)",
         ("Marks, Laurie", "Water Logic-3S", "Elemental Logic", "03")),
        ("Lacey Alexander - [EC] - [Brides of Caralon 1] - RitualsofPassion",
         ("Lacey Alexander", "RitualsofPassion", "Brides of Caralon", "1")),
        ("Jami Alden - [The Gemini Men] - Caught",
         ("Jami Alden", "Caught", "The Gemini Men", "")),
        ("Gregg Olsen - Victim Six [html]",
         ("Gregg Olsen", "Victim Six", "", "")),
        ("Davidson-Night_of_Wenceslas-UC",
         ("", "Davidson-Night of Wenceslas-UC", "", "")),
        ("Ken Scholes and Lisa Desrochers - Chapter 15.5, Intersections and Interlopers (mobi)",
         ("Ken Scholes and Lisa Desrochers",
          "Chapter 15.5, Intersections and Interlopers", "", "")),
        ("Michael Cordy - The Miracle Strain (aka The Messiah Code) (1997) (mobi)",
         ("Michael Cordy", "The Miracle Strain (aka The Messiah Code)", "", "")),
        ("Eric Flint - [Assiti Shards] - 1635 The Eastern Front (2010) (BAEN) (com v4.0) (multi-html)",
         ("Eric Flint", "1635 The Eastern Front", "Assiti Shards", "")),
        ("Pulp - Ten Detective Aces.41.07. Hal Quincy - Fangs of Justice (pdf)",
         ("Pulp", "Ten Detective Aces.41.07. Hal Quincy - Fangs of Justice",
          "", "")),
        ("Anderson, Poul - Three Hearts And Three Lions - V3.0",
         ("Anderson, Poul", "Three Hearts And Three Lions", "", "")),
        ("Mickey Spillane - [Mike Hammer 07-09] - The Mike Hammer Collection Volume 3 (v5.0) (epub)",
         ("Mickey Spillane", "The Mike Hammer Collection Volume 3",
          "Mike Hammer 07-09", "")),
        ("Marie  Force - Love at First Flight (epub)",
         ("Marie Force", "Love at First Flight", "", "")),
        ("November, Sharyn (Ed.) - [Anthology] Firebirds [v1.0]",
         ("November, Sharyn (Ed.)", "Firebirds", "", "")),
        ("Agatha Christie - [Poirot 05] - The Mystery Of The Blue Train (Uc) (Pg),1928 [Txt]",
         ("Agatha Christie", "The Mystery Of The Blue Train", "Poirot", "05")),
    ]

    def test_samples(self):
        for stem, expected in self.CASES:
            with self.subTest(stem=stem):
                self.assertEqual(make_inpx.parse_name(stem), expected)


class Helpers(unittest.TestCase):
    def test_ext(self):
        self.assertEqual(make_inpx._ext("dir/book.lit"), "lit")
        self.assertEqual(make_inpx._ext("dir/.html"), "html")  # dotfile book
        self.assertEqual(make_inpx._ext("PDevil"), "")

    def test_pick_member(self):
        names = ["book/cover.jpg", "book/content.html", "book/content.htm"]
        self.assertEqual(make_inpx._pick_member(names), "book/content.html")
        self.assertIsNone(make_inpx._pick_member(["book/images"]))


@unittest.skipUnless(shutil.which("rar") and shutil.which("unrar"),
                     "needs the rar and unrar binaries")
class RarWrappers(unittest.TestCase):
    """A wrapper's pick and the adapter's read, against a real rar."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = os.path.join(tmp.name, "src")
        rar_dir = os.path.join(self.src, "2009", "2009-10-02")
        os.makedirs(rar_dir)
        self.rar = os.path.join(rar_dir, "Wrap - Book (html).rar")
        inner = os.path.join(tmp.name, "inner")
        write(inner, "Book (html)/cover.jpg", b"jpg")
        write(inner, "Book (html)/Book .htm", b"content")  # space before ext
        write(inner, "Book (html)/René.txt", b"accents")
        subprocess.run(["rar", "a", "-idq", self.rar, "Book (html)"],
                       check=True, capture_output=True, cwd=inner,
                       # a UTF-8 locale, or the é in a name is stored
                       # mangled when the test runner has a C locale
                       env={**os.environ, "LC_ALL": "C.UTF-8"})

    def wrapper_members(self):
        return ic.LooseContainer(self.src).wrapper_members()

    def test_pick_prefers_book_over_cover(self):
        names = self.wrapper_members()["2009/2009-10-02/Wrap - Book (html).rar"]
        self.assertEqual(make_inpx._pick_member(names),
                         "Book (html)/Book .htm")

    def test_loose_container_reads_it(self):
        member = "2009/2009-10-02/Wrap - Book (html).rar/Book (html)/Book .htm"
        with ic.LooseContainer(self.src) as cf:
            self.assertIn(member, cf.namelist())
            self.assertEqual(cf.read(member), b"content")
            self.assertGreater(cf.getinfo(member).file_size, 0)

    def test_extensionless_rar_is_a_wrapper_too(self):
        bare = os.path.join(os.path.dirname(self.rar), "Bare Book (html)")
        shutil.copy(self.rar, bare)
        member = "2009/2009-10-02/Bare Book (html)/Book (html)/Book .htm"
        with ic.LooseContainer(self.src) as cf:
            self.assertIn(member, cf.namelist())
            self.assertEqual(cf.read(member), b"content")

    def test_broken_rar_lists_nothing_and_build_skips_it(self):
        broken = os.path.join(os.path.dirname(self.rar), "Broken (html).rar")
        shutil.copy(self.rar, broken)
        with open(broken, "r+b") as f:
            f.truncate(60)  # headers gone
        members = self.wrapper_members()
        self.assertEqual(members["2009/2009-10-02/Broken (html).rar"], [])
        out = os.path.join(os.path.dirname(self.src), "out", "b.inpx")
        res = make_inpx.build(self.src, out)
        self.assertEqual(res["skipped"]["nothing readable inside rar"], 1)

    def test_nonascii_names_survive_a_nonutf8_locale(self):
        # unrar mangles non-ASCII member names to "?" in the C locale,
        # and systemd services run in one
        member = "2009/2009-10-02/Wrap - Book (html).rar/Book (html)/René.txt"
        with mock.patch.dict(os.environ, {}, clear=True):
            with ic.LooseContainer(self.src) as cf:
                self.assertIn(member, cf.namelist())
                self.assertEqual(cf.read(member), b"accents")


class Build(unittest.TestCase):
    """End to end: a fake tree in, a catalog the bot can actually read."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = os.path.realpath(tmp.name)
        self.src = os.path.join(self.tmp, "src")
        # next to src's parent, like .../downloads/irc-bookz/x.inpx
        self.out = os.path.join(self.tmp, "out", "test-catalog.inpx")

    def test_end_to_end(self):
        write(self.src, "2003/2003-05-19/John Grisham - The King of Torts.txt", b"torts")
        write(self.src, "2004/2004-01-08/Chad Oliver - King of the Hill (v1.1).htm", b"hill")
        write(self.src, "2009/2009-10-03/Marie  Force - Love at First Flight (epub).epub", b"flight")
        write(self.src, "2008/2008-10-02/E E Knight - [Age of Fire 02] - Dragon Avenger (html).lit", b"dragon")
        write(self.src, "2011/2011-01-17/Arthur Weigal - Burning Sands (html)", b"<html>")
        write(self.src, "2011/2011-01-17/Cover.jpg", b"jpeg")
        # space before the extension: FILE keeps the exact on-disk name
        write(self.src, "2007/2007-10-03/Patterson, James and Roughan, Howard"
                        " - You've Been Warned (V3.0) .lit", b"warned")
        write(self.src, "FileList.txt", b"not a book, and not in a date folder")
        write(self.src, "2010/2010-12-UNKNOWN/Terry Pratchett/"
                        "Terry Pratchett - [Discworld 04] - Mort (v4.0) (mobi).mobi", b"mort")
        wrap = write(self.src, "2005/2005-07-29&30&31/Wrap - Book Name (html).zip")
        with zipfile.ZipFile(wrap, "w") as z:
            z.writestr("book/cover.jpg", b"cover")
            z.writestr("book/content.html", b"content")
        # an archive lying about its format: no extension, "(pdf)" name
        sneaky = os.path.join(self.src, "2011", "2011-01-17", "Sneaky (pdf)")
        with zipfile.ZipFile(sneaky, "w") as z:
            z.writestr("dir/book.html", b"sneaky")
        # the "uns" tree: only a year, no date
        write(self.src, "2011/uns/07/Charlene Sands - [Dynasties - The Elliotts 06]"
                        " - Heiress Beware [lit].lit", b"heiress")
        # a year in a file's name is not a date: no date folder, no record
        write(self.src, "Year 2010 in Books.txt", b"undated")

        res = make_inpx.build(self.src, self.out)
        self.assertEqual(res["records"], 10)
        self.assertEqual(res["folder"], "src")
        # the jpg inside the date folder is skipped; the root file is
        # not even seen (no date folder), so it is not counted either
        self.assertEqual(dict(res["skipped"]), {"unsupported .jpg": 1})
        # loose mode: no container zip is written
        self.assertFalse(os.path.exists(
            os.path.splitext(self.out)[0] + ".zip"))

        # the declared layout: DEL 8, FOLDER 12, LANG 13
        self.assertEqual(ic.catalog_layout(self.out), (8, 12, 13))

        books = {}
        for inner, line in ic.iter_inpx_lines(self.out):
            rec = ic.parse_inpx_record(line, 12, inner)
            self.assertIsNotNone(rec, line)
            self.assertEqual(rec["container_relpath"], "src")
            container = ic.resolve_container_path(self.out, rec["container_relpath"])
            self.assertEqual(container, self.src)
            with ic.open_container(container) as cf:
                self.assertIsInstance(cf, ic.LooseContainer)
                member = ic.locate_book_member(cf, rec["inner_book_name"])
                self.assertIsNotNone(member, rec["inner_book_name"])
                books[rec["title"]] = (rec, cf.read(member))

        self.assertEqual(len(books), 8 + 2)
        heiress = books["Heiress Beware"]
        self.assertEqual(heiress[0]["fields"][10], "2011")  # DATE from the year
        self.assertEqual((heiress[0]["fields"][3], heiress[0]["fields"][4]),
                         ("Dynasties - The Elliotts", "06"))
        sneaky = books["Sneaky"]
        self.assertEqual((sneaky[0]["ext"], sneaky[1]), ("html", b"sneaky"))
        self.assertTrue(sneaky[0]["inner_book_name"].endswith(
            "Sneaky (pdf)/dir/book.html"))

        grisham, data = books["The King of Torts"]
        self.assertEqual((grisham["author"], data), ("John Grisham", b"torts"))
        self.assertEqual(grisham["fields"][10], "2003-05-19")  # DATE
        self.assertEqual(grisham["fields"][13], "en")          # LANG
        self.assertEqual(grisham["fields"][8], "0")            # DEL
        self.assertEqual(grisham["fields"][12], "src")         # FOLDER

        knight, _ = books["Dragon Avenger"]
        self.assertEqual((knight["fields"][3], knight["fields"][4]),
                         ("Age of Fire", "02"))  # SERIES, SERNO

        weigal, data = books["Burning Sands"]
        self.assertEqual((weigal["ext"], data), ("html", b"<html>"))

        warned = books["You've Been Warned"]
        self.assertTrue(warned[0]["inner_book_name"].endswith(
            "You've Been Warned (V3.0) .lit"))  # exact name, space kept
        self.assertEqual(warned[1], b"warned")

        self.assertEqual(books["Book Name"][1], b"content")  # from the zip wrapper
        self.assertEqual(books["Mort"][0]["fields"][10], "2010-12")  # UNKNOWN month
        self.assertEqual(books["Love at First Flight"][0]["author"], "Marie Force")

    def test_symlinks_leaving_the_source_are_not_cataloged(self):
        # A record for an escaping symlink would publish the outside
        # target's size — or, for a wrapper, its member names — through
        # /info and /dump; /get would only refuse it afterwards.
        write(self.src, "2003/2003-05-19/Good - Book.txt", b"good")
        outside = os.path.join(self.tmp, "outside")
        os.makedirs(outside)
        with open(os.path.join(outside, "secret.epub"), "wb") as f:
            f.write(b"secret")
        with zipfile.ZipFile(os.path.join(outside, "wrap.zip"), "w") as z:
            z.writestr("dir/book.html", b"secret")
        os.symlink(os.path.join(outside, "secret.epub"),
                   os.path.join(self.src, "2003", "2003-05-19",
                                "Stolen - Book (epub).epub"))
        os.symlink(os.path.join(outside, "wrap.zip"),
                   os.path.join(self.src, "2003", "2003-05-19",
                                "Stolen - Wrap (html).zip"))
        # a symlink that stays inside is ordinary library data
        os.symlink(os.path.join(self.src, "2003", "2003-05-19", "Good - Book.txt"),
                   os.path.join(self.src, "2003", "2003-05-19", "Link - Book.txt"))

        res = make_inpx.build(self.src, self.out)
        self.assertEqual(res["skipped"]["symlink outside the source folder"], 2)
        names = set()
        for inner, line in ic.iter_inpx_lines(self.out):
            rec = ic.parse_inpx_record(line, 12, inner)
            self.assertIsNotNone(rec, line)
            names.add(rec["inner_book_name"])
        self.assertEqual(names, {
            "2003/2003-05-19/Good - Book.txt",
            "2003/2003-05-19/Link - Book.txt",
        })

    def test_rejects_control_delimiters_in_names(self):
        # a supplier must not forge fields or records through a file or
        # archive member name carrying the record's own delimiters
        write(self.src, "2003/2003-05-19/Good - Book.txt", b"good")
        write(self.src, "2003/2003-05-19/Evil\x04Injection - Book.txt", b"bad")
        write(self.src, "2004/2004-01-08/Forged\r\n - Book.txt", b"bad")
        wrap = write(self.src, "2005/2005-07-29&30&31/Wrap - Book (html).zip")
        with zipfile.ZipFile(wrap, "w") as z:
            z.writestr("cover.jpg", b"cover")
            z.writestr("evil\x04book.html", b"evil")

        res = make_inpx.build(self.src, self.out)
        self.assertEqual(res["records"], 1)
        self.assertEqual(res["skipped"]["control delimiters in name"], 3)

        # the catalog that remains is structurally sound: one record,
        # one line, the declared 14 fields
        with zipfile.ZipFile(self.out) as z:
            lines = [l for l in
                     z.read("test-catalog.inp").decode("utf-8").split("\r\n") if l]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].count(make_inpx.SEP), 13)


if __name__ == "__main__":
    unittest.main()
