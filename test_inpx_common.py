"""Run with: python3 -m unittest"""
import io
import os
import struct
import tempfile
import time
import unittest
import zipfile
from unittest import mock

import inpx_common as ic


def line(*fields):
    return "\x04".join(fields) + "\r\n"


# AUTHOR GENRE TITLE SERIES SERNO FILE SIZE LIBID DEL EXT DATE INSNO FOLDER LANG
RECORD = line("Lem", "sf", "Solaris", "", "", "100", "1", "100", "0", "fb2",
              "2020-01-01", "", "arch.zip", "ru")


class ResolveContainerPath(unittest.TestCase):
    """An INPX is third-party data: it must not lead outside the library."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = os.path.realpath(tmp.name)
        # <tmp>/top/lib/catalog.inpx; allowed roots are lib/ and top/
        self.lib = os.path.join(self.tmp, "top", "lib")
        os.makedirs(os.path.join(self.lib, "sub"))
        os.makedirs(os.path.join(self.tmp, "outside"))
        self.inpx = os.path.join(self.lib, "catalog.inpx")
        self.secret = self.touch("outside", "secret.zip")

    def touch(self, *parts):
        path = os.path.join(self.tmp, *parts)
        open(path, "w").close()
        return path

    def test_finds_archives_inside_the_library(self):
        beside = self.touch("top", "lib", "a.zip")
        nested = self.touch("top", "lib", "sub", "b.zip")
        in_parent = self.touch("top", "c.zip")
        self.assertEqual(ic.resolve_container_path(self.inpx, "a.zip"), beside)
        self.assertEqual(ic.resolve_container_path(self.inpx, "sub\\b.zip"), nested)
        self.assertEqual(ic.resolve_container_path(self.inpx, "c.zip"), in_parent)

    def test_refuses_paths_that_leave_the_library(self):
        for relpath in (
            "../../outside/secret.zip",
            "sub/../../../outside/secret.zip",
            self.secret,  # absolute path
            "missing.zip",
            "",
        ):
            with self.subTest(relpath=relpath):
                self.assertIsNone(ic.resolve_container_path(self.inpx, relpath))

    def test_refuses_symlinks_that_leave_the_library(self):
        os.symlink(self.secret, os.path.join(self.lib, "link.zip"))
        os.symlink(os.path.join(self.tmp, "outside"), os.path.join(self.lib, "dir"))
        self.assertIsNone(ic.resolve_container_path(self.inpx, "link.zip"))
        self.assertIsNone(ic.resolve_container_path(self.inpx, "dir/secret.zip"))

    @unittest.skipUnless(
        os.path.realpath("/etc") == "/etc" and os.path.isfile("/etc/hostname"),
        "needs a real /etc directory containing a file",
    )
    def test_filesystem_root_is_only_a_root_when_the_catalog_is_there(self):
        # INPX in /etc: its parent "/" is never searched, or a catalog
        # on a top-level directory could serve any readable zip on disk.
        self.assertIsNone(ic.resolve_container_path("/etc/lib.inpx", "etc/hostname"))
        # INPX in "/" itself: the user made the whole disk the library.
        self.assertEqual(
            ic.resolve_container_path("/lib.inpx", "etc/hostname"), "/etc/hostname"
        )


class FieldIndex(unittest.TestCase):
    def test_default_without_names_vs_none_when_field_missing(self):
        self.assertEqual(ic.field_index_from_names(None, "DEL", 8), 8)
        self.assertEqual(ic.field_index_from_names(["AUTHOR", "del"], "DEL", 8), 1)
        self.assertIsNone(ic.field_index_from_names(["AUTHOR"], "DEL", 8))


class Records(unittest.TestCase):
    def test_parse_normal_record(self):
        rec = ic.parse_inpx_record(RECORD, folder_index=12)  # FOLDER per structure.info
        self.assertEqual(
            (rec["author"], rec["title"], rec["lib_id"], rec["ext"]),
            ("Lem", "Solaris", "100", "fb2"),
        )
        self.assertEqual(rec["inner_book_name"], "100.fb2")
        self.assertEqual(rec["container_relpath"], "arch.zip")
        self.assertEqual(len(rec["fields"]), 14)

    def test_parse_rejects_unusable_lines(self):
        self.assertIsNone(ic.parse_inpx_record("no separators here"))
        self.assertIsNone(ic.parse_inpx_record(line("Lem", "sf", "Solaris")))
        # no file name / no extension
        self.assertIsNone(ic.parse_inpx_record(RECORD.replace("\x04100\x041\x04", "\x04\x041\x04", 1)))
        self.assertIsNone(ic.parse_inpx_record(RECORD.replace("\x04fb2\x04", "\x04\x04")))

    def test_padded_record_is_refused(self):
        # Matches are kept whole for an hour: a padded record must not
        # multiply a search's memory.
        padded = RECORD.replace("\x04sf\x04", "\x04" + "x" * ic.MAX_RECORD_CHARS + "\x04", 1)
        self.assertNotEqual(padded, RECORD)
        self.assertIsNone(ic.parse_inpx_record(padded, folder_index=12))

    def test_extension_is_not_added_twice(self):
        rec = ic.parse_inpx_record(
            RECORD.replace("\x04100\x041\x04", "\x04book.FB2\x041\x04", 1), folder_index=12
        )
        self.assertEqual(rec["inner_book_name"], "book.FB2")

    def test_non_book_extension_is_refused(self):
        # The EXT field is the record's claim of what its file is; outside
        # BOOK_EXTS it names no book of this library, whatever file or
        # container the record points at (bot.conf, a member of the
        # operator's own zip in the parent, ...). Case does not matter.
        self.assertIsNone(ic.parse_inpx_record(
            RECORD.replace("\x04fb2\x04", "\x04conf\x04"), folder_index=12))
        self.assertIsNone(ic.parse_inpx_record(
            RECORD.replace("\x04fb2\x04", "\x04.EXE\x04"), folder_index=12))
        rec = ic.parse_inpx_record(
            RECORD.replace("\x04fb2\x04", "\x04FB2\x04"), folder_index=12)
        self.assertEqual((rec["ext"], rec["inner_book_name"]), ("FB2", "100.FB2"))

    def test_htmlz_is_a_book_extension(self):
        # Calibre's zip'd html: a record must resolve like any other
        # format, not fall through the wrapper branch that only rar/zip
        # extensions enter.
        rec = ic.parse_inpx_record(
            RECORD.replace("\x04fb2\x04", "\x04htmlz\x04"), folder_index=12)
        self.assertEqual((rec["ext"], rec["inner_book_name"]), ("htmlz", "100.htmlz"))

    def test_scan_and_kindle_formats_are_books(self):
        # tif: whole-book scans as single images (how IRC shared them in
        # 2012-13); azw4/kfx: Amazon print-replica and modern Kindle;
        # cbz: comic zip, the cbr sibling.
        for ext in ("tif", "azw4", "kfx", "cbz"):
            rec = ic.parse_inpx_record(
                RECORD.replace("\x04fb2\x04", f"\x04{ext}\x04"), folder_index=12)
            self.assertEqual(
                (rec["ext"], rec["inner_book_name"]), (ext, "100." + ext), ext)

    def test_deleted_flag(self):
        deleted = RECORD.replace("\x040\x04fb2", "\x041\x04fb2")
        self.assertFalse(ic.is_deleted_record(RECORD, 8))
        self.assertTrue(ic.is_deleted_record(deleted, 8))
        self.assertFalse(ic.is_deleted_record(deleted, None))  # no DEL column
        self.assertTrue(ic.is_deleted_record("no separators here", 8))


class Text(unittest.TestCase):
    def test_query_tokens(self):
        self.assertEqual(
            ic.tokenize_query("  Лем  SOLARIS -fb2 - "),
            (["лем", "solaris", "-"], ["fb2"]),
        )
        self.assertEqual(ic.tokenize_query("-fb2"), ([], ["fb2"]))
        # Duplicates are dropped and words past the cap ignored: each word
        # is checked against every scanned line.
        self.assertEqual(ic.tokenize_query("a " * 2048 + "-b " * 2048), (["a"], ["b"]))
        many = " ".join(f"w{i}" for i in range(100))
        self.assertEqual(len(ic.tokenize_query(many)[0]), ic.MAX_QUERY_TOKENS)

    def test_decode_utf8_then_cp1251(self):
        self.assertEqual(ic.decode_inpx_bytes("Лем".encode("utf-8")), "Лем")
        self.assertEqual(ic.decode_inpx_bytes("Лем".encode("cp1251")), "Лем")

    def test_csv_formula_cells_are_neutralised(self):
        self.assertEqual(ic.sanitize_csv_cell("=1+1"), "'=1+1")
        self.assertEqual(ic.sanitize_csv_cell("Solaris"), "Solaris")
        self.assertEqual(ic.sanitize_csv_cell("\r=HYPERLINK(1)"), "'\r=HYPERLINK(1)")
        self.assertEqual(ic.sanitize_csv_cell("\n=1"), "'\n=1")

    def test_generated_part_names_are_recognised(self):
        name = ic.catalog_part_name(1, "20260101T000000Z")
        self.assertEqual(name, "catalog-part01-20260101T000000Z.csv.zip")
        self.assertTrue(ic.is_catalog_part_name(name))
        self.assertFalse(ic.is_catalog_part_name("catalog_meta.json"))


class BotConf(unittest.TestCase):
    def test_inpx_files_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = os.path.join(tmp, "bot.conf")
            with self.assertRaises(ValueError):  # no file yet
                ic.load_inpx_files_from_bot_conf(conf)

            with open(conf, "w") as f:
                f.write(
                    "[bot]\ninpx_files =\n"
                    '    "/a/one.inpx",\n'
                    "    /b/two.inpx, '/c/three.inpx', /a/one.inpx\n"
                )
            self.assertEqual(  # the repeated path is kept once
                ic.load_inpx_files_from_bot_conf(conf),
                ["/a/one.inpx", "/b/two.inpx", "/c/three.inpx"],
            )

            with open(conf, "w") as f:
                # '%' is a legal path character; the default interpolation
                # used to crash the whole program on it.
                f.write("[bot]\ninpx_files = /data/100%books/lib.inpx\n")
            self.assertEqual(
                ic.load_inpx_files_from_bot_conf(conf),
                ["/data/100%books/lib.inpx"],
            )

            with open(conf, "w") as f:
                f.write("[bot]\ninpx_files =\n")
            with self.assertRaises(ValueError):
                ic.load_inpx_files_from_bot_conf(conf)


class IterInpxLines(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.inpx = os.path.join(tmp.name, "lib.inpx")
        with zipfile.ZipFile(self.inpx, "w") as zf:
            zf.writestr("structure.info", "AUTHOR;GENRE;TITLE;")
            zf.writestr("version.info", "20200101")
            zf.writestr("a.inp", "one\r\n\r\nдва\r\n")  # utf-8, with a blank line
            zf.writestr("b.inp", "три\r\n".encode("cp1251"))

    def test_yields_decoded_record_lines_only(self):
        self.assertEqual(
            list(ic.iter_inpx_lines(self.inpx)),
            [("a.inp", "one\r\n"), ("a.inp", "два\r\n"), ("b.inp", "три\r\n")],
        )

    def test_failed_structure_info_read_is_not_remembered(self):
        with open(self.inpx, "rb") as f:
            good = f.read()
        with open(self.inpx, "wb") as f:  # half-copied catalog
            f.write(good[:40])
        with self.assertLogs(ic.logger, "WARNING"):
            self.assertIsNone(ic.read_inpx_field_names(self.inpx))
        with open(self.inpx, "wb") as f:  # copy finished
            f.write(good)
        self.assertEqual(ic.read_inpx_field_names(self.inpx), ["AUTHOR", "GENRE", "TITLE", ""])
        # Names read now: no DEL, FOLDER or LANG column, so no default positions.
        self.assertEqual(ic.catalog_layout(self.inpx), (None, None, None))

    def test_unreadable_index_file_fails_the_read(self):
        real_open = zipfile.ZipFile.open

        def broken_a(zf, name, *args, **kwargs):
            if getattr(name, "filename", name) == "a.inp":
                raise zipfile.BadZipFile("corrupt")
            return real_open(zf, name, *args, **kwargs)

        with mock.patch.object(zipfile.ZipFile, "open", broken_a):
            with self.assertRaises(zipfile.BadZipFile):
                list(ic.iter_inpx_lines(self.inpx))

    def test_duplicate_member_names_yield_each_entry_once(self):
        # opening by name would serve the last of the duplicates twice
        dup = os.path.join(os.path.dirname(self.inpx), "dup.inpx")
        with zipfile.ZipFile(dup, "w") as zf:
            zf.writestr("a.inp", "first\r\n")
            zf.writestr("a.inp", "second\r\n")
        self.assertEqual([line for _, line in ic.iter_inpx_lines(dup)],
                         ["first\r\n", "second\r\n"])


class InpxParsingLimits(unittest.TestCase):
    """An INPX is third-party data: decompressing and parsing it is bounded,
    and a catalog that crosses a limit fails cleanly (InpxLimitError)
    instead of forcing unbounded memory, CPU or output."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def write_inpx(self, **members):
        path = os.path.join(self.dir, "lib.inpx")
        with zipfile.ZipFile(path, "w") as zf:
            for name, data in members.items():
                zf.writestr(name, data)
        return path

    def test_line_longer_than_the_cap_fails_the_catalog(self):
        with mock.patch.object(ic, "MAX_INPX_LINE_BYTES", 16):
            path = self.write_inpx(a_inp="ok\r\n" + "x" * 20 + "\r\n")
            with self.assertRaises(ic.InpxLimitError):
                list(ic.iter_inpx_lines(path))

    def test_too_many_records_fail_the_catalog(self):
        with mock.patch.object(ic, "MAX_INPX_RECORDS", 3):
            path = self.write_inpx(a_inp="one\ntwo\nthree\nfour\n")
            with self.assertRaises(ic.InpxLimitError):
                list(ic.iter_inpx_lines(path))

    def test_declared_size_over_the_cap_fails_before_decompression(self):
        def no_open(zf, name, *args, **kwargs):
            raise AssertionError("a member was decompressed despite the preflight")

        path = self.write_inpx(a_inp="0123456789" * 10)
        with mock.patch.object(ic, "MAX_INPX_UNCOMPRESSED_BYTES", 10), \
                mock.patch.object(zipfile.ZipFile, "open", no_open):
            with self.assertRaises(ic.InpxLimitError):
                list(ic.iter_inpx_lines(path))

    def test_too_many_members_fail_the_catalog(self):
        with mock.patch.object(ic, "MAX_INPX_MEMBERS", 2):
            path = self.write_inpx(a_inp="one\n", b_inp="two\n", c_inp="three\n")
            with self.assertRaises(ic.InpxLimitError):
                list(ic.iter_inpx_lines(path))

    def test_directory_entries_are_not_index_files(self):
        path = self.write_inpx(**{"dir/": "", "dir/a.inp": "one\n"})
        self.assertEqual(list(ic.iter_inpx_lines(path)), [("dir/a.inp", "one\n")])

    def test_oversized_structure_info_is_ignored(self):
        with mock.patch.object(ic, "MAX_STRUCTURE_INFO_BYTES", 8):
            path = self.write_inpx(**{"structure.info": "AUTHOR;" + "x" * 50})
            with self.assertLogs(ic.logger, "WARNING"):
                self.assertIsNone(ic.read_inpx_field_names(path))

    def test_structure_info_with_too_many_fields_is_ignored(self):
        path = self.write_inpx(**{"structure.info": "A;B;C;D;E;F;G;H"})
        with mock.patch.object(ic, "MAX_STRUCTURE_INFO_FIELDS", 4):
            with self.assertLogs(ic.logger, "WARNING"):
                self.assertIsNone(ic.read_inpx_field_names(path))
        # Within the cap the names are still read.
        with mock.patch.object(ic, "MAX_STRUCTURE_INFO_FIELDS", 10):
            self.assertEqual(
                ic.read_inpx_field_names(path), ["A", "B", "C", "D", "E", "F", "G", "H"]
            )


def zip64_ending(record_size: int) -> bytes:
    """A two-book zip whose ending is rewritten as zip64, like the big Lib.rus.ec
    archives, with the zip64 record's size field set to `record_size` (44 is
    right; their archiver wrote 56)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("1.fb2", "first book")
        zf.writestr("dir/2.fb2", "second book " * 100)
    data = buf.getvalue()
    eocd = data.rfind(b"PK\x05\x06")
    _, _, _, _, n, cd_size, cd_offset, _ = struct.unpack("<IHHHHIIH", data[eocd:eocd + 22])
    record = struct.pack("<IQHHIIQQQQ", 0x06064B50, record_size, 45, 45, 0, 0, n, n, cd_size, cd_offset)
    locator = struct.pack("<IIQI", 0x07064B50, 0, eocd, 1)
    ending = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, n, n, cd_size, 0xFFFFFFFF, 0)
    return data[:eocd] + record + locator + ending


class MisSizedZip64Record(unittest.TestCase):
    def write(self, data):
        tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        self.addCleanup(os.remove, tmp.name)
        with tmp:
            tmp.write(data)
        return tmp.name

    def test_archive_is_read_with_the_size_corrected(self):
        good, bad = self.write(zip64_ending(44)), self.write(zip64_ending(56))
        zipfile.ZipFile(good).close()  # the fixture itself is a valid zip64 archive
        with self.assertRaisesRegex(zipfile.BadZipFile, "Corrupt zip64"):
            zipfile.ZipFile(bad)
        with ic.open_container(bad) as zf:
            self.assertEqual(ic.locate_book_member(zf, "2.fb2"), "dir/2.fb2")
            self.assertEqual(zf.read("dir/2.fb2"), b"second book " * 100)
            self.assertIsNone(zf.testzip())  # every member's CRC checks out
        with open(bad, "rb") as f:
            self.assertEqual(f.read(), zip64_ending(56))  # the file is never changed

    def test_other_damage_is_still_refused(self):
        truncated = self.write(zip64_ending(56)[:-30])
        with self.assertRaises(zipfile.BadZipFile):
            ic.open_container(truncated)


class ZipDeclarationCaps(unittest.TestCase):
    """A hostile zip can promise millions of members, or a giant central
    directory, in its end records: the refusal must come before zipfile
    buffers either (an OOM kill is not a clean failure)."""

    def write(self, data):
        tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        self.addCleanup(os.remove, tmp.name)
        with tmp:
            tmp.write(data)
        return tmp.name

    def small_zip(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("1.fb2", "book")
        return buf.getvalue()

    def test_over_the_member_cap_is_refused_before_opening(self):
        data = self.small_zip()
        eocd = data.rfind(b"PK\x05\x06")
        # a zip64 record declaring 3M members, its locator, then the EOCD
        record = struct.pack("<IQHHIIQQQQ", 0x06064B50, 44, 45, 45, 0, 0,
                             3_000_000, 3_000_000, 100, 0)
        locator = struct.pack("<IIQI", 0x07064B50, 0, eocd, 1)
        ending = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, 0xFFFF, 0xFFFF,
                             100, 0, 0)
        path = self.write(data[:eocd] + record + locator + ending)
        with self.assertRaisesRegex(ic.InpxLimitError, "3000000 members"):
            ic.open_container(path)
        with self.assertRaisesRegex(ic.InpxLimitError, "3000000 members"):
            list(ic.iter_inpx_lines(path))

    def test_over_the_central_directory_cap_is_refused(self):
        data = bytearray(self.small_zip())
        eocd = data.rfind(b"PK\x05\x06")
        struct.pack_into("<I", data, eocd + 12, ic.MAX_ZIP_CENTRAL_DIR_BYTES + 1)
        path = self.write(bytes(data))
        with self.assertRaisesRegex(ic.InpxLimitError, "bytes of"):
            ic.open_container(path)

    def test_small_and_zip64_archives_still_open(self):
        with ic.open_container(self.write(self.small_zip())) as zf:
            self.assertEqual(zf.namelist(), ["1.fb2"])
        with ic.open_container(self.write(zip64_ending(56))) as zf:
            # the mis-sized Lib.rus.ec defect: declared sizes stay under the caps
            self.assertEqual(zf.namelist(), ["1.fb2", "dir/2.fb2"])


class LooseContainer(unittest.TestCase):
    """A directory of loose book files behind the ZipFile interface."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(tmp.name, "lib")
        os.makedirs(os.path.join(self.root, "2003", "2003-05-19"))
        self.book = os.path.join(self.root, "2003", "2003-05-19", "Book.lit")
        with open(self.book, "wb") as f:
            f.write(b"book")
        inner = os.path.join(self.root, "2003", "2003-05-19", "Wrap (html).zip")
        with zipfile.ZipFile(inner, "w") as z:
            z.writestr("dir/content.html", b"content")
            z.writestr("dir/cover.jpg", b"cover")
        self.member = "2003/2003-05-19/Wrap (html).zip/dir/content.html"
        # a book without any extension: the catalog's EXT field carries it
        self.bare = os.path.join(self.root, "2003", "2003-05-19", "Bare (html)")
        with open(self.bare, "wb") as f:
            f.write(b"bare")
        # an archive that lies about its format: no extension, "(html)" name
        sneaky_dir = os.path.join(self.root, "2011", "2011-01-17")
        os.makedirs(sneaky_dir)
        sneaky = os.path.join(sneaky_dir, "Sneaky (html)")
        with zipfile.ZipFile(sneaky, "w") as z:
            z.writestr("dir/book.html", b"sneaky book")
        self.sneaky = "2011/2011-01-17/Sneaky (html)/dir/book.html"
        # an epub is a zip too, but must never be treated as a wrapper
        with zipfile.ZipFile(os.path.join(self.root, "2003", "2003-05-19",
                                          "Book.epub"), "w") as z:
            z.writestr("mimetype", b"application/epub+zip")

    def test_directory_is_a_container(self):
        inpx = os.path.join(os.path.dirname(self.root), "catalog.inpx")
        open(inpx, "w").close()
        self.assertEqual(ic.resolve_container_path(inpx, "lib"), self.root)
        with ic.open_container(self.root) as cf:
            self.assertIsInstance(cf, ic.LooseContainer)

    def test_namelist_lists_files_and_wrapper_members(self):
        with ic.open_container(self.root) as cf:
            names = cf.namelist()
        self.assertIn("2003/2003-05-19/Book.lit", names)
        self.assertIn(self.member, names)
        # the index checks namelist directly: an extension-less file must
        # be listed under each possible EXT, the way /get resolves it
        self.assertIn("2003/2003-05-19/Bare (html).html", names)
        # the lying archive lists its members, like any wrapper
        self.assertIn(self.sneaky, names)
        # a file with an extension is never a wrapper, epub included
        self.assertNotIn("2003/2003-05-19/Book.epub/mimetype", names)

    def test_read_plain_wrapped_and_extensionless(self):
        with ic.open_container(self.root) as cf:
            self.assertEqual(cf.read("2003/2003-05-19/Book.lit"), b"book")
            self.assertEqual(cf.read(self.member), b"content")
            self.assertEqual(cf.getinfo(self.member).file_size, len(b"content"))
            self.assertGreater(
                cf.getinfo("2003/2003-05-19/Book.lit").file_size, 0)
            # the extension-less file, addressed the way the bot does it
            self.assertEqual(
                cf.read("2003/2003-05-19/Bare (html).html"), b"bare")
            # the lying archive serves its inner book
            self.assertEqual(cf.read(self.sneaky), b"sneaky book")
            self.assertEqual(cf.getinfo(self.sneaky).file_size,
                             len(b"sneaky book"))

    def test_missing_and_unsafe_names_are_refused(self):
        with ic.open_container(self.root) as cf:
            for name in ("no such file", "../Book.lit", "/etc/hostname",
                         "2003/../../Book.lit"):
                with self.subTest(name=name):
                    with self.assertRaises(KeyError):
                        cf.getinfo(name)

    def test_nonbook_files_of_the_directory_are_not_books(self):
        # The report's exfiltration: a record points its FOLDER at a
        # mixed-use directory (the bot's own repo, say) and FILE/EXT at a
        # file of it that is not a book. Neither the index (namelist)
        # nor /get (_resolve) may treat it as one, whatever EXT claims.
        conf = os.path.join(self.root, "bot.conf")
        with open(conf, "wb") as f:
            f.write(b"token = 1:secrets")
        key = os.path.join(self.root, "2003", "2003-05-19", "id_rsa")
        with open(key, "wb") as f:
            f.write(b"private key")
        with ic.open_container(self.root) as cf:
            names = cf.namelist()
            self.assertNotIn("bot.conf", names)
            # an extension-less file is not listed under a claimed EXT
            # either: only its "(fmt)" tag could name the format
            self.assertNotIn("2003/2003-05-19/id_rsa.fb2", names)
            for name in ("bot.conf",
                         "2003/2003-05-19/id_rsa.fb2",   # untagged file
                         "2003/2003-05-19/Bare (html).epub"):  # tag != EXT
                with self.subTest(name=name):
                    with self.assertRaises(KeyError):
                        cf.read(name)

    def test_symlinks_leaving_the_tree_are_refused(self):
        # The tree is third-party data like the INPX itself: a symlinked
        # member must not serve a file from outside the library.
        outside = os.path.join(os.path.dirname(self.root), "secret.fb2")
        with open(outside, "wb") as f:
            f.write(b"secret")
        os.symlink(outside, os.path.join(self.root, "2003", "2003-05-19", "link.fb2"))
        os.symlink(os.path.dirname(outside), os.path.join(self.root, "2003", "evil"))
        with ic.open_container(self.root) as cf:
            for name in ("2003/2003-05-19/link.fb2", "2003/evil/secret.fb2"):
                with self.subTest(name=name):
                    with self.assertRaises(KeyError):
                        cf.read(name)

    def test_symlinks_leaving_the_tree_are_not_listed(self):
        # What read() refuses must not be indexed either: listing an
        # escaping symlink would publish the outside file's existence
        # and size, and — for a wrapper — its member names.
        outside = os.path.dirname(self.root)
        secret_fb2 = os.path.join(outside, "secret.fb2")
        with open(secret_fb2, "wb") as f:
            f.write(b"secret")
        secret_zip = os.path.join(outside, "secret.zip")
        with zipfile.ZipFile(secret_zip, "w") as z:
            z.writestr("dir/book.html", b"secret book")
        os.symlink(secret_fb2, os.path.join(
            self.root, "2003", "2003-05-19", "link.fb2"))
        os.symlink(secret_zip, os.path.join(
            self.root, "2003", "2003-05-19", "leak.zip"))
        # a symlink that stays inside is ordinary library data
        os.symlink(self.book, os.path.join(
            self.root, "2003", "2003-05-19", "inside.lit"))

        cf = ic.LooseContainer(self.root)
        names = cf.namelist()
        self.assertIn("2003/2003-05-19/inside.lit", names)
        self.assertNotIn("2003/2003-05-19/link.fb2", names)
        self.assertNotIn("2003/2003-05-19/leak.zip/dir/book.html", names)
        self.assertNotIn("2003/2003-05-19/leak.zip", cf.wrapper_members())


class UnrarBounds(unittest.TestCase):
    """unrar on a third-party wrapper is untrusted work: listing and
    extraction are bounded in time and captured output, extraction is
    killed as a process group, and getinfo() preflights with the member's
    declared unpacked size. A fake unrar stands in, so the real binary is
    not needed."""

    MEMBER = "2003/2003-05-19/Wrap (html).rar/book.epub"
    REL = "2003/2003-05-19/Wrap (html).rar"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(tmp.name, "lib")
        os.makedirs(os.path.join(self.root, "2003", "2003-05-19"))
        self.rar = os.path.join(self.root, "2003", "2003-05-19",
                                "Wrap (html).rar")
        with open(self.rar, "wb") as f:
            f.write(b"Rar!\x1a\x07\x00")
        self.bin = os.path.join(tmp.name, "bin")
        os.makedirs(self.bin)

    def fake_unrar(self, script: str) -> None:
        path = os.path.join(self.bin, "unrar")
        with open(path, "w") as f:
            f.write("#!/bin/sh\n" + script)
        os.chmod(path, 0o755)
        # _UNRAR_ENV captured PATH at import; point it at the fake first
        patcher = mock.patch.dict(
            ic._UNRAR_ENV,
            {"PATH": self.bin + os.pathsep + ic._UNRAR_ENV["PATH"]})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_listing_past_the_deadline_lists_nothing(self):
        self.fake_unrar("sleep 300\n")
        with mock.patch.object(ic, "UNRAR_TIMEOUT_SECONDS", 0.5):
            started = time.monotonic()
            members = ic.LooseContainer(self.root).wrapper_members()
        self.assertEqual(members[self.REL], [])
        # the worker is freed at the deadline, not after the sleep
        self.assertLess(time.monotonic() - started, 30)

    def test_listing_past_the_output_cap_lists_nothing(self):
        self.fake_unrar("yes 'AAAAAAAA'\n")
        with mock.patch.object(ic, "_UNRAR_LIST_CAP_BYTES", 65536):
            members = ic.LooseContainer(self.root).wrapper_members()
        self.assertEqual(members[self.REL], [])

    def test_extraction_past_the_deadline_raises(self):
        self.fake_unrar(
            'case "$1" in\n'
            '  lb) printf "book.epub\\n"; exit 0;;\n'
            '  lt) printf "Name: book.epub\\nType: File\\nSize: 7\\n"; exit 0;;\n'
            '  p) printf "book"; sleep 300;;\n'  # emits, then stays silent
            'esac\n'
        )
        with mock.patch.object(ic, "UNRAR_TIMEOUT_SECONDS", 0.5):
            started = time.monotonic()
            with ic.LooseContainer(self.root) as cf:
                with self.assertRaises(ic.ExtractTimedOutError):
                    cf.read(self.MEMBER)
        self.assertLess(time.monotonic() - started, 30)

    def test_getinfo_preflights_with_the_declared_size(self):
        self.fake_unrar(
            'case "$1" in\n'
            '  lb) printf "book.epub\\n"; exit 0;;\n'
            '  lt) printf "Name: book.epub\\nType: File\\nSize: 123456789\\n"; exit 0;;\n'
            '  p) printf "book";;\n'
            'esac\n'
        )
        with ic.LooseContainer(self.root) as cf:
            self.assertEqual(cf.getinfo(self.MEMBER).file_size, 123456789)

    def test_getinfo_falls_back_to_the_wrapper_size(self):
        # a listing without sizes (another unrar, a broken archive) must
        # not break getinfo: the wrapper's size stands in, as before
        self.fake_unrar(
            'case "$1" in\n'
            '  lb) printf "book.epub\\n"; exit 0;;\n'
            '  *) exit 1;;\n'
            'esac\n'
        )
        with ic.LooseContainer(self.root) as cf:
            self.assertEqual(cf.getinfo(self.MEMBER).file_size,
                             os.path.getsize(self.rar))


if __name__ == "__main__":
    unittest.main()
