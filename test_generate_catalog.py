"""Run with: python3 -m unittest"""
import csv
import io
import json
import os
import tempfile
import unittest
import zipfile
from unittest import mock

import generate_catalog as gc

from testhelpers import add_book_files


COMMON = "AUTHOR;GENRE;TITLE;SERIES;SERNO;FILE;SIZE;LIBID;DEL;EXT;DATE;"


def record(title, deleted="0", tail=("", "fb2-000001-000200.zip", "ru")):
    return "\x04".join(
        ["Lem", "sf", title, "", "", "100", "1", "100", deleted, "fb2", "2020-01-01",
         *tail]
    ) + "\r\n"


class Generator(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = os.path.join(tmp.name, "cache")
        self.inpx = os.path.join(tmp.name, "lib.inpx")
        with open(os.path.join(tmp.name, "bot.conf"), "w") as f:
            f.write(f"[bot]\ninpx_files = {self.inpx}\n")
        patcher = mock.patch.multiple(
            gc,
            BASE_DIR=tmp.name,
            CACHE_DIR=self.cache,
            CATALOG_META_PATH=os.path.join(self.cache, "catalog_meta.json"),
            # Outside the cache dir: the tests below count its files.
            SEARCH_INDEX_PATH=os.path.join(tmp.name, "index", "search.db"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def meta(self):
        return gc.inpx_common.load_catalog_meta(gc.CATALOG_META_PATH)

    def write_inpx(self, name, text, mode="w", path=None):
        with zipfile.ZipFile(path or self.inpx, mode) as zf:
            zf.writestr(name, text)

    def test_failed_run_keeps_old_catalog(self):
        self.write_inpx("a.inp", record("Solaris"))
        gc.main()
        good = sorted(os.listdir(self.cache))
        self.assertEqual(len(good), 2)  # one part + metadata

        # The library changes, and the next run cannot write its part.
        self.write_inpx("b.inp", record("Eden"), mode="a")
        with mock.patch.object(gc.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                gc.main()

        # Old catalog untouched, nothing left behind by the failed run.
        self.assertEqual(sorted(os.listdir(self.cache)), good)
        self.assertEqual(self.meta()["parts"], [good[0]])

    def test_failed_run_keeps_old_parts_when_metadata_is_unreadable(self):
        self.write_inpx("a.inp", record("Solaris"))
        gc.main()
        good = sorted(os.listdir(self.cache))
        with open(gc.CATALOG_META_PATH, "w") as f:
            f.write("{")  # damaged

        with mock.patch.object(gc.os, "replace", side_effect=OSError("disk full")):
            with self.assertLogs("inpx_common", "WARNING"), self.assertRaises(OSError):
                gc.main()
        self.assertEqual(sorted(os.listdir(self.cache)), good)

    def test_library_vanishing_mid_run_fails_the_run(self):
        # e.g. a network mount drops after main() checked the files: the
        # run must fail, not save a catalog without that library and
        # mark it valid until the INPX changes.
        other = os.path.join(os.path.dirname(self.inpx), "other.inpx")
        with open(os.path.join(os.path.dirname(self.inpx), "bot.conf"), "w") as f:
            f.write(f"[bot]\ninpx_files = {self.inpx}, {other}\n")
        self.write_inpx("a.inp", record("Solaris"))
        self.write_inpx("b.inp", record("Eden"), path=other)
        real = gc.inpx_columns_and_undeleted

        def columns_then_lose_other(files):
            # the mount drops after main() checked the files, before the read
            os.remove(other)
            return real(files)

        with mock.patch.object(gc, "inpx_columns_and_undeleted", columns_then_lose_other):
            with self.assertRaises(FileNotFoundError):
                gc.main()
        self.assertIsNone(self.meta())

    def test_hand_edited_meta_of_wrong_shape_regenerates(self):
        self.write_inpx("a.inp", record("Solaris"))
        gc.main()
        with open(gc.CATALOG_META_PATH, "w") as f:
            # Valid JSON, wrong shape: must count as "cache invalid" and
            # be regenerated, not crash the daily job forever.
            json.dump(
                {"version": 3, "inpx_files": [{"path": self.inpx}], "parts": [1]}, f
            )

        gc.main()

        self.assertEqual(self.meta()["version"], gc.CATALOG_VERSION)
        for name in self.meta()["parts"]:
            self.assertTrue(os.path.isfile(os.path.join(self.cache, name)))

    def test_missing_part_file_is_regenerated(self):
        self.write_inpx("a.inp", record("Solaris"))
        gc.main()
        part = self.meta()["parts"][0]
        os.remove(os.path.join(self.cache, part))  # e.g. a cache cleanup

        gc.main()  # the INPX did not change, the catalog must still come back
        for name in self.meta()["parts"]:
            self.assertTrue(os.path.isfile(os.path.join(self.cache, name)))

    def test_second_run_leaves_the_cache_to_the_first(self):
        self.write_inpx("a.inp", record("Solaris"))
        os.makedirs(self.cache)
        held = os.open(self.cache, os.O_RDONLY)
        self.addCleanup(os.close, held)
        gc.fcntl.flock(held, gc.fcntl.LOCK_EX)  # a run in progress
        with self.assertRaises(SystemExit):
            gc.main()
        self.assertEqual(os.listdir(self.cache), [])
        gc.fcntl.flock(held, gc.fcntl.LOCK_UN)
        gc.main()
        self.assertEqual(len(os.listdir(self.cache)), 2)  # one part + metadata

    def test_stray_meta_temp_from_a_killed_run_is_removed(self):
        # A run hard-killed between mkstemp and os.replace leaves a
        # .catalog_meta.*.tmp that nothing else would ever remove.
        self.write_inpx("a.inp", record("Solaris"))
        gc.main()
        stray = os.path.join(self.cache, ".catalog_meta.killed.tmp")
        with open(stray, "w") as f:
            f.write("{}")
        self.write_inpx("b.inp", record("Eden"), mode="a")  # force regeneration
        gc.main()
        self.assertFalse(os.path.exists(stray))

    def test_catalog_is_split_and_skips_replaced_versions(self):
        # A deleted record with an undeleted twin (same author and title) is a
        # replaced version: left out. Without one it was taken off the site:
        # kept, its DEL column says so.
        self.write_inpx(
            "a.inp",
            record("One") + record("Two", deleted="1") + record("Two")
            + record("Three") + record("Taken off", deleted="1"),
        )
        with mock.patch.object(gc, "ROWS_PER_PART", 2):
            gc.main()

        titles = []
        for name in self.meta()["parts"]:
            with zipfile.ZipFile(os.path.join(self.cache, name)) as zf:
                text = zf.read(zf.namelist()[0]).decode("utf-8")
            rows = list(csv.reader(io.StringIO(text)))
            self.assertEqual(rows[0][-2:], ["source_inpx", "index_inner_name"])
            for row in rows[1:]:  # folder and file name, not the full path
                self.assertEqual(
                    row[-2:], ["/".join(self.inpx.split(os.sep)[-2:]), "a.inp"]
                )
            titles.append([row[2] for row in rows[1:]])
        self.assertEqual(titles, [["One", "Two"], ["Three", "Taken off"]])

    def test_source_inpx_cell_is_formula_sanitised(self):
        # A catalog placed in a folder named like a formula must not put
        # a live formula in the CSV's path-derived source_inpx column.
        crafted = os.path.join(os.path.dirname(self.inpx), "=lib", "lib.inpx")
        os.makedirs(os.path.dirname(crafted))
        with open(os.path.join(os.path.dirname(self.inpx), "bot.conf"), "w") as f:
            f.write(f"[bot]\ninpx_files = {crafted}\n")
        self.write_inpx("a.inp", record("Solaris"), path=crafted)
        gc.main()

        with zipfile.ZipFile(os.path.join(self.cache, self.meta()["parts"][0])) as zf:
            text = zf.read(zf.namelist()[0]).decode("utf-8")
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual(rows[1][-2], "'=lib/lib.inpx")

    def test_byte_limit_below_the_header_still_puts_one_row_in_each_part(self):
        self.write_inpx("a.inp", record("One") + record("Two"))
        with mock.patch.object(gc, "MAX_PART_UNCOMPRESSED_BYTES", 1):
            gc.main()
        titles = []
        for name in self.meta()["parts"]:
            with zipfile.ZipFile(os.path.join(self.cache, name)) as zf:
                rows = list(csv.reader(io.StringIO(zf.read(zf.namelist()[0]).decode("utf-8"))))
            titles.append([row[2] for row in rows[1:]])
        self.assertEqual(titles, [["One"], ["Two"]])

    def test_a_catalog_needing_too_many_parts_fails_the_run(self):
        # The parts cap bounds the cache a hostile catalog can fill.
        self.write_inpx("a.inp", record("One") + record("Two"))
        with mock.patch.object(gc, "ROWS_PER_PART", 1), \
                mock.patch.object(gc, "MAX_CATALOG_PARTS", 1):
            with self.assertRaises(gc.inpx_common.InpxLimitError):
                gc.main()
        self.assertEqual(os.listdir(self.cache), [])  # nothing left behind

    def test_a_record_with_too_many_fields_fails_the_run(self):
        # Every extra field would become a CSV column every row is padded to.
        self.write_inpx("a.inp", "\x04".join(["x"] * 65) + "\r\n")
        with self.assertRaises(gc.inpx_common.InpxLimitError):
            gc.main()
        self.assertEqual(os.listdir(self.cache), [])

    def test_index_over_the_record_cap_keeps_the_previous_index(self):
        self.write_inpx("a.inp", record("Solaris") + record("Eden"))
        add_book_files(self.inpx)
        gc.main()
        self.assertEqual(self.indexed_titles(), ["Solaris", "Eden"])

        self.write_inpx("b.inp", record("Fiasco"), mode="a")
        add_book_files(self.inpx)
        with mock.patch.object(gc.search_index, "MAX_INDEX_RECORDS", 2):
            with self.assertRaises(gc.inpx_common.InpxLimitError):
                gc.main()
        # The old index still answers (without the new record).
        self.assertEqual(self.indexed_titles(), ["Solaris", "Eden"])

    def test_index_over_the_container_cap_is_not_written(self):
        self.write_inpx("a.inp", record("Solaris"))
        with mock.patch.object(gc.search_index, "MAX_INDEX_CONTAINERS", 0):
            with self.assertRaises(gc.inpx_common.InpxLimitError):
                gc.main()
        self.assertFalse(os.path.exists(gc.SEARCH_INDEX_PATH))

    def test_libraries_with_different_layouts_keep_their_columns(self):
        other = os.path.join(os.path.dirname(self.inpx), "other.inpx")
        with open(os.path.join(os.path.dirname(self.inpx), "bot.conf"), "w") as f:
            f.write(f"[bot]\ninpx_files = {self.inpx}, {other}\n")
        self.write_inpx("structure.info", COMMON + "INSNO;FOLDER;LANG;")
        self.write_inpx("a.inp", record("Solaris", tail=("7", "arch.zip", "ru")), mode="a")
        self.write_inpx("structure.info", COMMON + "LANG;LIBRATE;", path=other)
        self.write_inpx("b.inp", record("Eden", tail=("pl", "5")), mode="a", path=other)

        gc.main()

        (name,) = self.meta()["parts"]
        with zipfile.ZipFile(os.path.join(self.cache, name)) as zf:
            text = zf.read(zf.namelist()[0]).decode("utf-8")
        solaris, eden = csv.DictReader(io.StringIO(text))
        self.assertEqual(
            (solaris["TITLE"], solaris["INSNO"], solaris["FOLDER"], solaris["LANG"], solaris["LIBRATE"]),
            ("Solaris", "7", "arch.zip", "ru", ""),
        )
        self.assertEqual(
            (eden["TITLE"], eden["INSNO"], eden["FOLDER"], eden["LANG"], eden["LIBRATE"]),
            ("Eden", "", "", "pl", "5"),
        )


    def test_formula_cells_in_header_and_index_name_are_neutralised(self):
        # structure.info column names and index file names are zip content,
        # i.e. third-party data: they get the same formula treatment as
        # record values.
        self.write_inpx("structure.info", "=SUM(1+1)//C;TITLE;")
        self.write_inpx("=CMD('a')!A0.inp", record("Solaris"), mode="a")

        gc.main()

        (name,) = self.meta()["parts"]
        with zipfile.ZipFile(os.path.join(self.cache, name)) as zf:
            text = zf.read(zf.namelist()[0]).decode("utf-8")
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual(rows[0][0], "'=SUM(1+1)//C")  # header cell
        self.assertEqual(rows[1][-1], "'=CMD('a')!A0.inp")  # index_inner_name

    def indexed_titles(self, query="lem"):
        found = gc.search_index.search(gc.SEARCH_INDEX_PATH, [self.inpx], [query], [], 100)
        return None if found is None else [m["title"] for m in found[0]]

    def test_built_with_the_catalog_and_rebuilt_only_when_it_changes(self):
        self.write_inpx("a.inp", record("Solaris") + record("Solaris", deleted="1"))
        add_book_files(self.inpx)
        gc.main()
        self.assertEqual(self.indexed_titles(), ["Solaris"])
        built = os.stat(gc.SEARCH_INDEX_PATH)

        gc.main()  # nothing changed
        self.assertEqual(os.stat(gc.SEARCH_INDEX_PATH).st_ino, built.st_ino)

        self.write_inpx("b.inp", record("Eden"), mode="a")
        add_book_files(self.inpx)
        gc.main()
        self.assertEqual(self.indexed_titles(), ["Solaris", "Eden"])

    def test_rebuilt_when_an_archive_appears_or_changes(self):
        self.write_inpx("a.inp", record("Solaris"))
        self.write_inpx("b.inp", record("Eden"), mode="a")
        lib = os.path.dirname(self.inpx)
        with zipfile.ZipFile(os.path.join(lib, "a.zip"), "w") as zf:
            zf.writestr("100.fb2", "book")
        gc.main()
        self.assertEqual(self.indexed_titles(), ["Solaris"])  # b.zip not downloaded yet

        with zipfile.ZipFile(os.path.join(lib, "b.zip"), "w") as zf:
            zf.writestr("100.fb2", "book")
        gc.main()  # same catalog, new archive
        self.assertEqual(self.indexed_titles(), ["Solaris", "Eden"])

        with zipfile.ZipFile(os.path.join(lib, "b.zip"), "w") as zf:
            zf.writestr("other.fb2", "a different, longer book")
        gc.main()  # the archive changed and lost the book
        self.assertEqual(self.indexed_titles(), ["Solaris"])

    @unittest.skipIf(os.geteuid() == 0, "root reads files of any mode")
    def test_unreadable_archive_is_left_out_and_indexed_once_readable(self):
        self.write_inpx("a.inp", record("Solaris"))
        self.write_inpx("b.inp", record("Eden"), mode="a")
        add_book_files(self.inpx)
        b_zip = os.path.join(os.path.dirname(self.inpx), "b.zip")
        os.chmod(b_zip, 0)
        self.addCleanup(os.chmod, b_zip, 0o644)
        with self.assertLogs("search_index", "WARNING"):
            gc.main()  # finishes: the other archives are still indexed
        self.assertEqual(self.indexed_titles(), ["Solaris"])

        os.chmod(b_zip, 0o644)  # changes ctime only
        gc.main()
        self.assertEqual(self.indexed_titles(), ["Solaris", "Eden"])

    def test_failed_build_keeps_the_old_index_and_retries_next_run(self):
        self.write_inpx("a.inp", record("Solaris"))
        add_book_files(self.inpx)
        gc.main()
        self.write_inpx("b.inp", record("Eden"), mode="a")
        add_book_files(self.inpx)
        with mock.patch.object(gc.search_index, "_insert", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                gc.main()
        index_dir = os.path.dirname(gc.SEARCH_INDEX_PATH)
        self.assertEqual(os.listdir(index_dir), ["search.db"])  # no temp left behind
        self.assertEqual(self.indexed_titles(), ["Solaris"])  # the old index, without Eden

        gc.main()  # the CSV is valid by now; the index alone is rebuilt
        self.assertEqual(self.indexed_titles(), ["Solaris", "Eden"])

    def test_temp_file_of_a_killed_build_is_removed(self):
        self.write_inpx("a.inp", record("Solaris"))
        index_dir = os.path.dirname(gc.SEARCH_INDEX_PATH)
        os.makedirs(index_dir)
        stray = os.path.join(index_dir, ".search-killed.db.tmp")
        open(stray, "w").close()
        gc.main()
        self.assertEqual(os.listdir(index_dir), ["search.db"])


if __name__ == "__main__":
    unittest.main()
