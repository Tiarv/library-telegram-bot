"""Run with: python3 -m unittest (needs python-telegram-bot installed)"""
import asyncio
import json
import os
import random
import subprocess
import tempfile
import time
import unittest
import zipfile
from types import SimpleNamespace
from unittest import mock

import bot
import i18n
import inpx_common
from telegram.constants import ParseMode
from telegram.error import NetworkError, RetryAfter, TelegramError, TimedOut

from testhelpers import add_book_files


def record(title, deleted="0", folder=None):
    """One INPX line; `folder` adds the INSNO;FOLDER columns (fields 12, 13)."""
    fields = ["Lem", "sf", title, "", "", "100", "1", "100", deleted, "fb2", "2020-01-01"]
    fields += ["", folder, "ru"] if folder else ["ru", "", ""]
    return "\x04".join(fields) + "\r\n"


def fake_update(text):
    message = SimpleNamespace(
        text=text, reply_text=mock.AsyncMock(), delete=mock.AsyncMock()
    )
    return SimpleNamespace(
        effective_message=message,
        effective_chat=SimpleNamespace(id=1),
        effective_user=SimpleNamespace(id=1, username=None),
    )


def _tiny_inpx(path):
    """An existing, readable INPX: a valid (empty) zip archive."""
    with zipfile.ZipFile(path, "w"):
        pass
    return path


class DeepLinks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"title": "new search"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)

    async def test_link_from_older_search_is_refused(self):
        update = fake_update("/start get_bbbbbbbb_1")
        with mock.patch.object(bot, "pickfmt", mock.AsyncMock()) as pickfmt:
            await bot.start(update, SimpleNamespace(args=["get_bbbbbbbb_1"]))
        pickfmt.assert_not_awaited()
        self.assertIn("older search", update.effective_message.reply_text.await_args[0][0])

    async def test_link_from_current_search_works(self):
        update = fake_update("/start get_aaaaaaaa_1")
        context = SimpleNamespace(args=["get_aaaaaaaa_1"])
        with mock.patch.object(bot, "pickfmt", mock.AsyncMock()) as pickfmt:
            await bot.start(update, context)
        pickfmt.assert_awaited_once()
        self.assertEqual(context.args, ["1"])

    async def test_malformed_link_parameter_is_refused(self):
        update = fake_update("/start get_zzzzzzzz_1")
        with mock.patch.object(bot, "pickfmt", mock.AsyncMock()) as pickfmt:
            await bot.start(update, SimpleNamespace(args=["get_zzzzzzzz_1"]))
        pickfmt.assert_not_awaited()
        self.assertIn(
            "Invalid link parameter",
            update.effective_message.reply_text.await_args[0][0],
        )


class StrictNumbers(unittest.TestCase):
    def test_parse_index_rejects_what_int_would_accept(self):
        self.assertEqual(bot._parse_index("1"), 1)
        self.assertEqual(bot._parse_index("-12"), -12)
        for bad in ("1_0", "١", "1.5", "", "+1", " 1", "12345678"):
            with self.subTest(bad=bad):
                self.assertIsNone(bot._parse_index(bad))


class BareFind(unittest.IsolatedAsyncioTestCase):
    async def test_find_without_words_shows_usage_and_does_not_search(self):
        update = fake_update("/find")
        with mock.patch.object(
            bot, "search_in_inpx_records", side_effect=AssertionError
        ):
            await bot.check_inpx(update, SimpleNamespace(args=[]))
        self.assertIn(
            "provide a search query",
            update.effective_message.reply_text.await_args[0][0],
        )


class LibraryGone(unittest.IsolatedAsyncioTestCase):
    async def test_missing_library_is_not_reported_as_book_not_found(self):
        update = fake_update("lem")
        with mock.patch.object(bot, "INPX_FILES", ["/nonexistent/lib.inpx"]), mock.patch.object(
            bot, "search_in_inpx_records", side_effect=AssertionError
        ):
            await bot.check_inpx(update, SimpleNamespace(args=None))
        self.assertIn("unavailable", update.effective_message.reply_text.await_args[0][0])

    async def test_partially_missing_catalog_searches_the_rest_with_a_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            update = fake_update("lem")
            with mock.patch.object(
                bot, "INPX_FILES", [_tiny_inpx(os.path.join(tmp, "lib.inpx")),
                                    "/nonexistent/lib.inpx"]
            ), mock.patch.object(
                bot, "search_in_inpx_records", return_value=([], False, [])
            ) as search:
                await bot.check_inpx(update, SimpleNamespace(args=None))
        search.assert_called_once()
        first_reply = update.effective_message.reply_text.await_args_list[0].args[0]
        self.assertIn("lib.inpx", first_reply)
        self.assertIn("Searching", first_reply)

    async def test_unreadable_catalog_is_not_reported_as_book_not_found(self):
        # e.g. the catalog file is being replaced on disk right now
        with tempfile.TemporaryDirectory() as tmp:
            half = os.path.join(tmp, "half-copied.inpx")
            with open(half, "wb") as f:
                f.write(b"PK\x03\x04truncated")
            update = fake_update("lem")
            with mock.patch.object(bot, "INPX_FILES", [half]), mock.patch.object(
                bot, "search_in_inpx_records", side_effect=AssertionError
            ):
                await bot.check_inpx(update, SimpleNamespace(args=None))
        self.assertIn("unavailable", update.effective_message.reply_text.await_args[0][0])


class LongQuery(unittest.IsolatedAsyncioTestCase):
    async def test_very_long_query_is_still_searched(self):
        with tempfile.TemporaryDirectory() as tmp:
            update = fake_update("x" * 4096)
            with mock.patch.object(
                bot, "INPX_FILES", [_tiny_inpx(os.path.join(tmp, "lib.inpx"))]
            ), mock.patch.object(
                bot, "search_in_inpx_records", return_value=([], False, [])
            ) as search:
                await bot.check_inpx(update, SimpleNamespace(args=None))
        search.assert_called_once()
        for call in update.effective_message.reply_text.await_args_list:
            self.assertLessEqual(len(call.args[0]), bot.TELEGRAM_MAX_MESSAGE_LEN)


def write_meta(cache, parts):
    with open(os.path.join(cache, "catalog_meta.json"), "w") as f:
        json.dump({"parts": parts}, f)


class Dump(unittest.IsolatedAsyncioTestCase):
    async def test_parts_without_metadata_are_not_sent(self):
        # e.g. the first generation is still being built: part01 exists,
        # but nothing says the catalog is complete
        with tempfile.TemporaryDirectory() as cache:
            with open(os.path.join(cache, "catalog-part01-new.csv.zip"), "w") as f:
                f.write("half")
            update = fake_update("/dump")
            update.effective_message.reply_document = mock.AsyncMock()
            with mock.patch.multiple(
                bot,
                CACHE_DIR=cache,
                CATALOG_META_PATH=os.path.join(cache, "catalog_meta.json"),
            ):
                await bot.export_cmd(update, None)
        update.effective_message.reply_document.assert_not_awaited()
        self.assertIn("unavailable", update.effective_message.reply_text.await_args[0][0])

    async def test_catalog_replaced_while_sending_is_still_sent_whole(self):
        with tempfile.TemporaryDirectory() as cache:
            names = ["catalog-part01-old.csv.zip", "catalog-part02-old.csv.zip"]
            for name in names:
                with open(os.path.join(cache, name), "w") as f:
                    f.write(name)
            write_meta(cache, names)
            sent = []

            async def reply_document(document, filename, caption):
                sent.append(document.decode())
                for name in os.listdir(cache):  # the daily job cleans up
                    os.remove(os.path.join(cache, name))

            update = fake_update("/dump")
            update.effective_message.reply_document = reply_document
            with mock.patch.multiple(
                bot,
                CACHE_DIR=cache,
                CATALOG_META_PATH=os.path.join(cache, "catalog_meta.json"),
            ):
                await bot.export_cmd(update, None)
        self.assertEqual(sent, names)

    async def test_missing_part_of_the_current_generation_is_announced(self):
        with tempfile.TemporaryDirectory() as cache:
            names = ["catalog-part01-new.csv.zip", "catalog-part02-new.csv.zip"]
            with open(os.path.join(cache, names[0]), "w") as f:
                f.write(names[0])  # part 2 was lost, e.g. to a cache cleanup
            write_meta(cache, names)

            update = fake_update("/dump")
            update.effective_message.reply_document = mock.AsyncMock()
            with mock.patch.multiple(
                bot,
                CACHE_DIR=cache,
                CATALOG_META_PATH=os.path.join(cache, "catalog_meta.json"),
            ):
                await bot.export_cmd(update, None)

        header = update.effective_message.reply_text.await_args_list[0].args[0]
        self.assertIn("incomplete", header)
        self.assertIn("1 of 2", header)
        update.effective_message.reply_document.assert_awaited_once()
        self.assertEqual(
            update.effective_message.reply_document.await_args.kwargs["filename"],
            names[0],
        )


class DumpRetry(unittest.IsolatedAsyncioTestCase):
    async def dump_once(self, error):
        """Send a one-part catalog whose first upload attempt raises `error`."""
        with tempfile.TemporaryDirectory() as cache:
            name = "catalog-part01-old.csv.zip"
            with open(os.path.join(cache, name), "w") as f:
                f.write(name)
            write_meta(cache, [name])
            attempts = []

            async def reply_document(document, filename, caption):
                attempts.append(document.decode())
                if len(attempts) == 1:
                    raise error

            update = fake_update("/dump")
            update.effective_message.reply_document = reply_document
            with mock.patch.multiple(
                bot,
                CACHE_DIR=cache,
                CATALOG_META_PATH=os.path.join(cache, "catalog_meta.json"),
            ), mock.patch.object(bot.asyncio, "sleep", mock.AsyncMock()) as sleep:
                await bot.export_cmd(update, None)
                return name, attempts, sleep

    async def test_network_error_is_retried_with_the_whole_file(self):
        name, attempts, sleep = await self.dump_once(NetworkError("reset"))
        # both attempts read the full file: the retry started from byte 0
        self.assertEqual(attempts, [name, name])
        delays = [call.args[0] for call in sleep.await_args_list]
        self.assertEqual(delays, [bot.SEND_RETRY_DELAY_SECONDS])

    async def test_flood_limit_retry_waits_as_long_as_telegram_answers(self):
        name, attempts, sleep = await self.dump_once(RetryAfter(7))
        self.assertEqual(attempts, [name, name])
        delays = [call.args[0] for call in sleep.await_args_list]
        self.assertEqual(delays, [7])


class Caption(unittest.TestCase):
    def test_longest_caption_fits_telegram_limit(self):
        huge = {"author": "А" * 5000, "title": "Б" * 5000, "ext": "x" * 5000}
        token = i18n.LANG.set("ru")
        try:
            caption = bot.build_safe_caption("найдено (конвертировано в ABCDEFGHIJKL)", huge)
        finally:
            i18n.LANG.reset(token)
        self.assertLessEqual(len(caption), 1024)
        self.assertIn("автор: ААА", caption)  # the labels too in the user's language


class Search(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.inpx = os.path.join(self.dir.name, "lib.inpx")
        patcher = mock.patch.multiple(
            bot,
            INPX_FILES=[self.inpx],
            SEARCH_INDEX_PATH=os.path.join(self.dir.name, "search.db"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_inpx(self, files):
        with zipfile.ZipFile(self.inpx, "w") as zf:
            for name, text in files.items():
                zf.writestr(name, text)

    def test_catalog_without_structure_info(self):
        # Default layout: no FOLDER column, so the container is named
        # after the index file; DEL is field 9.
        self.write_inpx(
            {"fb2-000001-000200.inp": record("Solaris") + record("Solaris gone", deleted="1")}
        )
        matches, _, _ = bot.search_in_inpx_records("solaris")
        self.assertEqual([m["title"] for m in matches], ["Solaris"])
        self.assertEqual(matches[0]["container_relpath"], "fb2-000001-000200.zip")
        self.assertEqual(matches[0]["lang"], "ru")  # field 12 by default

    def test_rating_is_not_taken_for_the_container(self):
        # Default layout ...;LANG;LIBRATE: field 13 is the rating, not a folder.
        rated = "\x04".join(["Lem", "sf", "Solaris", "", "", "100", "1", "100", "0",
                              "fb2", "2020-01-01", "ru", "4", ""]) + "\r\n"
        self.write_inpx({"f.fb2-000001-000200.inp": rated})
        matches, _, _ = bot.search_in_inpx_records("solaris")
        self.assertEqual(matches[0]["container_relpath"], "f.fb2-000001-000200.zip")

    def test_folder_column_from_structure_info_wins(self):
        self.write_inpx(
            {
                "structure.info": "AUTHOR;GENRE;TITLE;SERIES;SERNO;FILE;SIZE;LIBID;DEL;EXT;DATE;INSNO;FOLDER;LANG;",
                "a.inp": record("Solaris", folder="arch.zip"),
            }
        )
        matches, _, _ = bot.search_in_inpx_records("solaris")
        self.assertEqual(matches[0]["container_relpath"], "arch.zip")
        self.assertEqual(matches[0]["lang"], "ru")  # field 14 per structure.info

    def test_and_and_not_filters(self):
        self.write_inpx(
            {
                "a.inp": record("Solaris One")
                + record("Solaris Two")
                + record("Eden One")
                + record("Solaris epub")
            }
        )
        # AND: every word must be present
        matches, _, _ = bot.search_in_inpx_records("solaris one")
        self.assertEqual([m["title"] for m in matches], ["Solaris One"])

        # NOT: '-epub' drops records containing the word
        matches, _, _ = bot.search_in_inpx_records("solaris -epub")
        self.assertEqual([m["title"] for m in matches], ["Solaris One", "Solaris Two"])

    def test_truncated_flag_only_when_more_matches_exist(self):
        self.write_inpx(
            {"a.inp": record("Solaris One") + record("Solaris Two") + record("Eden")}
        )
        matches, truncated, _ = bot.search_in_inpx_records("solaris", 2)
        self.assertEqual([m["title"] for m in matches], ["Solaris One", "Solaris Two"])
        self.assertFalse(truncated)  # exactly max_collect: the list is complete

        matches, truncated, _ = bot.search_in_inpx_records("lem", 2)
        self.assertEqual(len(matches), 2)
        self.assertTrue(truncated)  # a third record exists past the limit

    def test_catalog_missing_at_scan_time_is_reported_as_failed(self):
        # It was present at check_inpx's availability check, gone by the
        # scan: the results are incomplete and must not look complete.
        matches, truncated, failed = bot.search_in_inpx_records("lem")
        self.assertEqual((matches, truncated, failed), ([], False, ["lib.inpx"]))

    def test_catalog_that_breaks_mid_scan_is_reported(self):
        self.write_inpx({"a.inp": record("Solaris One"), "b.inp": record("Solaris Two")})
        real_open = zipfile.ZipFile.open

        def broken_b(zf, name, *args, **kwargs):
            if getattr(name, "filename", name) == "b.inp":
                raise zipfile.BadZipFile("overwritten in place")
            return real_open(zf, name, *args, **kwargs)

        with mock.patch.object(zipfile.ZipFile, "open", broken_b):
            matches, truncated, failed = bot.search_in_inpx_records("solaris")
        self.assertEqual([m["title"] for m in matches], ["Solaris One"])
        self.assertFalse(truncated)
        self.assertEqual(failed, ["lib.inpx"])


class IndexedSearch(Search):
    """Every Search test again, answered from the index: the scan must not run."""

    def write_inpx(self, files):
        super().write_inpx(files)
        self.build_index()
        scan_forbidden = mock.patch.object(
            bot.inpx_common, "iter_inpx_lines", side_effect=AssertionError("scanned")
        )
        scan_forbidden.start()
        self.addCleanup(scan_forbidden.stop)

    def build_index(self):
        add_book_files(self.inpx)
        bot.search_index.build(
            bot.SEARCH_INDEX_PATH,
            bot.INPX_FILES,
            bot.inpx_common.get_inpx_signatures(bot.INPX_FILES),
        )

    def test_catalog_without_structure_info(self):
        # The index also has books taken off the site (deleted, no undeleted
        # twin), marked; replaced versions (a twin exists) stay out.
        self.write_inpx({"fb2-000001-000200.inp": record("Solaris") + record("Solaris", deleted="1")
                         + record("Solaris gone", deleted="1")})
        matches, _, _ = bot.search_in_inpx_records("solaris")
        self.assertEqual([(m["title"], m["withdrawn"]) for m in matches],
                         [("Solaris", False), ("Solaris gone", True)])
        self.assertEqual(matches[0]["container_relpath"], "fb2-000001-000200.zip")
        self.assertEqual(matches[0]["lang"], "ru")

    def test_catalog_that_breaks_mid_scan_is_reported(self):
        # The index never opens the catalog, so a broken read cannot cut it short.
        self.write_inpx({"a.inp": record("Solaris One"), "b.inp": record("Solaris Two")})
        matches, truncated, failed = bot.search_in_inpx_records("solaris")
        self.assertEqual([m["title"] for m in matches], ["Solaris One", "Solaris Two"])
        self.assertEqual((truncated, failed), (False, []))

    def test_short_words_are_checked_on_the_indexed_candidates(self):
        self.write_inpx({"a.inp": record("Solaris One") + record("Solaris Two")})
        matches, _, _ = bot.search_in_inpx_records("solaris on")
        self.assertEqual([m["title"] for m in matches], ["Solaris One"])

    def test_quotes_and_query_syntax_are_searched_literally(self):
        self.write_inpx({"a.inp": record('Say "Hi" AND NOT bye*')})
        for query in ('"hi"', "and", "bye*", '"hi" -"nope"'):
            matches, _, _ = bot.search_in_inpx_records(query)
            self.assertEqual(len(matches), 1, query)


class OnlyBooksOnDiskAreIndexed(unittest.TestCase):
    def test_records_whose_book_cannot_be_sent_are_left_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            inpx = os.path.join(tmp, "lib.inpx")
            with zipfile.ZipFile(inpx, "w") as zf:  # no structure.info: container = index name
                for name, title in [("ok", "Present"), ("nested", "In a folder"),
                                    ("gone", "No archive"), ("other", "Not in archive"),
                                    ("broken", "Broken archive")]:
                    zf.writestr(f"{name}.inp", record(title))
            for name, member in [("ok", "100.fb2"), ("nested", "dir/100.fb2"), ("other", "999.fb2")]:
                with zipfile.ZipFile(os.path.join(tmp, f"{name}.zip"), "w") as zf:
                    zf.writestr(member, "book")
            with open(os.path.join(tmp, "broken.zip"), "wb") as f:
                f.write(b"PK\x03\x04 truncated download")
            index = os.path.join(tmp, "search.db")
            with self.assertLogs("search_index", "WARNING") as logs:
                bot.search_index.build(index, [inpx], inpx_common.get_inpx_signatures([inpx]))
            found, _ = bot.search_index.search(index, [inpx], ["lem"], [], 100)
        self.assertEqual(sorted(m["title"] for m in found), ["In a folder", "Present"])
        self.assertTrue(any("gone.zip" in line and "missing" in line for line in logs.output))
        self.assertTrue(any("broken.zip" in line and "not a readable zip" in line for line in logs.output))


class OneRecordPerFile(unittest.TestCase):
    def build_and_search(self, flibusta_has_files):
        with tempfile.TemporaryDirectory() as tmp:
            catalogs = []
            for name, records in [
                ("flibusta", record("Solaris") + record("Eden")),
                # the same two files, plus Eden in a different version (another size)
                ("librusec", record("Solaris") + record("Eden")
                 + record("Eden").replace("\x04100\x041\x04", "\x04101\x042\x04", 1)),
            ]:
                os.makedirs(os.path.join(tmp, name))
                inpx = os.path.join(tmp, name, "lib.inpx")
                with zipfile.ZipFile(inpx, "w") as zf:
                    zf.writestr("a.inp", records)
                if name == "librusec" or flibusta_has_files:
                    add_book_files(inpx)
                catalogs.append(inpx)
            index = os.path.join(tmp, "search.db")
            bot.search_index.build(index, catalogs, inpx_common.get_inpx_signatures(catalogs))
            found, _ = bot.search_index.search(index, catalogs, ["lem"], [], 100)
        return sorted((m["title"], os.path.basename(os.path.dirname(m["inpx_path"])),
                       m["fields"][6]) for m in found)

    def test_the_first_catalogs_copy_is_kept(self):
        self.assertEqual(self.build_and_search(flibusta_has_files=True), [
            ("Eden", "flibusta", "1"), ("Eden", "librusec", "2"),  # other version stays
            ("Solaris", "flibusta", "1")])

    def test_a_copy_without_its_file_never_hides_one_with_it(self):
        self.assertEqual(self.build_and_search(flibusta_has_files=False), [
            ("Eden", "librusec", "1"), ("Eden", "librusec", "2"), ("Solaris", "librusec", "1")])


class BooksTakenOffTheSite(unittest.TestCase):
    def test_replaced_in_any_catalog_stays_hidden_withdrawn_is_marked(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalogs = []
            for name, records in [
                ("flibusta", record("Eden", deleted="1") + record("Fiasco", deleted="1")
                 # FILE 999 instead of 100: a book file the archive does not hold
                 + record("Gone", deleted="1").replace("\x04100\x041\x04", "\x04999\x041\x04", 1)),
                ("librusec", record(" EDEN ")),  # the same book, undeleted, elsewhere
            ]:
                os.makedirs(os.path.join(tmp, name))
                inpx = os.path.join(tmp, name, "lib.inpx")
                with zipfile.ZipFile(inpx, "w") as zf:
                    zf.writestr("a.inp", records)
                add_book_files(inpx)
                catalogs.append(inpx)
            with zipfile.ZipFile(os.path.join(tmp, "flibusta", "a.zip"), "w") as zf:
                zf.writestr("100.fb2", "Eden's and Fiasco's file; none for Gone's 999.fb2")
            index = os.path.join(tmp, "search.db")
            bot.search_index.build(index, catalogs, inpx_common.get_inpx_signatures(catalogs))
            found, _ = bot.search_index.search(index, catalogs, ["lem"], [], 100)
        self.assertEqual(sorted((m["title"].strip(), m["withdrawn"]) for m in found),
                         [("EDEN", False), ("Fiasco", True)])

    def test_a_twin_without_its_file_replaces_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalogs = []
            for name, records in [("flibusta", record("Eden", deleted="1")),
                                  ("librusec", record("Eden"))]:
                os.makedirs(os.path.join(tmp, name))
                inpx = os.path.join(tmp, name, "lib.inpx")
                with zipfile.ZipFile(inpx, "w") as zf:
                    zf.writestr("a.inp", records)
                catalogs.append(inpx)
            add_book_files(catalogs[0])  # only the deleted copy's archive is here
            index = os.path.join(tmp, "search.db")
            bot.search_index.build(index, catalogs, inpx_common.get_inpx_signatures(catalogs))
            found, _ = bot.search_index.search(index, catalogs, ["lem"], [], 100)
        self.assertEqual([(m["title"], m["withdrawn"]) for m in found], [("Eden", True)])

    async def _list_lines(self, matches):
        message = SimpleNamespace(reply_text=mock.AsyncMock())
        with mock.patch.multiple(bot, BOT_USERNAME="testbot", SEARCH_RESULTS_MESSAGE_DELAY_SECONDS=0):
            await bot.send_matches_list(message, matches, False, "aaaaaaaa", header_prefix="M")
        return message.reply_text.await_args.args[0].splitlines()[1:]

    def test_marked_in_lists_and_sorted_after_the_other_editions(self):
        book = {"author": "Лем", "title": "Солярис", "ext": "fb2", "lang": "ru",
                "container_relpath": "a.zip", "inpx_path": "/l/a.inpx"}
        matches = bot.dedupe_and_sort_matches([
            dict(book, lib_id="1", withdrawn=True), dict(book, lib_id="2", withdrawn=False)])
        self.assertEqual([m["lib_id"] for m in matches], ["2", "1"])
        lines = asyncio.run(self._list_lines(matches))
        self.assertRegex(lines[0], r"\[ru <a href=.*>fb2</a>\]$")
        self.assertRegex(lines[1], r"\[ru <a href=.*>fb2</a> · withdrawn\]$")


class IndexFallback(unittest.TestCase):
    """When the index cannot answer, the scan does, with the same results."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.inpx = os.path.join(self.dir.name, "lib.inpx")
        self.index = os.path.join(self.dir.name, "search.db")
        patcher = mock.patch.multiple(
            bot, INPX_FILES=[self.inpx], SEARCH_INDEX_PATH=self.index
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.write_inpx(record("Solaris"))
        add_book_files(self.inpx)
        bot.search_index.build(
            self.index, [self.inpx], bot.inpx_common.get_inpx_signatures([self.inpx])
        )

    def write_inpx(self, text):
        with zipfile.ZipFile(self.inpx, "w") as zf:
            zf.writestr("a.inp", text)

    def titles(self, query):
        return [m["title"] for m in bot.search_in_inpx_records(query)[0]]

    def test_changed_catalog_is_answered_by_the_old_index_until_the_rebuild(self):
        self.write_inpx(record("Solaris") + record("Solaris Two"))
        os.utime(self.inpx, (1, 1))  # a new mtime even on coarse clocks
        with mock.patch.object(bot.inpx_common, "iter_inpx_lines", side_effect=AssertionError):
            self.assertEqual(self.titles("solaris"), ["Solaris"])

    def test_another_catalog_list(self):
        other = os.path.join(self.dir.name, "other", "lib.inpx")
        os.makedirs(os.path.dirname(other))
        with zipfile.ZipFile(other, "w") as zf:
            zf.writestr("a.inp", record("Solaris Two"))
        with mock.patch.object(bot, "INPX_FILES", [self.inpx, other]):
            self.assertEqual(self.titles("solaris"), ["Solaris", "Solaris Two"])

    def test_only_words_too_short_to_look_up(self):
        with mock.patch.object(bot.search_index, "_connect_ro", side_effect=AssertionError):
            self.assertEqual(self.titles("so"), ["Solaris"])

    def test_damaged_index_file(self):
        with open(self.index, "wb") as f:
            f.write(b"not a database")
        self.assertEqual(self.titles("solaris"), ["Solaris"])

    def test_missing_catalog_is_left_out_and_reported_by_the_index(self):
        other = os.path.join(self.dir.name, "other", "lib2.inpx")
        os.makedirs(os.path.dirname(other))
        with zipfile.ZipFile(other, "w") as zf:
            zf.writestr("a.inp", record("Solaris Two"))
        add_book_files(other)
        catalogs = [self.inpx, other]
        bot.search_index.build(self.index, catalogs, bot.inpx_common.get_inpx_signatures(catalogs))
        os.remove(self.inpx)
        with mock.patch.object(bot, "INPX_FILES", catalogs), \
                mock.patch.object(bot.inpx_common, "iter_inpx_lines", side_effect=AssertionError):
            matches, truncated, failed = bot.search_in_inpx_records("solaris")
        self.assertEqual(([m["title"] for m in matches], truncated, failed),
                         (["Solaris Two"], False, ["lib.inpx"]))


class PartialSearchWarning(unittest.IsolatedAsyncioTestCase):
    async def test_failed_catalog_is_announced_with_the_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            update = fake_update("lem")
            with mock.patch.object(
                bot, "INPX_FILES", [_tiny_inpx(os.path.join(tmp, "lib.inpx"))]
            ), mock.patch.object(
                bot, "search_in_inpx_records", return_value=([], False, ["lib.inpx"])
            ):
                await bot.check_inpx(update, SimpleNamespace(args=None))
        replies = [c.args[0] for c in update.effective_message.reply_text.await_args_list]
        self.assertTrue(any("incomplete" in r and "lib.inpx" in r for r in replies))
        self.assertEqual(replies[-1], "not found")

    async def test_catalog_missing_upfront_is_not_warned_about_twice(self):
        # The availability check already named it; the mid-scan warning
        # is for catalogs that vanish or break during the search itself.
        with tempfile.TemporaryDirectory() as tmp:
            update = fake_update("lem")
            with mock.patch.object(
                bot, "INPX_FILES", [_tiny_inpx(os.path.join(tmp, "lib.inpx")),
                                    "/nonexistent/other.inpx"]
            ), mock.patch.object(
                bot, "search_in_inpx_records", return_value=([], False, ["other.inpx"])
            ):
                await bot.check_inpx(update, SimpleNamespace(args=None))
        replies = [c.args[0] for c in update.effective_message.reply_text.await_args_list]
        self.assertTrue(any("unavailable" in r for r in replies))
        self.assertFalse(any("incomplete" in r for r in replies))


class ShowAllFlag(unittest.IsolatedAsyncioTestCase):
    async def test_flag_anywhere_is_stripped_from_the_query(self):
        # Only as the last word, "--all" used to become a NOT-token of
        # the search itself.
        with tempfile.TemporaryDirectory() as tmp:
            update = fake_update("/find --all lem")
            with mock.patch.object(
                bot, "INPX_FILES", [_tiny_inpx(os.path.join(tmp, "lib.inpx"))]
            ), mock.patch.object(
                bot, "search_in_inpx_records", return_value=([], False, [])
            ) as search:
                await bot.check_inpx(update, SimpleNamespace(args=["--all", "lem"]))
        search.assert_called_once_with("lem", bot.MAX_MATCH_COLLECT, scan=False)


class ScanNeedsConsent(unittest.IsolatedAsyncioTestCase):
    """A search the index cannot answer is only scanned when the user says so."""

    def setUp(self):
        for patcher in (
            mock.patch.object(bot, "ALLOWED_USER_IDS", {1}),
            mock.patch.dict(bot.PENDING_SCAN, clear=True),
            mock.patch.dict(bot.MATCH_CACHE, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(
            bot, "INPX_FILES", [_tiny_inpx(os.path.join(self.tmp.name, "lib.inpx"))]
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def offer(self, query):
        """Send `query`; return the buttons' callback data and the warning."""
        update = fake_update(query)
        with mock.patch.object(bot, "search_in_inpx_records", return_value=None) as search:
            await bot.check_inpx(update, SimpleNamespace(args=None))
        self.assertEqual(search.call_args.kwargs, {"scan": False})
        reply = update.effective_message.reply_text.await_args
        buttons = reply[1]["reply_markup"].inline_keyboard[0]
        return [b.callback_data for b in buttons], reply[0][0]

    async def test_short_words_are_explained_and_scanned_on_request(self):
        (go, _), warning = await self.offer("ли -fb2")
        self.assertIn("shorter than 3 letters", warning)
        with mock.patch.object(
            bot, "search_in_inpx_records", return_value=([], False, [])
        ) as search:
            await bot.scan_callback(fake_callback(go), None)
            await bot.scan_callback(fake_callback(go), None)  # used up
        search.assert_called_once_with("ли -fb2", bot.MAX_MATCH_COLLECT, scan=True)

    async def test_missing_index_is_explained_and_cancel_scans_nothing(self):
        (_, cancel), warning = await self.offer("solaris")
        self.assertIn("index is not ready", warning)
        update = fake_callback(cancel)
        with mock.patch.object(bot, "search_in_inpx_records", side_effect=AssertionError):
            await bot.scan_callback(update, None)
        self.assertEqual(update.effective_message.reply_text.await_args[0][0], "Search cancelled.")

    async def test_button_of_an_older_search_scans_nothing(self):
        (go, _), _ = await self.offer("solaris")
        await self.offer("lem")
        update = fake_callback(go)
        with mock.patch.object(bot, "search_in_inpx_records", side_effect=AssertionError):
            await bot.scan_callback(update, None)
        self.assertIn("out of date", update.effective_message.reply_text.await_args[0][0])


class CutSearchCount(unittest.IsolatedAsyncioTestCase):
    async def test_count_of_a_cut_search_is_not_shown_as_exact(self):
        self.addCleanup(bot.MATCH_CACHE.clear)
        many = [{"title": f"t{i}", "container_relpath": "a.zip", "lib_id": str(i)}
                for i in range(bot.CHECK_CONFIRM_THRESHOLD + 1)]
        with tempfile.TemporaryDirectory() as tmp:
            for truncated, shown in ((True, f"Found {len(many)}+ "), (False, f"Found {len(many)} ")):
                update = fake_update("lem")
                with mock.patch.object(
                    bot, "INPX_FILES", [_tiny_inpx(os.path.join(tmp, "lib.inpx"))]
                ), mock.patch.object(
                    bot, "search_in_inpx_records", return_value=(many, truncated, [])
                ):
                    await bot.check_inpx(update, SimpleNamespace(args=None))
                self.assertIn(shown, update.effective_message.reply_text.await_args[0][0])


class TooBig(unittest.IsolatedAsyncioTestCase):
    async def test_oversized_original_is_refused_with_size_message(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"ext": "pdf"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)
        update = fake_update("/get 1")
        with mock.patch.object(
            bot,
            "extract_book_for_match",
            side_effect=bot.BookTooBigError(80 * 1024 * 1024),
        ):
            await bot.pickfmt(update, SimpleNamespace(args=["1"]))
        self.assertIn("80.00 MB", update.effective_message.reply_text.await_args[0][0])


class ConvertTooBig(unittest.IsolatedAsyncioTestCase):
    async def test_oversized_source_is_refused_before_the_conversion(self):
        bot.MATCH_CACHE[(1, 1)] = (
            [{"ext": "pdf", "inner_book_name": "100.pdf"}],
            False,
            "aaaaaaaa",
        )
        self.addCleanup(bot.MATCH_CACHE.clear)
        update = fake_update("/get 1 epub")
        with mock.patch.object(
            bot,
            "extract_book_for_match",
            side_effect=bot.BookTooBigError(80 * 1024 * 1024),
        ):
            await bot.pickfmt(update, SimpleNamespace(args=["1", "epub"]))
        self.assertIn("80.00 MB", update.effective_message.reply_text.await_args[0][0])


class SendOriginalBook(unittest.IsolatedAsyncioTestCase):
    async def test_book_is_uploaded_as_bytes_read_off_the_event_loop(self):
        bot.MATCH_CACHE[(1, 1)] = (
            [{"ext": "fb2", "inner_book_name": "100.fb2"}],
            False,
            "aaaaaaaa",
        )
        self.addCleanup(bot.MATCH_CACHE.clear)
        with tempfile.TemporaryDirectory() as tmp:
            book = os.path.join(tmp, "100.fb2")
            with open(book, "wb") as f:
                f.write(b"hello book!")
            sent = {}

            async def reply_document(document, filename, caption):
                sent["document"], sent["filename"] = document, filename

            update = fake_update("/get 1")
            update.effective_message.reply_document = reply_document
            with mock.patch.object(
                bot, "extract_book_for_match", return_value=(book, "100.fb2")
            ):
                await bot.pickfmt(update, SimpleNamespace(args=["1"]))

        # bytes, not a file object: PTB would read the latter on the
        # event loop, freezing every user for the whole disk read
        self.assertEqual(sent["document"], b"hello book!")
        self.assertEqual(sent["filename"], "100.fb2")

    async def test_network_error_is_retried_and_the_temp_file_removed(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"ext": "fb2"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)
        with tempfile.TemporaryDirectory() as tmp:
            book = os.path.join(tmp, "100.fb2")
            with open(book, "wb") as f:
                f.write(b"hello book!")
            update = fake_update("/get 1")
            update.effective_message.reply_document = mock.AsyncMock(
                side_effect=[NetworkError("blip"), None]
            )
            with mock.patch.object(
                bot, "extract_book_for_match", return_value=(book, "100.fb2")
            ), mock.patch.object(bot, "SEND_RETRY_DELAY_SECONDS", 0):
                await bot.pickfmt(update, SimpleNamespace(args=["1"]))
            self.assertFalse(os.path.exists(book))
        self.assertEqual(update.effective_message.reply_document.await_count, 2)
        # The only chat text is the fetch status (removed afterwards): the
        # retried send needs no error message.
        reply = update.effective_message.reply_text
        self.assertEqual(reply.await_count, 1)
        self.assertTrue(reply.await_args[0][0].startswith("Fetching book 1"))
        reply.return_value.delete.assert_awaited()


class GetProgress(unittest.IsolatedAsyncioTestCase):
    """A /get of a big book is silent for minutes; the status message must
    say what is happening and stay visibly alive until the book arrives."""

    def cache_one(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"ext": "fb2"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)

    async def test_status_follows_the_book_and_shows_elapsed_seconds(self):
        self.cache_one()
        with tempfile.TemporaryDirectory() as tmp:
            book = os.path.join(tmp, "100.fb2")
            with open(book, "wb") as f:
                f.write(b"x" * 1024)

            async def slow_send(message, f, size, filename, caption):
                await asyncio.sleep(0.2)  # long enough for ticker ticks

            update = fake_update("/get 1")
            status = update.effective_message.reply_text.return_value
            with mock.patch.object(bot, "extract_book_for_match",
                                   return_value=(book, "100.fb2")), \
                    mock.patch.object(bot, "_send_open_file", slow_send), \
                    mock.patch.object(bot, "SEND_PROGRESS_SECONDS", 0.05):
                await bot.pickfmt(update, SimpleNamespace(args=["1"]))

            self.assertTrue(
                update.effective_message.reply_text.await_args_list[0][0][0]
                .startswith("Fetching book 1"))
            edits = [c.args[0] for c in status.edit_text.await_args_list]
            self.assertTrue(edits and edits[0].startswith("Sending ("), edits)
            self.assertRegex(edits[-1], r"^Sending \(.*\)… \d+ s$")
            self.assertGreater(len(edits), 1)  # the elapsed ticker kept it alive
            status.delete.assert_awaited()
            self.assertFalse(os.path.exists(book))  # the temp file is still cleaned up

    async def test_conversion_status_names_the_format_and_is_removed_on_failure(self):
        self.cache_one()
        update = fake_update("/get 1 epub")
        status = update.effective_message.reply_text.return_value
        with mock.patch.object(bot, "extract_and_convert_to_format",
                               return_value=(None, None)):
            await bot.pickfmt(update, SimpleNamespace(args=["1", "epub"]))
        self.assertTrue(
            update.effective_message.reply_text.await_args_list[0][0][0]
            .startswith("Converting to EPUB"))
        self.assertIn("converted to EPUB",
                      update.effective_message.reply_text.await_args[0][0])
        status.delete.assert_awaited()


class Access(unittest.IsolatedAsyncioTestCase):
    async def press_show_all(self, allowed_ids, button_id="aaaaaaaa", edit=None):
        query = SimpleNamespace(
            from_user=SimpleNamespace(id=1),
            data=f"next:{button_id}:0",  # the "show all" button
            message=SimpleNamespace(reply_text=mock.AsyncMock()),
            answer=mock.AsyncMock(),
            edit_message_reply_markup=edit or mock.AsyncMock(),
        )
        update = SimpleNamespace(
            callback_query=query,
            effective_chat=SimpleNamespace(id=1),
            effective_user=SimpleNamespace(id=1),
        )
        with mock.patch.object(bot, "ALLOWED_USER_IDS", allowed_ids), mock.patch.object(
            bot, "send_matches_list", mock.AsyncMock()
        ) as send:
            await bot.next_results_callback(update, None)
        return send, query

    async def test_only_allowed_users_can_press_show_all(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"title": "x"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)

        send, query = await self.press_show_all({2})  # user 1 is an outsider
        send.assert_not_awaited()
        query.message.reply_text.assert_not_awaited()

        send, _ = await self.press_show_all({1})
        send.assert_awaited_once()

    async def test_second_tap_on_show_all_sends_nothing(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"title": "x"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)

        send, query = await self.press_show_all({1})
        send.assert_awaited_once()
        query.edit_message_reply_markup.assert_awaited_once_with(reply_markup=None)

        # The racing second tap: the first one already removed the button.
        gone = mock.AsyncMock(side_effect=bot.BadRequest("Message is not modified"))
        send, _ = await self.press_show_all({1}, edit=gone)
        send.assert_not_awaited()

    async def test_button_from_older_search_is_refused(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"title": "new search"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)

        # The button still carries the id of the search it was made for;
        # it must not list the results of a newer search.
        send, query = await self.press_show_all({1}, button_id="bbbbbbbb")
        send.assert_not_awaited()
        self.assertIn(
            "Search results are unavailable",
            query.message.reply_text.await_args[0][0],
        )


class Extract(unittest.TestCase):
    BOOK = b"hello book!"  # 11 bytes

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        lib = os.path.join(self.dir.name, "lib")
        self.tmp = os.path.join(self.dir.name, "tmp")
        os.makedirs(lib)
        os.makedirs(self.tmp)
        with zipfile.ZipFile(os.path.join(lib, "arch.zip"), "w") as zf:
            zf.writestr("100.fb2", self.BOOK)
        self.match = {
            "inpx_path": os.path.join(lib, "lib.inpx"),
            "container_relpath": "arch.zip",
            "inner_book_name": "100.fb2",
            "index_inner_name": "a.inp",
        }
        patcher = mock.patch.object(tempfile, "tempdir", self.tmp)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_book_comes_out_intact(self):
        self.assertEqual(bot.get_book_size_for_match(self.match), len(self.BOOK))
        path, name = bot.extract_book_for_match(self.match)
        self.assertEqual(name, "100.fb2")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), self.BOOK)

    def test_the_extraction_cap_follows_the_callers_limit(self):
        # A book between the 200 MB default cap and the send limit (700 MB
        # with a local Bot API server) must extract, not fail with a
        # misleading "extract failed"; without a limit the (here tiny,
        # patched) default cap still refuses, and leaves no temp file.
        with mock.patch.object(bot.inpx_common, "MAX_EXTRACT_BYTES", 5):
            path, name = bot.extract_book_for_match(self.match, max_bytes=100)
            self.assertEqual(name, "100.fb2")
            with open(path, "rb") as f:
                self.assertEqual(f.read(), self.BOOK)
            os.remove(path)
            with self.assertLogs(bot.logger, "WARNING"):
                self.assertEqual(bot.extract_book_for_match(self.match), (None, None))
        self.assertEqual(os.listdir(self.tmp), [])

    def test_book_over_the_limit_is_refused_without_temp_file(self):
        with self.assertRaises(bot.BookTooBigError) as cm:
            bot.extract_book_for_match(self.match, max_bytes=len(self.BOOK) - 1)
        self.assertEqual(cm.exception.size, len(self.BOOK))
        self.assertEqual(os.listdir(self.tmp), [])


class Exfiltration(unittest.TestCase):
    """The report's attack, through the whole /get chain (record ->
    container resolution -> open -> extract): a malicious record must not
    read an ordinary file (bot.conf) of the catalog directory or its
    entire parent, whatever container shape or EXT it claims."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        # <tmp>/library/lib/evil.inpx; the parent <tmp>/library is mixed-use
        self.parent = os.path.join(self.dir.name, "library")
        self.lib = os.path.join(self.parent, "lib")
        mixed = os.path.join(self.parent, "mixed")
        for d in (self.lib, mixed):
            os.makedirs(d)
        self.secret = b"token = 1:SECRETTOKEN"
        for d in (self.parent, self.lib, mixed):
            with open(os.path.join(d, "bot.conf"), "wb") as f:
                f.write(self.secret)

    def match_of(self, folder, fname, ext):
        """The record the search would hand /get, parsed like one, or None
        when the record is refused at parse (a non-book EXT)."""
        inpx = os.path.join(self.lib, "evil.inpx")
        with zipfile.ZipFile(inpx, "w") as zf:
            zf.writestr(
                "structure.info",
                "AUTHOR;GENRE;TITLE;SERIES;SERNO;FILE;SIZE;LIBID;DEL;EXT;"
                "DATE;INSNO;FOLDER;LANG",
            )
            zf.writestr("i.inp", "\x04".join(
                ["A", "g", "T", "", "", fname, "1", "1", "0", ext,
                 "2026", "", folder, "ru"]) + "\r\n")
        _, folder_index, _ = inpx_common.catalog_layout(inpx)
        for inner, line in inpx_common.iter_inpx_lines(inpx):
            rec = inpx_common.parse_inpx_record(line, folder_index, inner)
            if rec:
                return {**rec, "inpx_path": inpx, "index_inner_name": inner}
        return None

    def test_an_ordinary_file_is_never_the_book_nor_the_container(self):
        # A non-book EXT does not name a book at all: the record is
        # refused at parse, before any container is even resolved.
        for folder in ("mixed", "lib", "mixed/bot.conf", "backup.zip"):
            with self.subTest(folder=folder):
                self.assertIsNone(self.match_of(folder, "bot", "conf"))
        # A book extension the record claims for a non-book file parses,
        # but no container shape makes it extractable.
        for folder in ("mixed", "lib", "mixed/bot.conf"):
            with self.subTest(folder=folder):
                match = self.match_of(folder, "bot.conf", "fb2")
                self.assertEqual(bot.extract_book_for_match(match), (None, None))

    def test_a_zip_of_the_parent_holding_bot_conf_is_not_a_container(self):
        # The favorable layout of the report: the operator's own archive
        # in the parent, with bot.conf inside it. Whatever member name the
        # record claims, the member is not a book of this library.
        with zipfile.ZipFile(os.path.join(self.parent, "backup.zip"), "w") as zf:
            zf.writestr("bot.conf", self.secret.decode())
            zf.writestr("sub/keep.conf", self.secret.decode())
        # non-book EXT: refused at parse
        self.assertIsNone(self.match_of("backup.zip", "bot", "conf"))
        self.assertIsNone(self.match_of("backup.zip", "sub/keep", "conf"))
        # book EXT claimed for the member: parses, but the member the
        # record would have to match does not carry it
        for fname in ("bot.conf", "sub/keep.conf"):
            with self.subTest(fname=fname):
                match = self.match_of("backup.zip", fname, "fb2")
                self.assertEqual(bot.extract_book_for_match(match), (None, None))

    def test_a_book_of_a_container_in_the_parent_still_extracts(self):
        with zipfile.ZipFile(os.path.join(self.parent, "arch.zip"), "w") as zf:
            zf.writestr("100.fb2", b"book")
        path, name = bot.extract_book_for_match(
            self.match_of("arch.zip", "100", "fb2"))
        self.assertEqual(name, "100.fb2")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"book")
        os.remove(path)


class Convert(unittest.TestCase):
    """extract_and_convert_to_format: subprocess call and temp cleanup."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        lib = os.path.join(self.dir.name, "lib")
        self.tmp = os.path.join(self.dir.name, "tmp")
        os.makedirs(lib)
        os.makedirs(self.tmp)
        with zipfile.ZipFile(os.path.join(lib, "arch.zip"), "w") as zf:
            zf.writestr("100.fb2", b"hello book!")
        self.match = {
            "inpx_path": os.path.join(lib, "lib.inpx"),
            "container_relpath": "arch.zip",
            "inner_book_name": "100.fb2",
            "index_inner_name": "a.inp",
        }
        patcher = mock.patch.object(tempfile, "tempdir", self.tmp)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake_calibre(self, script):
        """Put a shell script named ebook-convert first on PATH."""
        bindir = os.path.join(self.dir.name, "bin")
        os.makedirs(bindir, exist_ok=True)
        path = os.path.join(bindir, "ebook-convert")
        with open(path, "w") as f:
            f.write("#!/bin/sh\n" + script + "\n")
        os.chmod(path, 0o755)
        patcher = mock.patch.dict(os.environ, {"PATH": bindir + os.pathsep + os.environ["PATH"]})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_success_returns_converted_file_and_cleans_the_original(self):
        self.fake_calibre('cp "$1" "$2"')
        out_path, out_name = bot.extract_and_convert_to_format(self.match, "epub")
        self.assertEqual(out_name, "100.epub")
        with open(out_path, "rb") as f:
            self.assertEqual(f.read(), b"hello book!")
        # the extracted original is gone; only the converted file is left
        self.assertEqual(os.listdir(self.tmp), [os.path.basename(out_path)])

    def test_failures_leave_no_temp_files(self):
        cases = [
            ("ebook-convert refuses", "exit 1"),
            ("ebook-convert times out", "sleep 5"),
        ]
        for label, script in cases:
            with self.subTest(case=label):
                self.fake_calibre(script)
                with mock.patch.object(bot, "EBOOK_CONVERT_TIMEOUT_SECONDS", 0.3):
                    self.assertEqual(
                        bot.extract_and_convert_to_format(self.match, "epub"),
                        (None, None),
                    )
                self.assertEqual(os.listdir(self.tmp), [])
        with self.subTest(case="calibre not installed"):
            with mock.patch.dict(os.environ, {"PATH": self.dir.name}):
                self.assertEqual(
                    bot.extract_and_convert_to_format(self.match, "epub"),
                    (None, None),
                )
            self.assertEqual(os.listdir(self.tmp), [])

    def test_timeout_also_kills_calibre_worker_processes(self):
        pidfile = os.path.join(self.dir.name, "worker.pid")
        # a worker that outlives ebook-convert unless its group is killed
        self.fake_calibre(f'sleep 30 & echo $! > "{pidfile}"; wait')
        with mock.patch.object(bot, "EBOOK_CONVERT_TIMEOUT_SECONDS", 0.5):
            self.assertEqual(
                bot.extract_and_convert_to_format(self.match, "epub"), (None, None)
            )
        with open(pidfile) as f:
            pid = int(f.read())
        for _ in range(50):  # reaped by init, or at least a zombie
            try:
                with open(f"/proc/{pid}/stat") as f:
                    if f.read().split(") ")[1][0] == "Z":
                        break
            except (FileNotFoundError, ProcessLookupError):  # gone mid-read
                break
            time.sleep(0.05)
        else:
            os.kill(pid, 9)
            self.fail("calibre worker survived the timeout")

    def test_unsafe_source_format_is_never_converted(self):
        for name in ("100.recipe", "100.html", "100"):
            with self.subTest(name=name), mock.patch.object(
                bot, "extract_book_for_match", side_effect=AssertionError
            ):
                self.assertEqual(
                    bot.extract_and_convert_to_format(
                        {**self.match, "inner_book_name": name}, "epub"
                    ),
                    (None, None),
                )

    def test_invalid_format_is_refused_before_extraction(self):
        with mock.patch.object(bot, "extract_book_for_match", side_effect=AssertionError):
            # doc and html: calibre has no writer for them; oeb: a folder.
            for fmt in ("../evil", "doc", "html", "oeb"):
                self.assertEqual(
                    bot.extract_and_convert_to_format(self.match, fmt), (None, None), fmt
                )


class ResultList(unittest.IsolatedAsyncioTestCase):
    async def test_every_message_fits_and_no_result_is_lost(self):
        nasty = "<&'\">"  # each character grows when HTML-escaped
        matches = [
            {"author": nasty * 5, "title": nasty * (1 + i % 40), "ext": "fb2"}
            for i in range(199)
        ]
        matches.append({"author": "A", "title": "'" * 9000, "ext": "fb2"})
        message = SimpleNamespace(reply_text=mock.AsyncMock())

        with mock.patch.multiple(
            bot, BOT_USERNAME="testbot", SEARCH_RESULTS_MESSAGE_DELAY_SECONDS=0
        ):
            await bot.send_matches_list(message, matches, False, "aaaaaaaa", header_prefix="Matches")

        calls = message.reply_text.await_args_list
        self.assertGreater(len(calls), 1)
        for call in calls:
            self.assertLessEqual(len(call.args[0]), bot.TELEGRAM_MAX_MESSAGE_LEN)
            # plain text here would mean the over-limit fallback fired
            self.assertEqual(call.kwargs.get("parse_mode"), ParseMode.HTML)
        everything = "".join(call.args[0] for call in calls)
        for idx in range(1, 201):
            self.assertIn(f">{idx})</a>", everything)

    async def test_language_is_shown_next_to_the_format(self):
        matches = [{"author": "Лем", "title": "Solaris", "ext": "fb2", "lang": "en"},
                   {"author": "Лем", "title": "Солярис", "ext": "fb2", "lang": "<b>"},
                   {"author": "Лем", "title": "Солярис", "ext": "fb2"}]
        message = SimpleNamespace(reply_text=mock.AsyncMock())
        with mock.patch.multiple(bot, BOT_USERNAME="testbot", SEARCH_RESULTS_MESSAGE_DELAY_SECONDS=0):
            await bot.send_matches_list(message, matches, False, "aaaaaaaa", header_prefix="Matches")
        lines = message.reply_text.await_args.args[0].splitlines()[1:]
        self.assertRegex(lines[0], r"Solaris \[en <a href=.*>fb2</a>\]$")
        self.assertRegex(lines[1], r"Солярис \[&lt;b&gt; <a href=")  # catalog text is escaped
        self.assertRegex(lines[2], r"Солярис \[<a href=.*>fb2</a>\]$")


    async def send_short_list(self, outcomes):
        """Send a one-message list; `outcomes` are the results of each send."""
        message = SimpleNamespace(reply_text=mock.AsyncMock(side_effect=outcomes))
        matches = [{"author": "Lem", "title": "Solaris", "ext": "fb2"}]
        with mock.patch.object(bot.asyncio, "sleep", mock.AsyncMock()) as sleep:
            try:
                await bot.send_matches_list(message, matches, False, "aaaaaaaa", header_prefix="Matches")
                error = None
            except Exception as e:
                error = e
        texts = [call.args[0] for call in message.reply_text.await_args_list]
        return texts, [call.args[0] for call in sleep.await_args_list], error

    async def test_failed_send_is_retried_once_then_reported(self):
        texts, delays, error = await self.send_short_list([TimedOut(), None])
        self.assertIsNone(error)
        self.assertEqual(len(texts), 2)
        self.assertEqual(texts[0], texts[1])  # the same chunk again
        self.assertEqual(delays, [bot.SEND_RETRY_DELAY_SECONDS])

        _, delays, error = await self.send_short_list([RetryAfter(7), None])
        self.assertIsNone(error)
        self.assertEqual(delays, [7])  # waits as long as Telegram asks

        texts, _, error = await self.send_short_list([TimedOut(), TimedOut(), None])
        self.assertIsInstance(error, TimedOut)
        self.assertIn("cut off", texts[-1])  # the user is told


class LongText(unittest.IsolatedAsyncioTestCase):
    async def test_long_text_fits_every_message_and_arrives_whole(self):
        text = "Метаданные книги:\n" + "поле: значение\n" * 900
        self.assertGreater(len(text), bot.TELEGRAM_MAX_MESSAGE_LEN)
        message = SimpleNamespace(reply_text=mock.AsyncMock())

        await bot.send_long_text(message, text)

        calls = message.reply_text.await_args_list
        self.assertGreater(len(calls), 1)
        rejoined = ""
        for i, call in enumerate(calls):
            chunk = call.args[0]
            self.assertLessEqual(len(chunk), bot.TELEGRAM_MAX_MESSAGE_LEN)
            rejoined += chunk[len(bot.t("continuation")):] if i else chunk
        self.assertEqual(rejoined, text)

    async def test_failed_send_is_retried_once(self):
        message = SimpleNamespace(
            reply_text=mock.AsyncMock(side_effect=[TimedOut(), None])
        )
        with mock.patch.object(bot.asyncio, "sleep", mock.AsyncMock()) as sleep:
            await bot.send_long_text(message, "Метаданные книги: коротко")
        texts = [call.args[0] for call in message.reply_text.await_args_list]
        self.assertEqual(texts, ["Метаданные книги: коротко"] * 2)  # sent again
        self.assertEqual(
            [call.args[0] for call in sleep.await_args_list],
            [bot.SEND_RETRY_DELAY_SECONDS],
        )

    async def test_permanently_failed_chunk_is_announced_to_the_user(self):
        message = SimpleNamespace(
            reply_text=mock.AsyncMock(side_effect=[TimedOut(), TimedOut(), None])
        )
        with mock.patch.object(bot.asyncio, "sleep", mock.AsyncMock()):
            with self.assertRaises(TimedOut):
                await bot.send_long_text(message, "поле: значение\n" * 900)
        texts = [call.args[0] for call in message.reply_text.await_args_list]
        self.assertIn("cut off", texts[-1])


class DisplayCap(unittest.IsolatedAsyncioTestCase):
    async def press_next(self, data):
        query = SimpleNamespace(
            from_user=SimpleNamespace(id=1), data=data,
            message=SimpleNamespace(reply_text=mock.AsyncMock()),
            answer=mock.AsyncMock(), edit_message_reply_markup=mock.AsyncMock(),
        )
        update = SimpleNamespace(callback_query=query, effective_chat=SimpleNamespace(id=1),
                                 effective_user=SimpleNamespace(id=1))
        with mock.patch.object(bot, "ALLOWED_USER_IDS", {1}):
            await bot.next_results_callback(update, None)
        return query.message.reply_text.await_args

    async def test_next_button_pages_through_the_whole_list(self):
        matches = [{"author": "Lem", "title": f"Book{i}", "ext": "fb2"} for i in range(1, 6)]
        bot.MATCH_CACHE[(1, 1)] = (matches, False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)
        message = SimpleNamespace(reply_text=mock.AsyncMock())
        with mock.patch.multiple(bot, MAX_MATCH_DISPLAY=2, BOT_USERNAME="testbot"):
            await bot.send_matches_list(message, matches, False, "aaaaaaaa", header_prefix="Matches")
            sent = message.reply_text.await_args
            pages = []
            while True:
                text, markup = sent.args[0], sent.kwargs["reply_markup"]
                pages.append(([i for i in range(1, 6) if f"Book{i} " in text], text))
                if markup is None:
                    break
                sent = await self.press_next(markup.inline_keyboard[0][0].callback_data)

            self.assertEqual([p[0] for p in pages], [[1, 2], [3, 4], [5]])
            self.assertIn("Shown here: 3–4", pages[1][1])
            self.assertIn(">3)</a>", pages[1][1])  # numbered as in the whole list, for /get

            # A button of an older search, or a forged start, lists nothing.
            for data in ("next:bbbbbbbb:2", "next:aaaaaaaa:5", "next:aaaaaaaa:x", "next:aaaaaaaa:²"):
                self.assertIn("unavailable", (await self.press_next(data)).args[0], data)


class Dedupe(unittest.TestCase):
    def test_same_archive_and_id_in_another_library_is_another_book(self):
        def rec(inpx_path, title):
            return {"inpx_path": inpx_path, "container_relpath": "fb2-1.zip",
                    "lib_id": "5000", "title": title, "fields": [title]}

        kept = bot.dedupe_and_sort_matches([
            rec("/libs/a/main.inpx", "A"),
            rec("/libs/a/extra.inpx", "A again"),  # same library folder: same file
            rec("/libs/b/main.inpx", "B"),         # other library: other book
        ])
        self.assertEqual([r["title"] for r in kept], ["A", "B"])

    def test_exact_duplicates_within_one_index_are_collapsed(self):
        base = {"inpx_path": "/a/main.inpx", "index_inner_name": "i.inp",
                "container_relpath": "", "lib_id": "",
                "author": "Lem", "title": "T", "fields": ["T"]}
        kept = bot.dedupe_and_sort_matches(
            [dict(base), dict(base), {**base, "fields": ["U"], "title": "U"}]
        )
        self.assertEqual([r["title"] for r in kept], ["T", "U"])



class UnexpectedError(unittest.IsolatedAsyncioTestCase):
    async def test_user_is_told_strangers_are_not(self):
        context = SimpleNamespace(error=RuntimeError("boom"))
        with mock.patch.object(bot, "ALLOWED_USER_IDS", {1}):
            allowed, stranger = fake_update("/find x"), fake_update("/find x")
            stranger.effective_user = SimpleNamespace(id=2)
            await bot.error_handler(allowed, context)
            await bot.error_handler(stranger, context)
            await bot.error_handler(None, context)
        allowed.effective_message.reply_text.assert_awaited_once()
        stranger.effective_message.reply_text.assert_not_awaited()

    async def test_failed_telegram_send_is_not_announced_twice(self):
        context = SimpleNamespace(error=bot.BadRequest("refused"))
        with mock.patch.object(bot, "ALLOWED_USER_IDS", {1}):
            update = fake_update("/find x")
            await bot.error_handler(update, context)
        update.effective_message.reply_text.assert_not_awaited()


class Wiring(unittest.TestCase):
    def update(self, user_id, text="/find lem", kind="message"):
        app = bot.ApplicationBuilder().token("123:abc").build()
        entities = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
        data = {
            "update_id": 1,
            kind: {
                "message_id": 1,
                "date": 0,
                "chat": {"id": user_id, "type": "private"},
                "from": {"id": user_id, "is_bot": False, "first_name": "x"},
                "text": text,
                "entities": entities if text.startswith("/") else [],
            },
        }
        return app, bot.Update.de_json(data, app.bot)

    def passing_handlers(self, user_id, text, kind="message"):
        app, update = self.update(user_id, text, kind)
        with mock.patch.object(bot, "ALLOWED_USER_IDS", {1}):
            bot.add_handlers(app)
            # Group 0 is every handler that answers; group -1 only logs.
            return [
                h for h in app.handlers[0]
                if getattr(h, "filters", None) is not None and h.filters.check_update(update)
            ]

    def test_strangers_pass_no_handler(self):
        for text in ("/find lem", "/get 1", "/info 1", "/dump", "/whatever", "lem"):
            self.assertEqual(self.passing_handlers(2, text), [], text)
            self.assertNotEqual(self.passing_handlers(1, text), [], text)

    def test_edited_old_message_is_not_run_again(self):
        # An edited "/get 3" would fetch #3 of the newest search, not its own.
        for text in ("/get 3", "/dump", "lem"):
            self.assertEqual(self.passing_handlers(1, text, "edited_message"), [], text)

    def test_allowed_user_ids_parsing(self):
        import configparser

        def load(ids):
            cfg = configparser.ConfigParser()
            cfg.read_dict({"bot": {"token": "t", "allowed_user_ids": ids, "inpx_files": "/x.inpx"}})
            with mock.patch.object(bot.inpx_common, "read_bot_section", return_value=cfg["bot"]):
                bot.load_config()
            return bot.ALLOWED_USER_IDS

        self.addCleanup(setattr, bot, "ALLOWED_USER_IDS", bot.ALLOWED_USER_IDS)
        self.assertEqual(load("111, 222"), {111, 222})
        with self.assertRaises(RuntimeError):
            load("111 222")

    def test_local_bot_api_server_urls(self):
        import configparser

        def load(extra):
            cfg = configparser.ConfigParser()
            cfg.read_dict({"bot": {"token": "t", "allowed_user_ids": "1",
                                   "inpx_files": "/x.inpx", **extra}})
            with mock.patch.object(bot.inpx_common, "read_bot_section",
                                   return_value=cfg["bot"]):
                bot.load_config()
            return (bot.TELEGRAM_BASE_URL, bot.TELEGRAM_BASE_FILE_URL,
                    bot.TELEGRAM_DOC_LIMIT_BYTES)

        for name in ("TELEGRAM_BASE_URL", "TELEGRAM_BASE_FILE_URL",
                     "TELEGRAM_DOC_LIMIT_BYTES"):
            self.addCleanup(setattr, bot, name, getattr(bot, name))

        self.assertEqual(load({}), ("", "", 50 * 1024 * 1024))
        self.assertEqual(
            load({"base_url": "http://localhost:8081/bot/",
                  "base_file_url": "http://localhost:8081/file/bot"}),
            ("http://localhost:8081/bot", "http://localhost:8081/file/bot",
             bot.LOCAL_API_DOC_LIMIT_BYTES),
        )
        with self.assertRaises(RuntimeError):  # one without the other
            load({"base_url": "http://localhost:8081/bot"})
        with self.assertRaises(RuntimeError):  # not http(s)
            load({"base_url": "ftp://x/bot", "base_file_url": "ftp://x/file/bot"})


class BusyConversion(unittest.IsolatedAsyncioTestCase):
    async def test_second_conversion_is_refused_not_queued(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"ext": "fb2"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)
        update = fake_update("/get 1 epub")
        await bot.CONVERT_LOCK.acquire()
        try:
            with mock.patch.object(
                bot, "extract_and_convert_to_format", side_effect=AssertionError
            ):
                await bot.pickfmt(update, SimpleNamespace(args=["1", "epub"]))
        finally:
            bot.CONVERT_LOCK.release()
        self.assertIn("Another conversion", update.effective_message.reply_text.await_args[0][0])


class ResultsExpire(unittest.IsolatedAsyncioTestCase):
    async def test_results_unused_for_an_hour_are_dropped_used_ones_kept(self):
        for patcher in (mock.patch.dict(bot.MATCH_CACHE, clear=True),
                        mock.patch.dict(bot.MATCH_USED, clear=True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        now = 1000.0
        with mock.patch.object(bot.time, "monotonic", side_effect=lambda: now):
            bot._cache_matches((1, 1), ([{"title": "idle"}], False, "aaaaaaaa"))
            bot._cache_matches((2, 2), ([{"title": "busy"}], False, "bbbbbbbb"))
            now += 3000
            self.assertIsNotNone(bot._cached_matches((2, 2)))  # a use restarts its hour
            now += 1000
            self.assertIsNotNone(bot._cached_matches((2, 2)))
            self.assertNotIn((1, 1), bot.MATCH_CACHE)  # memory freed without its owner
            update = fake_update("/get 1")
            await bot.pickfmt(update, SimpleNamespace(args=["1"]))
        self.assertIn("Run a search first", update.effective_message.reply_text.await_args[0][0])


class NotFoundForgetsOldResults(unittest.IsolatedAsyncioTestCase):
    async def test_get_after_empty_search_does_not_reach_older_search(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"title": "old"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                bot, "INPX_FILES", [_tiny_inpx(os.path.join(tmp, "lib.inpx"))]
            ), mock.patch.object(bot, "search_in_inpx_records", return_value=([], False, [])):
                await bot.check_inpx(fake_update("nothing"), SimpleNamespace(args=None))
        self.assertNotIn((1, 1), bot.MATCH_CACHE)


LLM = bot.llm_search.Config(base_url="https://llm.test/v1", api_key="k", model="m")


def fake_callback(data):
    update = fake_update("")
    update.callback_query = SimpleNamespace(
        data=data,
        from_user=SimpleNamespace(id=1),
        message=update.effective_message,
        answer=mock.AsyncMock(),
        edit_message_reply_markup=mock.AsyncMock(),
    )
    return update


class ExpensiveOperations(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.admission = bot._ExpensiveOperationAdmission(2)
        patcher = mock.patch.object(bot, "EXPENSIVE_OPERATIONS", self.admission)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_one_user_cannot_take_both_global_slots(self):
        self.assertTrue(self.admission.try_acquire(1))
        self.assertFalse(self.admission.try_acquire(1))
        self.assertTrue(self.admission.try_acquire(2))
        self.assertFalse(self.admission.try_acquire(3))
        self.admission.release(2)
        self.admission.release(1)

    async def test_busy_user_cannot_start_book_retrieval(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"ext": "fb2"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)
        update = fake_update("/get 1")
        self.assertTrue(self.admission.try_acquire(1))
        try:
            with mock.patch.object(
                bot, "extract_book_for_match", side_effect=AssertionError
            ) as extract:
                await bot.pickfmt(update, SimpleNamespace(args=["1"]))
        finally:
            self.admission.release(1)
        extract.assert_not_called()
        self.assertIn("already running", update.effective_message.reply_text.await_args[0][0])

    async def test_busy_user_cannot_start_catalog_export(self):
        update = fake_update("/dump")
        self.assertTrue(self.admission.try_acquire(1))
        try:
            with mock.patch.object(bot.os.path, "isdir", side_effect=AssertionError) as isdir:
                await bot.export_cmd(update, None)
        finally:
            self.admission.release(1)
        isdir.assert_not_called()
        self.assertIn("already running", update.effective_message.reply_text.await_args[0][0])

    async def test_busy_user_cannot_start_fallback_scan(self):
        bot.PENDING_SCAN[(1, 1)] = ("aaaaaaaa", "solaris", False)
        self.addCleanup(bot.PENDING_SCAN.clear)
        update = fake_callback("scan:go:aaaaaaaa")
        self.assertTrue(self.admission.try_acquire(1))
        try:
            with mock.patch.object(
                bot, "_search_and_reply", side_effect=AssertionError
            ) as search, mock.patch.object(bot, "ALLOWED_USER_IDS", {1}):
                await bot.scan_callback(update, None)
        finally:
            self.admission.release(1)
        search.assert_not_awaited()
        self.assertIn("already running", update.effective_message.reply_text.await_args[0][0])


class UploadMemoryBudget(unittest.IsolatedAsyncioTestCase):
    def test_local_limit_allows_one_large_upload_not_two(self):
        budget = bot._UploadMemoryBudget(bot.UPLOAD_MEMORY_BUDGET_BYTES)
        first = budget.try_reserve(bot.LOCAL_API_DOC_LIMIT_BYTES)
        self.assertIsNotNone(first)
        self.assertIsNone(budget.try_reserve(bot.LOCAL_API_DOC_LIMIT_BYTES))
        budget.release(first)
        self.assertEqual(budget.in_use, 0)

    def test_default_limit_preserves_two_small_uploads(self):
        budget = bot._UploadMemoryBudget(bot.UPLOAD_MEMORY_BUDGET_BYTES)
        charges = [budget.try_reserve(50 * 1024 * 1024) for _ in range(2)]
        self.assertNotIn(None, charges)
        for charge in charges:
            budget.release(charge)
        self.assertEqual(budget.in_use, 0)

    async def test_exhausted_budget_refuses_before_file_read(self):
        budget = bot._UploadMemoryBudget(2)
        charge = budget.try_reserve(1)
        self.assertIsNotNone(charge)
        file = mock.Mock()
        message = SimpleNamespace(
            reply_text=mock.AsyncMock(), reply_document=mock.AsyncMock()
        )
        with mock.patch.object(bot, "UPLOAD_MEMORY_BUDGET", budget):
            sent = await bot._send_open_file(message, file, 1, "book.fb2", "book")
        self.assertFalse(sent)
        file.read.assert_not_called()
        message.reply_document.assert_not_awaited()
        self.assertIn("large file", message.reply_text.await_args[0][0])
        budget.release(charge)


class Ask(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for patcher in (
            mock.patch.object(bot, "LLM_CONFIG", LLM),
            mock.patch.object(bot, "ALLOWED_USER_IDS", {1}),
            mock.patch.dict(bot.PENDING_ASK, clear=True),
            mock.patch.dict(bot.MATCH_CACHE, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_llm_section_is_optional_but_validated(self):
        import configparser

        def parse(text):
            cfg = configparser.ConfigParser(interpolation=None)
            cfg.read_string(text)
            return bot.load_llm_config(cfg)

        self.assertIsNone(parse("[bot]\n"))
        self.assertIsNone(parse("[llm]\nmodel = m\n"))  # no key: /ask off
        self.assertEqual(parse("[llm]\napi_key = k\nmodel = m\n").base_url, "https://api.openai.com/v1")
        full = parse("[llm]\napi_key = k\nmodel = m\napi = Responses\nprices = 0.2, 0.02 1.2\n")
        self.assertEqual((full.api, full.prices, full.web_search), ("responses", (0.2, 0.02, 1.2), False))
        searching = parse("[llm]\napi_key = k\nmodel = m\napi = responses\nweb_search = on\n"
                          "prices = 0.2 0.02 1.2 10\n")
        self.assertEqual((searching.web_search, searching.prices), (True, (0.2, 0.02, 1.2, 10.0)))
        for bad in ("api_key = k\n", "api_key = k\nmodel = m\nmax_steps = 0\n",
                    "api_key = k\nmodel = m\nbase_url = file:///x\n",
                    "api_key = k\nmodel = m\napi = soap\n",
                    "api_key = k\nmodel = m\nprices = 1, 2\n",
                    "api_key = k\nmodel = m\nprices = 1, 2, 3, 4, 5\n",
                    "api_key = k\nmodel = m\nweb_search = on\n",  # needs api = responses
                    "api_key = k\nmodel = m\nprices = 1, -2, 3\n"):
            with self.assertRaises(RuntimeError, msg=bad):
                parse("[llm]\n" + bad)

    def test_model_sees_each_editions_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            declared = os.path.join(tmp, "declared.inpx")
            with zipfile.ZipFile(declared, "w") as zf:
                zf.writestr("structure.info", "AUTHOR;GENRE;TITLE;SERIES;SERNO;FILE;SIZE;LIBID;DEL;EXT;DATE;INSNO;FOLDER;LANG;")
                zf.writestr("a.inp", record("Solaris", folder="arch.zip").replace("ru\r\n", "pl\r\n"))
            default = os.path.join(tmp, "default.inpx")
            with zipfile.ZipFile(default, "w") as zf:
                zf.writestr("b.inp", record("Солярис"))  # LANG is field 12 by default
            with mock.patch.object(bot, "INPX_FILES", [declared, default]), \
                    mock.patch.object(bot, "SEARCH_INDEX_PATH", os.path.join(tmp, "none.db")):
                found = {r["title"]: r["lang"] for r in bot._ask_search("lem")[0]}
        self.assertEqual(found, {"Solaris": "pl", "Солярис": "ru"})

    async def test_not_configured(self):
        update = fake_update("/ask x")
        with mock.patch.object(bot, "LLM_CONFIG", None):
            await bot.ask_cmd(update, SimpleNamespace(args=["x"]))
        self.assertIn("not set up", update.effective_message.reply_text.await_args[0][0])

    async def test_answer_external_links_and_picked_records_are_sent(self):
        update = fake_update("/ask как Солярис")
        status = SimpleNamespace(edit_text=mock.AsyncMock(), delete=mock.AsyncMock())
        update.effective_message.reply_text.return_value = status
        result = bot.llm_search.Result("Вот", [{"title": "Солярис"}], [("Free", "https://f.test/")], 2)
        with mock.patch.object(bot.llm_search, "run", return_value=result) as run, \
                mock.patch.object(bot, "send_long_text") as send_text, \
                mock.patch.object(bot, "send_matches_list") as send_list:
            await bot.ask_cmd(update, SimpleNamespace(args=["как", "Солярис"]))
        self.assertEqual(run.await_args[0][0], "как Солярис")
        self.assertEqual(send_text.await_args[0][1],
                         "Вот\n\nList shortened: showing the first 1 of 3 picked records."
                         "\n\nExternal sources (not verified):\n• Free — https://f.test/")
        self.assertEqual(send_list.await_args[0][1], [{"title": "Солярис"}])
        self.assertEqual(bot.MATCH_CACHE[(1, 1)][0], [{"title": "Солярис"}])  # /get n works
        status.delete.assert_awaited()
        self.assertEqual(bot.ASK_BUSY, set())

    async def test_get_after_an_answer_without_picks_does_not_reach_older_search(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"title": "old"}], False, "aaaaaaaa")
        update = fake_update("/ask x")
        update.effective_message.reply_text.return_value = SimpleNamespace(
            edit_text=mock.AsyncMock(), delete=mock.AsyncMock())
        with mock.patch.object(bot.llm_search, "run", return_value=bot.llm_search.Result("Нет")), \
                mock.patch.object(bot, "send_long_text"):
            await bot.ask_cmd(update, SimpleNamespace(args=["x"]))
        self.assertNotIn((1, 1), bot.MATCH_CACHE)

    async def test_progress_shows_elapsed_time_steps_and_typing(self):
        update = fake_update("/ask x")
        message = update.effective_message
        message.reply_chat_action = mock.AsyncMock()
        status = SimpleNamespace(edit_text=mock.AsyncMock(), delete=mock.AsyncMock())
        message.reply_text.return_value = status

        async def slow_run(request, cfg, client, search, progress, annas_search=None):
            await progress("🔎 Ищу в каталоге: лем")
            await asyncio.sleep(0.05)  # a few ticks while the model "thinks"
            await progress("🔎 Ищу в каталоге: уир")
            return bot.llm_search.Result("ok")

        with mock.patch.object(bot.llm_search, "run", slow_run), \
                mock.patch.object(bot, "ASK_TICK_SECONDS", 0.01), \
                mock.patch.object(bot, "send_long_text"):
            await bot.ask_cmd(update, SimpleNamespace(args=["x"]))
        last = status.edit_text.await_args[0][0]
        self.assertRegex(last, r"^🤔 Picking books… \d+ s\n🔎 Ищу в каталоге: лем\n🔎 Ищу в каталоге: уир$")
        self.assertGreater(status.edit_text.await_count, 2)  # ticks between the steps
        message.reply_chat_action.assert_awaited_with(bot.ChatAction.TYPING)
        edits = status.edit_text.await_count
        await asyncio.sleep(0.05)
        self.assertEqual(status.edit_text.await_count, edits)  # ticking stopped
        status.delete.assert_awaited()

    async def test_one_request_at_a_time_per_user(self):
        update = fake_update("/ask x")
        with mock.patch.object(bot, "ASK_BUSY", {(1, 1)}), \
                mock.patch.object(bot.llm_search, "run", side_effect=AssertionError):
            await bot.ask_cmd(update, SimpleNamespace(args=["x"]))
        self.assertIn("still running", update.effective_message.reply_text.await_args[0][0])

    async def test_long_request_is_cut_and_the_user_told(self):
        request = "x" * (bot.LLM_MAX_REQUEST_CHARS + 500)
        update = fake_update("/ask " + request)
        update.effective_message.reply_text.return_value = SimpleNamespace(
            edit_text=mock.AsyncMock(), delete=mock.AsyncMock())
        with mock.patch.object(bot.llm_search, "run",
                               return_value=bot.llm_search.Result("ok")) as run, \
                mock.patch.object(bot, "send_long_text"):
            await bot.ask_cmd(update, SimpleNamespace(args=[request]))
        self.assertEqual(len(run.await_args[0][0]), bot.LLM_MAX_REQUEST_CHARS)
        self.assertIn(str(bot.LLM_MAX_REQUEST_CHARS),
                      update.effective_message.reply_text.await_args_list[0][0][0])

    async def test_empty_find_offers_the_button_and_the_button_asks(self):
        update = fake_update("солярис море")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(bot, "INPX_FILES", [_tiny_inpx(os.path.join(tmp, "lib.inpx"))]), \
                    mock.patch.object(bot, "search_in_inpx_records", return_value=([], False, [])):
                await bot.check_inpx(update, SimpleNamespace(args=None))
        reply = update.effective_message.reply_text.await_args
        self.assertEqual(reply[0][0], "not found")
        data = reply[1]["reply_markup"].inline_keyboard[0][0].callback_data

        with mock.patch.object(bot, "run_ask") as run_ask:
            await bot.ask_llm_callback(fake_callback(data), None)
            self.assertEqual(run_ask.await_args[0][1:], ((1, 1), "солярис море"))
            await bot.ask_llm_callback(fake_callback(data), None)  # used up
        self.assertEqual(run_ask.await_count, 1)

    async def test_button_of_an_older_search_is_refused(self):
        bot.PENDING_ASK[(1, 1)] = ("aaaaaaaa", "new query")
        update = fake_callback("ask_llm:bbbbbbbb")
        with mock.patch.object(bot, "run_ask", side_effect=AssertionError):
            await bot.ask_llm_callback(update, None)
        self.assertIn("out of date", update.effective_message.reply_text.await_args[0][0])



class AnnasArchive(unittest.IsolatedAsyncioTestCase):
    HIT = {"md5": "0123456789abcdef0123456789abcdef", "source_id": "zlib:1",
           "title": "Solaris", "author": "Lem,Stanislaw", "ext": "epub"}

    def setUp(self):
        for patcher in (
            mock.patch.object(bot, "LLM_CONFIG", LLM),
            mock.patch.object(bot, "ALLOWED_USER_IDS", {1}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        # The queue file is isolated for the whole class: every test that
        # enqueues or peeks must stay inside it.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(bot.aa_fallback, "JOBS_PATH",
                                    os.path.join(tmp.name, "jobs.json"))
        patcher.start()
        self.addCleanup(patcher.stop)
        # aa_worker seeds the seeder cache and cleans old partial
        # downloads at startup; never from tests.
        for patcher in (
            mock.patch.object(bot.aa_fallback, "refresh_health"),
            mock.patch.object(bot.aa_fallback, "cleanup_downloads"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_config_section(self):
        import configparser

        def parse(text):
            cfg = configparser.ConfigParser(interpolation=None)
            cfg.read_string(text)
            return bot.load_annas_config(cfg)

        self.assertIsNone(parse("[bot]\n"))
        self.assertIsNone(parse("[annas]\n"))  # present but empty: off
        with self.assertRaisesRegex(RuntimeError, "not a swarmholler checkout"):
            parse("[annas]\nswarmholler_dir = /definitely/not/here\n")
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "swarmholler"), "w").close()
            self.assertEqual(parse(f"[annas]\nswarmholler_dir = {tmp}\n"), tmp)
            with self.assertRaisesRegex(RuntimeError, "must be > 0"):
                parse(f"[annas]\nswarmholler_dir = {tmp}\ntimeout_seconds = 0\n")
            self.assertEqual(
                parse(f"[annas]\nswarmholler_dir = {tmp}\ntimeout_seconds = 900\n"), tmp)
            self.assertEqual(bot.aa_fallback.TRANSFER_TIMEOUT_SECONDS, 900)

    async def test_ask_queues_picked_archive_hits(self):
        update = fake_update("/ask x")
        update.effective_message.reply_text.return_value = SimpleNamespace(
            edit_text=mock.AsyncMock(), delete=mock.AsyncMock())
        result = bot.llm_search.Result("ok", annas=[self.HIT])
        wake = asyncio.Event()
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"), \
                mock.patch.object(bot, "AA_WAKE", wake), \
                mock.patch.object(bot.llm_search, "run", return_value=result) as run, \
                mock.patch.object(bot, "send_long_text"), \
                mock.patch.object(bot, "send_matches_list"):
            await bot.ask_cmd(update, SimpleNamespace(args=["x"]))
            self.assertIs(run.await_args[0][5], bot.aa_fallback.search)
            self.assertTrue(wake.is_set())  # the worker is woken
            job = bot.aa_fallback.take()
            self.assertEqual((job["md5"], job["source_id"], job["chat_id"],
                              job["user_id"], job["ext"]),
                             (self.HIT["md5"], "zlib:1", 1, 1, "epub"))
        self.assertIn("Queued 1 book",
                      update.effective_message.reply_text.await_args[0][0])

    async def test_ask_without_the_tool_passes_no_archive_search(self):
        update = fake_update("/ask x")
        update.effective_message.reply_text.return_value = SimpleNamespace(
            edit_text=mock.AsyncMock(), delete=mock.AsyncMock())
        result = bot.llm_search.Result("ok")
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", None), \
                mock.patch.object(bot.llm_search, "run", return_value=result) as run, \
                mock.patch.object(bot, "send_long_text"):
            await bot.ask_cmd(update, SimpleNamespace(args=["x"]))
        self.assertIsNone(run.await_args[0][5])

    async def test_worker_fetches_delivers_and_frees_the_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            book = os.path.join(tmp, "book.epub")
            with open(book, "wb") as f:
                f.write(b"book")
            fake_bot = SimpleNamespace(send_message=mock.AsyncMock(),
                                       send_document=mock.AsyncMock())
            with mock.patch.object(bot.aa_fallback, "DOWNLOADS", tmp), \
                    mock.patch.object(bot.aa_fallback, "fetch", return_value=book), \
                    mock.patch.object(bot, "AA_WAKE", None):
                bot.aa_fallback.enqueue({**self.HIT, "title": "Solaris",
                                         "author": "Lem", "chat_id": 1, "user_id": 1})
                worker = asyncio.create_task(
                    bot.aa_worker(SimpleNamespace(bot=fake_bot)))
                for _ in range(200):  # until the worker finishes the job
                    if bot.aa_fallback.take() is None:
                        break
                    await asyncio.sleep(0.01)
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            self.assertIsNone(bot.aa_fallback.take())  # job finished and removed
            self.assertFalse(os.path.exists(book))     # the cache file is cleaned up
            sent = fake_bot.send_document.await_args
            self.assertEqual(sent.kwargs["filename"], "Solaris.epub")
            self.assertEqual(sent.kwargs["document"], b"book")
            self.assertIn("from Anna's Archive", sent.kwargs["caption"])
            self.assertIn("Fetching from Anna's Archive",
                          fake_bot.send_message.await_args_list[0][0][1])

    async def test_worker_tells_the_user_when_a_fetch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bot = SimpleNamespace(send_message=mock.AsyncMock(),
                                       send_document=mock.AsyncMock())
            with mock.patch.object(bot.aa_fallback, "fetch",
                                   side_effect=RuntimeError("Transfer timed out.")), \
                    mock.patch.object(bot, "AA_WAKE", None):
                bot.aa_fallback.enqueue({**self.HIT, "chat_id": 1, "user_id": 1})
                worker = asyncio.create_task(
                    bot.aa_worker(SimpleNamespace(bot=fake_bot)))
                for _ in range(200):  # until the worker finishes the job
                    if bot.aa_fallback.take() is None:
                        break
                    await asyncio.sleep(0.01)
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            self.assertIsNone(bot.aa_fallback.take())
            self.assertIn("Could not fetch",
                          fake_bot.send_message.await_args_list[-1][0][1])
            fake_bot.send_document.assert_not_awaited()

    async def test_a_crashing_job_is_dropped_and_the_next_one_runs(self):
        # e.g. the user blocked the bot: every send raises Forbidden, so
        # the job can never be delivered -- it must not wedge the queue
        with tempfile.TemporaryDirectory() as tmp:
            book = os.path.join(tmp, "book.epub")
            with open(book, "wb") as f:
                f.write(b"book")
            sends = []

            async def send_message(chat_id, text):
                sends.append(text)
                if len(sends) == 1:
                    raise TelegramError("Forbidden: bot was blocked by the user")

            fake_bot = SimpleNamespace(send_message=send_message,
                                       send_document=mock.AsyncMock())
            with mock.patch.object(bot.aa_fallback, "fetch", return_value=book), \
                    mock.patch.object(bot, "AA_WAKE", None):
                bot.aa_fallback.enqueue({**self.HIT, "title": "Blocked pick",
                                         "chat_id": 1, "user_id": 1})
                bot.aa_fallback.enqueue({**self.HIT, "md5": "f" * 32,
                                         "title": "Solaris", "author": "Lem",
                                         "chat_id": 1, "user_id": 1})
                worker = asyncio.create_task(
                    bot.aa_worker(SimpleNamespace(bot=fake_bot)))
                for _ in range(200):  # until the worker finishes the jobs
                    if bot.aa_fallback.take() is None:
                        break
                    await asyncio.sleep(0.01)
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            self.assertIsNone(bot.aa_fallback.take())  # the crashed job was dropped
            fake_bot.send_document.assert_awaited_once()  # the next one arrived

    async def test_the_worker_stops_loudly_when_the_queue_breaks(self):
        fake_bot = SimpleNamespace(send_message=mock.AsyncMock(),
                                   send_document=mock.AsyncMock())
        with mock.patch.object(bot.aa_fallback, "take", side_effect=OSError("EIO")), \
                mock.patch.object(bot, "AA_WAKE", None):
            with self.assertLogs(bot.logger, "ERROR") as logged:
                worker = asyncio.create_task(bot.aa_worker(SimpleNamespace(bot=fake_bot)))
                await asyncio.wait_for(worker, 5)  # it stops; it does not hang
        self.assertTrue(worker.done() and not worker.cancelled())
        self.assertIn("worker stopped", "".join(logged.output))

    async def test_queue_lists_and_cancels_own_requests(self):
        for title in ("Solaris", "Eden"):
            bot.aa_fallback.enqueue({**self.HIT, "title": title,
                                     "chat_id": 1, "user_id": 1})
        update = fake_update("/queue")
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"):
            await bot.queue_cmd(update, SimpleNamespace(args=[]))
        listed = update.effective_message.reply_text.await_args[0][0]
        self.assertIn("Your queued requests:", listed)
        self.assertIn("1. Solaris", listed)
        self.assertIn("2. Eden", listed)
        self.assertIn("/queue cancel", listed)

        # cancel the first: only the second is left
        update = fake_update("/queue cancel 1")
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"):
            await bot.queue_cmd(update, SimpleNamespace(args=["cancel", "1"]))
        self.assertIn("Cancelled: Solaris",
                      update.effective_message.reply_text.await_args[0][0])
        self.assertEqual([j["title"] for j in bot.aa_fallback.user_jobs(1)], ["Eden"])

        # a number the user does not have, and a malformed one
        for arg in ("3", "abc"):
            update = fake_update(f"/queue cancel {arg}")
            with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"):
                await bot.queue_cmd(update, SimpleNamespace(args=["cancel", arg]))
            self.assertIn("no request number",
                          update.effective_message.reply_text.await_args[0][0])

    async def test_queue_hides_the_running_fetch_and_empty_queue(self):
        update = fake_update("/queue")
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"), \
                mock.patch.object(bot, "_AA_CURRENT",
                                  {**self.HIT, "title": "In flight",
                                   "chat_id": 1, "user_id": 1}):
            await bot.queue_cmd(update, SimpleNamespace(args=[]))
        listed = update.effective_message.reply_text.await_args[0][0]
        self.assertIn("Now fetching: In flight", listed)
        self.assertIn("Your fetch queue is empty.", listed)
        self.assertNotIn("1. ", listed)  # the running job is not cancellable

    async def test_shutdown_cancels_the_worker(self):
        fake_bot = SimpleNamespace(send_message=mock.AsyncMock(),
                                   send_document=mock.AsyncMock())
        task = asyncio.create_task(bot.aa_worker(SimpleNamespace(bot=fake_bot)))
        with mock.patch.object(bot, "_AA_WORKER_TASK", task):
            await asyncio.sleep(0.1)  # the worker reaches its event wait
            await bot.post_shutdown(None)  # must not hang on the waiting task
        self.assertTrue(task.cancelled())

    async def test_aa_command_searches_without_the_ai(self):
        update = fake_update("/aa lem solaris")
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"), \
                mock.patch.object(bot.aa_fallback, "search",
                                  return_value=[self.HIT] * 3) as search:
            await bot.aa_cmd(update, SimpleNamespace(args=["lem", "solaris"]))
        search.assert_called_once_with("lem solaris")
        self.addCleanup(bot.AA_HITS.clear)
        token, hits = bot.AA_HITS[(1, 1)]
        self.assertEqual(len(hits), 3)
        listed = update.effective_message.reply_text.await_args_list[-1]
        self.assertIn("Anna's Archive: 3 found", listed[0][0])
        self.assertIn("1. Lem,Stanislaw — Solaris [epub]", listed[0][0])
        buttons = listed[1]["reply_markup"].inline_keyboard
        self.assertEqual(buttons[0][0].callback_data, f"aa:{token}:1")

        # tapping a number queues exactly that hit and wakes the worker
        wake = asyncio.Event()
        with mock.patch.object(bot, "AA_WAKE", wake):
            pick = fake_callback(f"aa:{token}:2")
            await bot.aa_pick_callback(pick, None)
        self.assertTrue(wake.is_set())
        job = bot.aa_fallback.take()
        self.assertEqual((job["md5"], job["chat_id"], job["user_id"]),
                         (self.HIT["md5"], 1, 1))
        self.assertIn("Queued 1 book", pick.effective_message.reply_text.await_args[0][0])

    async def test_aa_lists_mark_hits_whose_swarm_is_dead(self):
        update = fake_update("/aa solaris")
        dead = dict(self.HIT, md5="f" * 32, seeds=0)
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"), \
                mock.patch.object(bot.aa_fallback, "search",
                                  return_value=[dead, self.HIT]):
            await bot.aa_cmd(update, SimpleNamespace(args=["solaris"]))
        self.addCleanup(bot.AA_HITS.clear)
        listed = update.effective_message.reply_text.await_args_list[-1]
        lines = listed[0][0].splitlines()
        self.assertIn("1. Lem,Stanislaw — Solaris [epub] ☠", lines)
        self.assertIn("2. Lem,Stanislaw — Solaris [epub]", lines)

    async def test_a_forged_pick_number_is_refused(self):
        update = fake_update("/aa solaris")
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"), \
                mock.patch.object(bot.aa_fallback, "search",
                                  return_value=[self.HIT]):
            await bot.aa_cmd(update, SimpleNamespace(args=["solaris"]))
        self.addCleanup(bot.AA_HITS.clear)
        token = bot.AA_HITS[(1, 1)][0]
        # "①".isdigit() is True while int("①") raises ValueError
        pick = fake_callback(f"aa:{token}:①")
        await bot.aa_pick_callback(pick, None)
        self.assertIn("out of date",
                      pick.effective_message.reply_text.await_args[0][0])
        self.assertIsNone(bot.aa_fallback.take())  # nothing was queued

    async def test_twentyfive_hits_fit_one_message_with_their_buttons(self):
        hits = [dict(self.HIT, md5=f"{i:032x}", title="T" * 200, author="A" * 200)
                for i in range(bot.AA_DISPLAY)]
        update = fake_update("/aa x")
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"), \
                mock.patch.object(bot.aa_fallback, "search", return_value=hits):
            await bot.aa_cmd(update, SimpleNamespace(args=["x"]))
        listed = update.effective_message.reply_text.await_args_list[-1]
        text = listed[0][0]
        buttons = [b for row in listed[1]["reply_markup"].inline_keyboard
                   for b in row]
        self.assertEqual(len(buttons), bot.AA_DISPLAY)
        self.assertLessEqual(len(text), bot.TELEGRAM_MAX_MESSAGE_LEN)
        # no button may point at a line the message limit cut off
        self.assertIn(f"{bot.AA_DISPLAY}. ", text)
        self.assertTrue(text.rstrip().endswith("]"))

    async def test_aa_command_without_the_feature_or_words(self):
        update = fake_update("/aa x")
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", None):
            await bot.aa_cmd(update, SimpleNamespace(args=["x"]))
        self.assertIn("not set up", update.effective_message.reply_text.await_args[0][0])
        update = fake_update("/aa -only")
        with mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"), \
                mock.patch.object(bot.aa_fallback, "search",
                                  return_value=None) as search:
            await bot.aa_cmd(update, SimpleNamespace(args=["-only"]))
        search.assert_not_called()  # a negative-only query is refused first
        self.assertIn("at least one word without",
                      update.effective_message.reply_text.await_args[0][0])

    async def test_empty_find_offers_the_archive_button_beside_the_ai(self):
        update = fake_update("солярис")
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(bot, "INPX_FILES",
                                  [_tiny_inpx(os.path.join(tmp, "lib.inpx"))]), \
                mock.patch.object(bot, "search_in_inpx_records",
                                  return_value=([], False, [])), \
                mock.patch.object(bot.aa_fallback, "SWARMHOLLER_DIR", "/sw"):
            await bot.check_inpx(update, SimpleNamespace(args=None))
        buttons = update.effective_message.reply_text.await_args[1][
            "reply_markup"].inline_keyboard[0]
        datas = [b.callback_data for b in buttons]
        self.assertTrue(any(d.startswith("ask_llm:") for d in datas))
        self.assertTrue(any(d.startswith("aafind:") for d in datas))
        # and the button runs the same words against the archive
        token = next(d.partition(":")[2] for d in datas if d.startswith("aafind:"))
        with mock.patch.object(bot.aa_fallback, "search",
                               return_value=[self.HIT]) as search:
            await bot.aa_search_callback(fake_callback(f"aafind:{token}"), None)
        search.assert_called_once_with("солярис")


class Languages(unittest.IsolatedAsyncioTestCase):
    def test_every_locale_has_the_same_keys_and_placeholders(self):
        import string
        import i18n

        def shape(strings):
            return {k: sorted(f for _, f, _, _ in string.Formatter().parse(v) if f)
                    for k, v in strings.items()}

        for lang, strings in i18n.STRINGS.items():
            self.assertEqual(shape(strings), shape(i18n.STRINGS["en"]), lang)

    def test_a_partial_locale_falls_back_to_the_default_per_key(self):
        import i18n
        with mock.patch.object(i18n, "STRINGS", {
            # a locale an operator dropped in: one key with a broken
            # placeholder, one key missing entirely
            "en": {"greet": "Hello {n}", "only_default": "English only"},
            "fr": {"greet": "Bonjour {wrong}"},
        }):
            token = i18n.LANG.set("fr")
            try:
                self.assertEqual(i18n.t("greet", n=3), "Hello 3")
                self.assertEqual(i18n.t("only_default"), "English only")
                with self.assertRaises(KeyError):
                    i18n.t("nowhere")  # a key missing everywhere is a code bug
            finally:
                i18n.LANG.reset(token)

    def test_a_broken_locale_file_is_named_in_the_error(self):
        import i18n
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fr.json")
            with open(path, "w") as f:
                f.write("{nope")
            with self.assertRaisesRegex(RuntimeError, "fr.json"):
                i18n._load_locale(path)

    async def test_choice_is_saved_and_used_for_replies(self):
        import i18n
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            i18n, "USER_LANG_PATH", os.path.join(tmp, "langs.json")
        ), mock.patch.object(i18n, "USER_LANG", {}), mock.patch.object(bot, "ALLOWED_USER_IDS", {1}):
            update = fake_callback("lang:ru")
            await bot.lang_callback(update, None)
            self.assertEqual(update.effective_message.reply_text.await_args[0][0], "Язык: русский.")

            i18n.USER_LANG.clear()
            i18n.load_user_langs()  # as after a restart
            self.assertEqual(i18n.USER_LANG, {1: "ru"})

            update = fake_update("/info")
            await bot.use_user_language(update, None)
            await bot.info_cmd(update, SimpleNamespace(args=[]))
            self.assertIn("Использование", update.effective_message.reply_text.await_args[0][0])

    async def test_info_labels_an_unnamed_column_in_the_users_language(self):
        import i18n
        with tempfile.TemporaryDirectory() as tmp:
            inpx = os.path.join(tmp, "lib.inpx")
            line = record("Solaris", folder="arch.zip").replace("\r\n", "\x04\r\n")
            with zipfile.ZipFile(inpx, "w") as zf:
                # A trailing ';' names an empty 15th column, as in real catalogs.
                zf.writestr("structure.info", "AUTHOR;GENRE;TITLE;SERIES;SERNO;FILE;SIZE;"
                                              "LIBID;DEL;EXT;DATE;INSNO;FOLDER;LANG;")
                zf.writestr("a.inp", line)
            match = {**inpx_common.parse_inpx_record(line, 12, "a.inp"),
                     "inpx_path": inpx, "index_inner_name": "a.inp"}
            update = fake_update("/info 1")
            token = i18n.LANG.set("ru")
            try:
                with mock.patch.dict(bot.MATCH_CACHE, {(1, 1): ([match], False, "id")}):
                    await bot.info_cmd(update, SimpleNamespace(args=["1"]))
            finally:
                i18n.LANG.reset(token)
            text = update.effective_message.reply_text.await_args[0][0]
            self.assertIn("TITLE: Solaris", text)
            self.assertIn("Поле 15: «пусто»", text)

    def test_malformed_language_file_does_not_stop_the_bot(self):
        import i18n
        for content in ('{"me": "ru"}', '["ru"]', '{"1": ["ru"]}'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "langs.json")
                with open(path, "w") as f:
                    f.write(content)
                with mock.patch.object(i18n, "USER_LANG_PATH", path), \
                        mock.patch.object(i18n, "USER_LANG", {2: "ru"}):
                    i18n.load_user_langs()
                    self.assertEqual(i18n.USER_LANG, {2: "ru"})
                    # Kept for repair, out of the way of the next /lang's save.
                    self.assertFalse(os.path.exists(path))
                    with open(path + ".bad") as f:
                        self.assertEqual(f.read(), content)


class Invite(unittest.IsolatedAsyncioTestCase):
    async def test_invite_grants_access_now_and_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            bot, "INVITED_PATH", os.path.join(tmp, "state", "invited.json")
        ), mock.patch.object(bot, "INVITED", {}), mock.patch.object(bot, "ALLOWED_USER_IDS", {1}):
            for args in ([], ["abc"], ["0"], ["-5"], ["²"], ["5", "6"],
                         ["9" * 20], ["1" * 4500]):  # not a Telegram id
                update = fake_update("/invite")
                await bot.invite_cmd(update, SimpleNamespace(args=args))
                self.assertIn("/invite", update.effective_message.reply_text.await_args[0][0], args)
            self.assertEqual(bot.ALLOWED_USER_IDS, {1})

            stranger = SimpleNamespace(from_user=SimpleNamespace(id=5))
            self.assertFalse(bot._Whitelisted().filter(stranger))
            await bot.invite_cmd(fake_update("/invite 5"), SimpleNamespace(args=["5"]))
            self.assertTrue(bot._Whitelisted().filter(stranger))

            update = fake_update("/invite 5")
            await bot.invite_cmd(update, SimpleNamespace(args=["5"]))
            self.assertIn("already", update.effective_message.reply_text.await_args[0][0])

            bot.INVITED.clear()
            bot.ALLOWED_USER_IDS.discard(5)
            bot.load_invited()  # as after a restart
            self.assertEqual(bot.INVITED, {5: 1})
            self.assertIn(5, bot.ALLOWED_USER_IDS)

    async def test_invited_handle_is_taken_by_its_holder_on_first_contact(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            bot, "INVITED_PATH", os.path.join(tmp, "invited.json")
        ), mock.patch.object(bot, "INVITED", {}), mock.patch.object(
            bot, "INVITED_HANDLES", {}
        ), mock.patch.object(bot, "ALLOWED_USER_IDS", {1}):
            for arg in ("@abc", "@1abcde", "@abc-def"):
                update = fake_update("/invite")
                await bot.invite_cmd(update, SimpleNamespace(args=[arg]))
                self.assertIn("/invite", update.effective_message.reply_text.await_args[0][0], arg)
            self.assertEqual(bot.INVITED_HANDLES, {})

            await bot.invite_cmd(fake_update("/invite"), SimpleNamespace(args=["@Some_Reader"]))
            self.assertEqual(bot.INVITED_HANDLES, {"some_reader": 1})
            bot.INVITED_HANDLES.clear()
            bot.load_invited()  # a pending handle survives a restart
            self.assertEqual(bot.INVITED_HANDLES, {"some_reader": 1})

            other = SimpleNamespace(effective_user=SimpleNamespace(id=6, username="someone_else"))
            await bot.claim_invited_handle(other, None)
            self.assertNotIn(6, bot.ALLOWED_USER_IDS)

            holder = SimpleNamespace(effective_user=SimpleNamespace(id=7, username="SOME_reader"))
            await bot.claim_invited_handle(holder, None)
            self.assertIn(7, bot.ALLOWED_USER_IDS)
            self.assertEqual(bot.INVITED_HANDLES, {})

            bot.INVITED.clear()
            bot.load_invited()  # bound to the id from now on
            self.assertEqual((bot.INVITED, bot.INVITED_HANDLES), ({7: 1}, {}))

    async def test_removed_user_cannot_return_via_a_self_invited_handle(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            bot, "INVITED_PATH", os.path.join(tmp, "invited.json")
        ), mock.patch.object(bot, "INVITED", {}), mock.patch.object(
            bot, "INVITED_HANDLES", {}
        ), mock.patch.object(bot, "ALLOWED_USER_IDS", {1, 9}):
            # A member cannot plant a pending handle for their own username.
            update = fake_update("/invite")
            update.effective_user = SimpleNamespace(id=9, username="Removed_Guy")
            await bot.invite_cmd(update, SimpleNamespace(args=["@removed_guy"]))
            self.assertIn("already", update.effective_message.reply_text.await_args[0][0])
            self.assertEqual(bot.INVITED_HANDLES, {})

            # A handle planted before the fix still sits in the file when the
            # operator deletes only the user's entry, as the README documents.
            bot.INVITED_HANDLES["removed_guy"] = 9
            bot.INVITED.clear()
            bot.ALLOWED_USER_IDS.remove(9)
            await bot.claim_invited_handle(
                SimpleNamespace(effective_user=SimpleNamespace(id=9, username="Removed_Guy")),
                None,
            )
            self.assertNotIn(9, bot.ALLOWED_USER_IDS)
            self.assertEqual(bot.INVITED, {})
            bot.load_invited()  # the poisoned handle is gone from the file too
            self.assertEqual((bot.INVITED, bot.INVITED_HANDLES), ({}, {}))

    async def test_invite_cap_bounds_the_invitation_file(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            bot, "INVITED_PATH", os.path.join(tmp, "invited.json")
        ), mock.patch.object(bot, "INVITED", {}), mock.patch.object(
            bot, "INVITED_HANDLES", {}
        ), mock.patch.object(bot, "ALLOWED_USER_IDS", {1}), mock.patch.object(bot, "MAX_INVITED", 1):
            await bot.invite_cmd(fake_update("/invite 5"), SimpleNamespace(args=["5"]))
            self.assertIn(5, bot.ALLOWED_USER_IDS)

            update = fake_update("/invite 6")
            await bot.invite_cmd(update, SimpleNamespace(args=["6"]))
            self.assertNotIn(6, bot.ALLOWED_USER_IDS)
            self.assertIn("full", update.effective_message.reply_text.await_args[0][0])

            update = fake_update("/invite")
            await bot.invite_cmd(update, SimpleNamespace(args=["@some_reader"]))
            self.assertEqual(bot.INVITED_HANDLES, {})
            self.assertIn("full", update.effective_message.reply_text.await_args[0][0])

            # An existing entry still gets its "already" answer, not "full".
            update = fake_update("/invite 5")
            await bot.invite_cmd(update, SimpleNamespace(args=["5"]))
            self.assertIn("already", update.effective_message.reply_text.await_args[0][0])

            bot.INVITED.clear()
            bot.load_invited()  # the refused invite was never saved
            self.assertEqual(bot.INVITED, {5: 1})

    async def test_picked_contacts_get_access(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            bot, "INVITED_PATH", os.path.join(tmp, "invited.json")
        ), mock.patch.object(bot, "INVITED", {}), mock.patch.object(
            bot, "INVITED_HANDLES", {}
        ), mock.patch.object(bot, "ALLOWED_USER_IDS", {1}):
            update = fake_update("")
            update.effective_message.users_shared = SimpleNamespace(
                users=[SimpleNamespace(user_id=8), SimpleNamespace(user_id=1)]
            )
            await bot.invite_shared(update, None)
            self.assertEqual(bot.ALLOWED_USER_IDS, {1, 8})
            reply = update.effective_message.reply_text.await_args
            self.assertIn("already", reply[0][0])
            self.assertIsInstance(reply.kwargs["reply_markup"], bot.ReplyKeyboardRemove)


class RandomPick(unittest.TestCase):
    """The two pickers behind /random: the index path (sendable records
    only) and the catalog-read fallback for when the index cannot serve."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.inpx = os.path.join(self.dir.name, "lib.inpx")
        self.index = os.path.join(self.dir.name, "search.db")
        patcher = mock.patch.multiple(
            bot, INPX_FILES=[self.inpx], SEARCH_INDEX_PATH=self.index
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_inpx(self, path, text):
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("a.inp", text)

    def build_index(self, catalogs):
        bot.search_index.build(
            self.index, catalogs, bot.inpx_common.get_inpx_signatures(catalogs)
        )

    def test_index_pick_is_a_sendable_match(self):
        self.write_inpx(self.inpx, record("Solaris"))
        add_book_files(self.inpx)
        self.build_index([self.inpx])
        match = bot.search_index.random_record(self.index, [self.inpx])
        self.assertEqual(
            (match["title"], match["inpx_path"], match["inner_book_name"]),
            ("Solaris", self.inpx, "100.fb2"),
        )

    def test_index_pick_refuses_another_catalog_list(self):
        self.write_inpx(self.inpx, record("Solaris"))
        add_book_files(self.inpx)
        self.build_index([self.inpx])
        self.assertIsNone(
            bot.search_index.random_record(self.index, [self.inpx, "other.inpx"])
        )

    def test_index_pick_never_returns_a_missing_catalogs_record(self):
        other = os.path.join(self.dir.name, "lib2.inpx")
        self.write_inpx(self.inpx, record("Solaris"))
        self.write_inpx(other, record("Eden"))
        add_book_files(self.inpx)
        add_book_files(other)
        catalogs = [self.inpx, other]
        self.build_index(catalogs)
        os.remove(other)
        titles = set()
        for _ in range(20):
            match = bot.search_index.random_record(self.index, catalogs)
            if match:
                titles.add(match["title"])
        self.assertEqual(titles, {"Solaris"})

    def test_fallback_pick_skips_deleted_records(self):
        self.write_inpx(self.inpx, record("Solaris") + record("Gone", deleted="1"))
        random.seed(7)
        self.addCleanup(random.seed)
        for _ in range(12):
            match = bot._random_match_from_catalogs()
            self.assertEqual(
                (match["title"], match["inpx_path"], match["lang"]),
                ("Solaris", self.inpx, "ru"),
            )

    def test_fallback_pick_covers_the_live_records(self):
        self.write_inpx(
            self.inpx, record("Solaris") + record("Eden") + record("Gone", deleted="1")
        )
        random.seed(11)
        self.addCleanup(random.seed)
        titles = {bot._random_match_from_catalogs()["title"] for _ in range(30)}
        self.assertEqual(titles, {"Solaris", "Eden"})

    def test_fallback_returns_none_when_every_record_is_deleted(self):
        self.write_inpx(self.inpx, record("Gone", deleted="1"))
        self.assertIsNone(bot._random_match_from_catalogs())


class RandomCommand(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.inpx = os.path.join(self.dir.name, "lib.inpx")
        with zipfile.ZipFile(self.inpx, "w") as zf:
            zf.writestr("a.inp", record("Solaris") + record("Eden"))
        patcher = mock.patch.multiple(
            bot,
            INPX_FILES=[self.inpx],
            SEARCH_INDEX_PATH=os.path.join(self.dir.name, "search.db"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_sends_the_picked_book(self):
        # No index: the pick goes through the catalog fallback.
        random.seed(3)
        self.addCleanup(random.seed)
        with tempfile.TemporaryDirectory() as tmp:
            book = os.path.join(tmp, "100.fb2")
            with open(book, "wb") as f:
                f.write(b"hello book!")
            sent = {}

            async def reply_document(document, filename, caption):
                sent["document"], sent["filename"], sent["caption"] = (
                    document, filename, caption)

            update = fake_update("/random")
            update.effective_message.reply_document = reply_document
            with mock.patch.object(
                bot, "extract_book_for_match", return_value=(book, "100.fb2")
            ):
                await bot.random_cmd(update, SimpleNamespace(args=[]))
        self.assertEqual(sent["document"], b"hello book!")
        self.assertEqual(sent["filename"], "100.fb2")
        # Both fixture records are by the same author: the caption names
        # whichever book the seeded pick drew.
        self.assertIn("Lem", sent["caption"])

    async def test_reports_failure_when_nothing_can_be_picked(self):
        with zipfile.ZipFile(self.inpx, "w") as zf:
            zf.writestr("a.inp", record("Gone", deleted="1"))
        update = fake_update("/random")
        await bot.random_cmd(update, SimpleNamespace(args=[]))
        reply = update.effective_message.reply_text
        self.assertIn("Could not pick", reply.await_args[0][0])

    async def test_catalog_unavailable_when_every_catalog_is_missing(self):
        missing = os.path.join(self.dir.name, "nope.inpx")
        with mock.patch.object(bot, "INPX_FILES", [missing]):
            update = fake_update("/random")
            await bot.random_cmd(update, SimpleNamespace(args=[]))
        self.assertIn(
            "unavailable", update.effective_message.reply_text.await_args[0][0]
        )


if __name__ == "__main__":
    unittest.main()
