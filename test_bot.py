"""Run with: python3 -m unittest (needs python-telegram-bot installed)"""
import os
import tempfile
import unittest
import zipfile
from types import SimpleNamespace
from unittest import mock

import bot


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
        effective_user=SimpleNamespace(id=1),
    )


class DeepLinks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"title": "new search"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)

    async def test_link_from_older_search_is_refused(self):
        update = fake_update("/start get_bbbbbbbb_1")
        with mock.patch.object(bot, "pickfmt", mock.AsyncMock()) as pickfmt:
            await bot.start(update, SimpleNamespace(args=["get_bbbbbbbb_1"]))
        pickfmt.assert_not_awaited()
        self.assertIn("старого поиска", update.effective_message.reply_text.await_args[0][0])

    async def test_link_from_current_search_works(self):
        update = fake_update("/start get_aaaaaaaa_1")
        context = SimpleNamespace(args=["get_aaaaaaaa_1"])
        with mock.patch.object(bot, "pickfmt", mock.AsyncMock()) as pickfmt:
            await bot.start(update, context)
        pickfmt.assert_awaited_once()
        self.assertEqual(context.args, ["1"])


class BareFind(unittest.IsolatedAsyncioTestCase):
    async def test_find_without_words_shows_usage_and_does_not_search(self):
        update = fake_update("/find")
        with mock.patch.object(
            bot, "run_search_with_persistent_cache", side_effect=AssertionError
        ):
            await bot.check_inpx(update, SimpleNamespace(args=[]))
        self.assertIn(
            "provide a search query",
            update.effective_message.reply_text.await_args[0][0],
        )


class Search(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.inpx = os.path.join(self.dir.name, "lib.inpx")
        cache = os.path.join(self.dir.name, "cache")
        patcher = mock.patch.multiple(
            bot,
            INPX_FILES=[self.inpx],
            CACHE_DIR=cache,
            SEARCH_CACHE_PATH=os.path.join(cache, "search_cache.json"),
            SEARCH_CACHE_GENERATION=None,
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
        matches, _ = bot.search_in_inpx_records("solaris")
        self.assertEqual([m["title"] for m in matches], ["Solaris"])
        self.assertEqual(matches[0]["container_relpath"], "fb2-000001-000200.zip")

    def test_folder_column_from_structure_info_wins(self):
        self.write_inpx(
            {
                "structure.info": "AUTHOR;GENRE;TITLE;SERIES;SERNO;FILE;SIZE;LIBID;DEL;EXT;DATE;INSNO;FOLDER;LANG;",
                "a.inp": record("Solaris", folder="arch.zip"),
            }
        )
        matches, _ = bot.search_in_inpx_records("solaris")
        self.assertEqual(matches[0]["container_relpath"], "arch.zip")

    def test_cached_search_is_dropped_when_inpx_changes(self):
        self.write_inpx({"a.inp": record("Solaris")})
        first, _ = bot.run_search_with_persistent_cache("lem", 100)
        self.write_inpx({"a.inp": record("Solaris") + record("Eden")})
        second, _ = bot.run_search_with_persistent_cache("lem", 100)
        self.assertEqual((len(first), len(second)), (1, 2))

    def test_saved_search_cache_loads_back(self):
        self.write_inpx({"a.inp": record('Solaris "quoted" Солярис')})
        found, _ = bot.run_search_with_persistent_cache("lem", 100)
        bot.run_search_with_persistent_cache("nothing-matches", 100)
        bot._save_search_cache_to_disk(force=True)
        saved, generation = dict(bot.SEARCH_CACHE), bot.SEARCH_CACHE_GENERATION
        self.assertEqual(len(saved), 2)

        bot._load_search_cache_from_disk(generation)  # as after a restart
        self.assertEqual(dict(bot.SEARCH_CACHE), saved)
        with mock.patch.object(bot, "search_in_inpx_records", side_effect=AssertionError):
            again, _ = bot.run_search_with_persistent_cache("lem", 100)
        self.assertEqual(again, found)


class TooBig(unittest.IsolatedAsyncioTestCase):
    async def test_oversized_original_is_refused_before_extraction(self):
        bot.MATCH_CACHE[(1, 1)] = ([{"ext": "pdf"}], False, "aaaaaaaa")
        self.addCleanup(bot.MATCH_CACHE.clear)
        update = fake_update("/get 1")
        with mock.patch.object(
            bot, "get_book_size_for_match", return_value=80 * 1024 * 1024
        ), mock.patch.object(bot, "extract_book_for_match", side_effect=AssertionError):
            await bot.pickfmt(update, SimpleNamespace(args=["1"]))
        self.assertIn("80.00 MB", update.effective_message.reply_text.await_args[0][0])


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


if __name__ == "__main__":
    unittest.main()
