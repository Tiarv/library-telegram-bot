"""Run with: python3 -m unittest"""
import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

import aa_fallback


def completed(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr)


MD5 = "0123456789abcdef0123456789abcdef"


class Search(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(aa_fallback, "SWARMHOLLER_DIR", "/sw")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_off_or_failing_tool_answers_none(self):
        with mock.patch.object(aa_fallback, "SWARMHOLLER_DIR", None):
            self.assertIsNone(aa_fallback.search("lem"))
        with mock.patch.object(aa_fallback, "_run_swarmholler",
                               side_effect=subprocess.TimeoutExpired("c", 1)):
            self.assertIsNone(aa_fallback.search("lem"))
        with mock.patch.object(aa_fallback, "_run_swarmholler",
                               return_value=completed(stderr="boom", returncode=2)):
            self.assertIsNone(aa_fallback.search("lem"))
        with mock.patch.object(aa_fallback, "_run_swarmholler",
                               return_value=completed(stdout="not json")):
            self.assertIsNone(aa_fallback.search("lem"))

    def test_only_downloadable_hits_are_kept(self):
        rows = [
            {"md5": MD5, "source_id": "zlib:1", "title": "Solaris", "author": "Lem",
             "year": "1961", "lang": "en", "format": "epub", "btih": "abc"},
            {"md5": MD5, "source_id": "zlib:1", "btih": "abc"},  # duplicate md5
            {"md5": "f" * 32, "source_id": "zlib:2", "title": "No release"},  # no btih
            {"source_id": "zlib:3", "btih": "abc"},  # no md5
            {"md5": "e" * 32, "download_id": "zlib:9", "source_id": "zlib:4",
             "title": "t" * 500, "btih": "abc"},
        ]
        with mock.patch.object(aa_fallback, "_run_swarmholler",
                               return_value=completed(stdout=json.dumps(rows))):
            hits = aa_fallback.search("lem solaris")
        self.assertEqual([h["md5"] for h in hits], [MD5, "e" * 32])
        # download_id is what --get wants; fields are bounded
        self.assertEqual(hits[1]["source_id"], "zlib:9")
        self.assertEqual(len(hits[1]["title"]), 200)

    def test_the_query_keeps_the_bots_rules_on_a_word_engine(self):
        # stems need the FTS prefix star, '-word' must not reach the engine
        # as a positive token, and a negative-only query answers nothing
        with mock.patch.object(aa_fallback, "_run_swarmholler",
                               return_value=completed(stdout="[]")) as run:
            aa_fallback.search("Лем solaris* -russian")
        run.assert_called_once_with(
            ["--json", "-n", str(aa_fallback.RESULTS_PER_QUERY), "лем* solaris*"], 120)
        with mock.patch.object(aa_fallback, "_run_swarmholler",
                               return_value=completed(stdout="[]")) as run:
            self.assertEqual(aa_fallback.search("-only -negatives"), [])
        run.assert_not_called()

    def test_negative_words_exclude_hits(self):
        rows = [
            {"md5": MD5, "source_id": "zlib:1", "btih": "x",
             "title": "Solaris", "author": "Lem, Stanislaw"},
            {"md5": "e" * 32, "source_id": "zlib:2", "btih": "x",
             "title": "Solaris", "author": "Lem, Stanislaw (Russian edition)"},
        ]
        with mock.patch.object(aa_fallback, "_run_swarmholler",
                               return_value=completed(stdout=json.dumps(rows))):
            hits = aa_fallback.search("solaris -russian")
        self.assertEqual([h["md5"] for h in hits], [MD5])


class Fetch(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(aa_fallback, "SWARMHOLLER_DIR", "/sw")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.job = {"md5": MD5, "source_id": "zlib:1"}

    def test_success_returns_the_verified_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            book = os.path.join(tmp, f"{MD5}.epub")
            open(book, "w").close()
            with mock.patch.object(aa_fallback, "DOWNLOADS", tmp), \
                    mock.patch.object(aa_fallback, "_run_swarmholler",
                                      return_value=completed(stdout=f"Verified {book}\n")):
                self.assertEqual(aa_fallback.fetch(self.job), book)

    def test_failure_raises_the_last_stderr_line(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(aa_fallback, "DOWNLOADS", tmp), \
                mock.patch.object(aa_fallback, "_run_swarmholler", return_value=completed(
                    stderr="usage: swarmholler\nswarmholler: error: Transfer timed out.",
                    returncode=2)):
            with self.assertRaisesRegex(RuntimeError, "Transfer timed out"):
                aa_fallback.fetch(self.job)

    def test_a_timeout_dump_becomes_a_readable_reason(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(aa_fallback, "DOWNLOADS", tmp), \
                mock.patch.object(aa_fallback, "_run_swarmholler", return_value=completed(
                    stderr="usage: swarmholler\nswarmholler: error: Command "
                           "'[aria2c, --select-file=1419, …]' timed out after 600 seconds",
                    returncode=2)):
            with self.assertRaisesRegex(RuntimeError, "did not finish in time"):
                aa_fallback.fetch(self.job)

    def test_a_book_fetched_before_is_returned_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            book = os.path.join(tmp, f"{MD5}.epub")
            open(book, "w").close()
            with mock.patch.object(aa_fallback, "DOWNLOADS", tmp), \
                    mock.patch.object(aa_fallback, "_run_swarmholler", return_value=completed(
                        stderr=f"RuntimeError: Already exists: {book}", returncode=1)):
                self.assertEqual(aa_fallback.fetch(self.job), book)


class Queue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(aa_fallback, "JOBS_PATH",
                                    os.path.join(self.tmp.name, "jobs.json"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def job(self, user=7, title="book"):
        return {"md5": MD5, "source_id": "zlib:1", "title": title,
                "author": "", "ext": "epub", "chat_id": 1, "user_id": user}

    def test_round_trip_and_order(self):
        with mock.patch.object(aa_fallback, "MAX_JOBS", 2):
            self.assertIsNone(aa_fallback.enqueue(self.job(title="a")))
            self.assertIsNone(aa_fallback.enqueue(self.job(user=8, title="b")))
            self.assertEqual(aa_fallback.take()["title"], "a")
            self.assertEqual(aa_fallback.take()["title"], "a")  # stays until done()
            aa_fallback.done(self.job(title="a"))
            self.assertEqual(aa_fallback.take()["title"], "b")

    def test_caps(self):
        with mock.patch.object(aa_fallback, "MAX_JOBS_PER_USER", 1), \
                mock.patch.object(aa_fallback, "MAX_JOBS", 2):
            self.assertIsNone(aa_fallback.enqueue(self.job()))
            self.assertEqual(aa_fallback.enqueue(self.job(title="x")), "user_full")
            self.assertIsNone(aa_fallback.enqueue(self.job(user=8)))
            self.assertEqual(aa_fallback.enqueue(self.job(user=9)), "full")
            self.assertEqual(aa_fallback.take()["title"], "book")

    def test_a_damaged_file_starts_an_empty_queue(self):
        with open(aa_fallback.JOBS_PATH, "w") as f:
            f.write("{nope")
        self.assertEqual(aa_fallback.take(), None)
        self.assertIsNone(aa_fallback.enqueue(self.job()))
        self.assertEqual(aa_fallback.take()["title"], "book")


if __name__ == "__main__":
    unittest.main()
