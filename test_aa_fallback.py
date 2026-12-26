"""Run with: python3 -m unittest"""
import io
import json
import os
import subprocess
import tempfile
import time
import unittest
from unittest import mock

import aa_fallback


def completed(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr)


MD5 = "0123456789abcdef0123456789abcdef"


def isolated_health(case, path="/nope/aa_swarm_health.json"):
    """Keep the seeder cache away from the developer's real one (and the
    network): point HEALTH_PATH somewhere empty and reset the memo."""
    for patcher in (
        mock.patch.object(aa_fallback, "HEALTH_PATH", path),
        mock.patch.object(aa_fallback, "_HEALTH", None),
    ):
        patcher.start()
        case.addCleanup(patcher.stop)


class Search(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(aa_fallback, "SWARMHOLLER_DIR", "/sw")
        patcher.start()
        self.addCleanup(patcher.stop)
        isolated_health(self)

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

    def test_hits_carry_the_torrent_and_its_live_seeders(self):
        rows = [
            {"md5": MD5, "source_id": "zlib:1", "title": "Solaris",
             "author": "Lem", "btih": "AB12"},
            {"md5": "e" * 32, "source_id": "zlib:2", "title": "Other",
             "author": "X", "btih": "ZZ99"},
        ]
        with mock.patch.object(aa_fallback, "_run_swarmholler",
                               return_value=completed(stdout=json.dumps(rows))), \
                mock.patch.object(aa_fallback, "_HEALTH", {"ab12": 3}):
            hits = aa_fallback.search("solaris")
        self.assertEqual(hits[0]["btih"], "AB12")
        self.assertEqual(hits[0]["seeds"], 3)
        self.assertNotIn("seeds", hits[1])  # unknown torrent: no guess


class Fetch(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(aa_fallback, "SWARMHOLLER_DIR", "/sw")
        patcher.start()
        self.addCleanup(patcher.stop)
        isolated_health(self)
        # fetch() may refresh a stale cache; not in tests.
        patcher = mock.patch.object(aa_fallback, "_refresh_if_stale")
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

    def test_a_dead_swarm_fails_fast_without_a_transfer(self):
        self.job["btih"] = "DEADBEEF"
        with mock.patch.object(aa_fallback, "_HEALTH", {"deadbeef": 0}), \
                mock.patch.object(aa_fallback, "_run_swarmholler") as run:
            with self.assertRaisesRegex(RuntimeError, "no seeders"):
                aa_fallback.fetch(self.job)
        run.assert_not_called()

    def test_a_live_or_unknown_swarm_still_transfers(self):
        self.job["btih"] = "DEADBEEF"
        for health in ({"deadbeef": 2}, {}):  # alive; scrape lacks it
            with tempfile.TemporaryDirectory() as tmp:
                book = os.path.join(tmp, f"{MD5}.epub")
                open(book, "w").close()
                with mock.patch.object(aa_fallback, "_HEALTH", health), \
                        mock.patch.object(aa_fallback, "DOWNLOADS", tmp), \
                        mock.patch.object(aa_fallback, "_run_swarmholler",
                                          return_value=completed(stdout=f"Verified {book}\n")):
                    self.assertEqual(aa_fallback.fetch(self.job), book)


class Health(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "health.json")
        isolated_health(self, self.path)

    def test_the_cache_file_answers_seed_counts(self):
        with open(self.path, "w") as f:
            json.dump({"AB12": 3}, f)
        self.assertEqual(aa_fallback.seeders("ab12"), 3)
        self.assertEqual(aa_fallback.seeders("AB12"), 3)
        self.assertIsNone(aa_fallback.seeders("zz"))

    def test_refresh_writes_the_compact_cache(self):
        payload = io.BytesIO(json.dumps({"rows": [
            {"btih": "AB12", "live_seeders": 3},
            {"btih": "CD34"},
        ]}).encode())
        with mock.patch("urllib.request.urlopen") as up:
            up.return_value.__enter__.return_value = payload
            aa_fallback.refresh_health()
        with open(self.path) as f:
            self.assertEqual(json.load(f), {"ab12": 3, "cd34": 0})
        self.assertEqual(aa_fallback.seeders("AB12"), 3)

    def test_a_failed_refresh_keeps_the_old_cache(self):
        with open(self.path, "w") as f:
            json.dump({"ab12": 3}, f)
        with mock.patch("urllib.request.urlopen", side_effect=OSError("down")):
            aa_fallback.refresh_health()  # must not raise
        self.assertEqual(aa_fallback.seeders("ab12"), 3)

    def test_only_a_stale_cache_is_refreshed(self):
        with mock.patch.object(aa_fallback, "refresh_health") as refresh:
            aa_fallback._refresh_if_stale()  # no cache file at all yet
            refresh.assert_called_once()
        open(self.path, "w").close()  # fresh mtime
        with mock.patch.object(aa_fallback, "refresh_health") as refresh:
            aa_fallback._refresh_if_stale()
            refresh.assert_not_called()


class Downloads(unittest.TestCase):
    def test_only_old_leftovers_are_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            keep = os.path.join(tmp, "fresh.epub")
            old = os.path.join(tmp, "half-fetched.epub")
            stale = os.path.join(tmp, "control.aria2")
            dead_dir = os.path.join(tmp, ".swarmholler-killed")
            live_dir = os.path.join(tmp, ".swarmholler-live")
            for path in (keep, old, stale):
                open(path, "w").close()
            for path in (dead_dir, live_dir):
                os.mkdir(path)
                open(os.path.join(path, "piece"), "w").close()
            age = time.time() - aa_fallback.DOWNLOADS_MAX_AGE - 3600
            for path in (old, stale):
                os.utime(path, (age, age))
            os.utime(dead_dir, (age, age))
            with mock.patch.object(aa_fallback, "DOWNLOADS", tmp):
                aa_fallback.cleanup_downloads()
            self.assertTrue(os.path.exists(keep))
            self.assertFalse(os.path.exists(old))
            self.assertFalse(os.path.exists(stale))
            self.assertFalse(os.path.exists(dead_dir))  # abandoned tool workdir
            self.assertTrue(os.path.exists(live_dir))   # a young one stays

    def test_a_missing_directory_is_fine(self):
        with mock.patch.object(aa_fallback, "DOWNLOADS", "/nope"):
            aa_fallback.cleanup_downloads()  # must not raise


class Tool(unittest.TestCase):
    """The swarmholler runner itself, with a real subprocess."""

    def _fake_checkout(self, tmp):
        """A checkout whose 'swarmholler' is a Python script (the runner
        executes it with the venv python, or this one)."""
        path = os.path.join(tmp, "swarmholler")
        with open(path, "w") as f:
            f.write(self.script)
        return path

    def test_output_and_returncode_come_back(self):
        self.script = ("import sys\n"
                       "print('out')\n"
                       "sys.stderr.write('err\\n')\n"
                       "sys.exit(3)\n")
        with tempfile.TemporaryDirectory() as tmp:
            self._fake_checkout(tmp)
            with mock.patch.object(aa_fallback, "SWARMHOLLER_DIR", tmp):
                proc = aa_fallback._run_swarmholler([], 30)
        self.assertEqual((proc.returncode, proc.stdout, proc.stderr),
                         (3, "out\n", "err\n"))

    def test_a_wedged_run_kills_its_process_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            # a child that outlives the tool unless its group is killed
            pidfile = os.path.join(tmp, "child.pid")
            self.script = ("import subprocess, sys, time\n"
                           "p = subprocess.Popen(['sleep', '60'])\n"
                           f"open({pidfile!r}, 'w').write(str(p.pid))\n"
                           "time.sleep(60)\n")
            self._fake_checkout(tmp)
            with mock.patch.object(aa_fallback, "SWARMHOLLER_DIR", tmp):
                with self.assertRaises(subprocess.TimeoutExpired):
                    aa_fallback._run_swarmholler([], 1)
            with open(pidfile) as f:
                pid = int(f.read())
        for _ in range(50):  # reaped by init, or at least a zombie
            try:
                with open(f"/proc/{pid}/stat") as f:
                    if f.read().split(") ")[1][0] == "Z":
                        break
            except (FileNotFoundError, ProcessLookupError):
                break
            time.sleep(0.05)
        else:
            os.kill(pid, 9)
            self.fail("the tool's child survived the timeout")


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

    def test_a_read_error_propagates_and_never_saves(self):
        self.assertIsNone(aa_fallback.enqueue(self.job()))
        with mock.patch.object(aa_fallback, "_load_jobs", side_effect=OSError("EIO")), \
                mock.patch.object(aa_fallback, "_save_jobs") as save:
            with self.assertRaises(OSError):
                aa_fallback.take()
            with self.assertRaises(OSError):
                aa_fallback.done(self.job())
        save.assert_not_called()
        self.assertEqual(aa_fallback.take()["title"], "book")  # queue intact

    def test_user_jobs_and_cancel(self):
        aa_fallback.enqueue({**self.job(), "title": "a"})
        aa_fallback.enqueue({**self.job(user=8), "title": "b"})
        aa_fallback.enqueue({**self.job(), "title": "c"})
        mine = aa_fallback.user_jobs(7)
        self.assertEqual([j["title"] for j in mine], ["a", "c"])  # only own, in order
        # the job being fetched is not listed (it cannot be cancelled)
        self.assertEqual([j["title"] for j in aa_fallback.user_jobs(7, active=mine[0])],
                         ["c"])
        self.assertTrue(aa_fallback.cancel(mine[0]))
        self.assertFalse(aa_fallback.cancel(mine[0]))  # no longer there
        self.assertEqual([j["title"] for j in aa_fallback.user_jobs(7)], ["c"])
        self.assertEqual(aa_fallback.take()["title"], "b")  # other user untouched


if __name__ == "__main__":
    unittest.main()
