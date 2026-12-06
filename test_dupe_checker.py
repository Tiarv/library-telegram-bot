"""Run with: python3 -m unittest"""
import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
import zipfile
from unittest import mock

# The script is dupe-checker.py (hyphen), so it needs an explicit load.
_spec = importlib.util.spec_from_file_location(
    "dupe_checker",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dupe-checker.py"),
)
dupe_checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dupe_checker)


def record(title, deleted="0"):
    return (
        "\x04".join(
            ["Lem", "sf", title, "", "", "100", "1", "100", deleted, "fb2"]
        )
        + "\r\n"
    )


class Duplicates(unittest.TestCase):
    def test_exact_duplicate_across_index_files_is_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            inpx = os.path.join(tmp, "lib.inpx")
            with zipfile.ZipFile(inpx, "w") as zf:
                zf.writestr("a.inp", record("Solaris") + record("Eden"))
                zf.writestr("b.inp", record("Solaris"))  # same fields again
            conf = os.path.join(tmp, "bot.conf")
            with open(conf, "w") as f:
                f.write(f"[bot]\ninpx_files = {inpx}\n")

            with mock.patch.object(dupe_checker, "BASE_DIR", tmp):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(dupe_checker.check_duplicates(), 0)

        self.assertIn("Total exact duplicate records: 1", out.getvalue())
        self.assertNotIn("Eden", out.getvalue())  # the differing record is not a dupe

    def test_deleted_records_are_not_reported(self):
        # Duplicate DEL=1 records are invisible to the bot's search and
        # to the catalog export; the diagnostic must ignore them too.
        with tempfile.TemporaryDirectory() as tmp:
            inpx = os.path.join(tmp, "lib.inpx")
            with zipfile.ZipFile(inpx, "w") as zf:
                zf.writestr(
                    "a.inp", record("Solaris", deleted="1") + record("Solaris", deleted="1")
                )
            conf = os.path.join(tmp, "bot.conf")
            with open(conf, "w") as f:
                f.write(f"[bot]\ninpx_files = {inpx}\n")

            with mock.patch.object(dupe_checker, "BASE_DIR", tmp):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(dupe_checker.check_duplicates(), 0)

        self.assertIn("Total exact duplicate records: 0", out.getvalue())


if __name__ == "__main__":
    unittest.main()
