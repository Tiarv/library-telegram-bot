"""Run with: python3 -m unittest"""
import os
import tempfile
import unittest
import zipfile
from unittest import mock

import generate_catalog as gc

RECORD = "\x04".join(
    ["Lem", "sf", "Solaris", "", "", "100", "1", "100", "0", "fb2", "2020-01-01",
     "", "fb2-000001-000200.zip", "ru"]
) + "\r\n"


class FailedRunKeepsOldCatalog(unittest.TestCase):
    def test_failed_run_keeps_old_catalog(self):
        with tempfile.TemporaryDirectory() as base:
            cache = os.path.join(base, "cache")
            inpx = os.path.join(base, "lib.inpx")
            with zipfile.ZipFile(inpx, "w") as zf:
                zf.writestr("a.inp", RECORD)
            with open(os.path.join(base, "bot.conf"), "w") as f:
                f.write(f"[bot]\ninpx_files = {inpx}\n")

            with mock.patch.multiple(
                gc,
                BASE_DIR=base,
                CACHE_DIR=cache,
                CATALOG_META_PATH=os.path.join(cache, "catalog_meta.json"),
            ):
                gc.main()
                good = sorted(os.listdir(cache))
                self.assertEqual(len(good), 2)  # one part + metadata

                # The library changes, and the next run cannot write its part.
                with zipfile.ZipFile(inpx, "a") as zf:
                    zf.writestr("b.inp", RECORD)
                with mock.patch.object(gc.os, "replace", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        gc.main()

                # Old catalog untouched, nothing left behind by the failed run.
                self.assertEqual(sorted(os.listdir(cache)), good)
                self.assertEqual(gc.load_catalog_meta()["parts"], [good[0]])


if __name__ == "__main__":
    unittest.main()
