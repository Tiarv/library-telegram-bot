"""Helpers shared by the test files (unittest discovery imports this too)."""
import os
import zipfile

import inpx_common


def add_book_files(inpx_path):
    """Write every record's book file into its container, as a library on disk has them."""
    names = inpx_common.read_inpx_field_names(inpx_path)
    folder = inpx_common.field_index_from_names(names, "FOLDER", inpx_common.DEFAULT_FOLDER_INDEX)
    books = {}
    for inner, line in inpx_common.iter_inpx_lines(inpx_path):
        rec = inpx_common.parse_inpx_record(line, folder, inner)
        if rec:
            books.setdefault(rec["container_relpath"], []).append(rec["inner_book_name"])
    for relpath, members in books.items():
        with zipfile.ZipFile(os.path.join(os.path.dirname(inpx_path), relpath), "w") as zf:
            for member in members:
                zf.writestr(member, "book")
