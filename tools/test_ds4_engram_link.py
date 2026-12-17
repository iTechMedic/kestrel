"""The n-gram (Engram) tables a DeepSeek EXL3 setup hard-links from the DeepSeek folder beside it.

DeepSeek published the tables of DeepSeek-V4.1-Flash-1017 and those of DeepSeek-V4.1-Flash-1214 under the same two file
names and the same two sizes, byte for byte (model-00047-of-00048.safetensors and model-00048-of-00048.safetensors,
101.5 and 101.5 GB): only the contents differ.  A link offered by name and size therefore hands a 1214 installation the
1017 tables - and, until the accepted digest joined the record, it wrote a record there saying they had been checked.
These tests put one pair of tables beside the other and say what may and may not be linked, with no GPU, no network and
no model downloads.

python -m unittest tools.test_ds4_engram_link
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maya                                                       # noqa: E402  (the setup itself)

TABLE, OTHER = "model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class EngramLinkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.models = Path(self.tmp.name) / "models"
        self.held = self.models / maya.DS4_EXL3["exl3"]["dir"]     # (a DeepSeek folder the link searches)
        self.held.mkdir(parents=True)
        self.dst = self.models / "deepseek-1214-exl3"             # (the folder being set up: a 1214 install)
        # (the two models' tables: the same names, the same sizes to the byte, other bytes)
        self.right = {n: f"the 1214 table of {n}".encode() * 8 for n in (TABLE, OTHER)}
        self.wrong = {n: f"the 1017 table of {n}".encode() * 8 for n in (TABLE, OTHER)}
        for n in (TABLE, OTHER):
            self.assertEqual(len(self.right[n]), len(self.wrong[n]))
        self.m = {"sources": {n: ("deepseek-ai/DeepSeek-V4.1-Flash", "main", "") for n in (TABLE, OTHER)},
                  "files": {n: len(self.right[n]) for n in (TABLE, OTHER)},
                  "sha256": {n: sha(self.right[n]) for n in (TABLE, OTHER)}}
        self.warns = []
        for p in [patch.object(maya, "configs", return_value=[]),                  # (never this machine's own configs:
                  patch.object(maya, "say"), patch.object(maya, "ok"),             #  a test must not hash a 100 GB
                  patch.object(maya, "warn", side_effect=self.warns.append)]:      #  table it happens to own)
            p.start()
        self.addCleanup(patch.stopall)

    def hold(self, tables: dict, **record):
        """Write the tables into the folder that offers them, and that folder's record of them when asked: bind=the
        digest the record claims was checked, or only=True for a record of the size and the modification time alone,
        as the setups before v1.2.19 wrote.  Neither asks for: the folder holds the files and says nothing."""
        for n in tables:
            (self.held / n).write_bytes(tables[n])
        if not record:
            return
        bind, only = record.get("bind"), record.get("only")
        book = {}
        for n in tables:
            st = (self.held / n).stat()
            book[n] = dict({"size": st.st_size, "mtime_ns": st.st_mtime_ns},
                           **({} if only else {"sha256": bind(n) if callable(bind) else bind}))
        (self.held / maya.VERIFIED).write_text(json.dumps(book, indent=1), encoding="utf-8")

    def book(self, where: Path) -> dict:
        return json.loads((where / maya.VERIFIED).read_text(encoding="utf-8")) if (where / maya.VERIFIED).is_file() else {}

    def link(self):
        maya.ds4_link_engram(self.dst, self.m, self.models, {})

    def test_the_table_of_the_right_bytes_is_linked_once(self):
        self.hold(self.right)
        self.link()
        for n in (TABLE, OTHER):
            self.assertTrue((self.dst / n).is_file())
            self.assertEqual((self.dst / n).stat().st_ino, (self.held / n).stat().st_ino)     # (a link: no second copy)
            self.assertEqual(self.book(self.dst)[n]["sha256"], self.m["sha256"][n])           # (bound to that digest)
        self.assertEqual(self.book(self.held)[TABLE]["sha256"], self.m["sha256"][TABLE])      # (its own book, its own)
        self.assertEqual(sha((self.held / TABLE).read_bytes()), self.m["sha256"][TABLE])       # (the source unharmed)

    def test_the_other_models_tables_of_the_same_name_and_size_are_not_linked(self):
        """The hazard itself: a 1214 setup beside a 1017 installation, the file names and sizes alike.  Nothing is
        linked, nothing in the folder that holds them is touched, and the reason is said out loud."""
        self.hold(self.wrong, bind=lambda n: sha(self.wrong[n]))   # (a 1017 folder, properly checked as its own)
        self.link()
        for n in (TABLE, OTHER):
            self.assertFalse((self.dst / n).exists(), f"{n}: the other model's table was linked into a 1214 install")
        self.assertEqual(len(self.warns), 2)
        self.assertIn(self.m["sha256"][TABLE][:12], self.warns[0])
        self.assertIn(TABLE, self.warns[0])
        self.assertEqual(self.book(self.held)[TABLE]["sha256"], sha(self.wrong[TABLE]))       # (still its own record)

    def test_a_record_of_size_and_time_only_does_not_open_the_door(self):
        """A record as the setups before v1.2.19 wrote it: the size and the modification time, no digest.  The table is
        the other model's - same name, same size, the record's time stamps still true - and it is still not linked."""
        self.hold(self.wrong, only=True)                           # (the size and the time, no digest: v1.2.18's book)
        self.link()
        for n in (TABLE, OTHER):
            self.assertFalse((self.dst / n).exists())

    def test_a_record_bound_to_another_digest_is_still_verified(self):
        """The other way round: the right table under a record that names a different digest (an old one, or one that
        travelled with a copy).  It is hashed again, found to be the file the manifest pins, and linked."""
        self.hold(self.right, bind=lambda n: sha(self.wrong[n]))    # (the right bytes under the other file's record)
        self.link()
        for n in (TABLE, OTHER):
            self.assertTrue((self.dst / n).is_file())
            self.assertEqual(self.book(self.dst)[n]["sha256"], self.m["sha256"][n])

    def test_a_file_already_in_the_place_is_left_and_is_not_taken_on_trust(self):
        """The setup does not overwrite what the destination holds already (the download step notices that); what
        matters here is that the file there, with a stale record beside it, is not reported as checked."""
        self.dst.mkdir(parents=True)
        for n in (TABLE, OTHER):
            (self.dst / n).write_bytes(self.wrong[n])
        (self.dst / maya.VERIFIED).write_text(json.dumps(
            {n: {"size": len(self.wrong[n]), "mtime_ns": (self.dst / n).stat().st_mtime_ns} for n in (TABLE, OTHER)},
            indent=1), encoding="utf-8")
        self.link()
        with patch.object(maya, "say"):
            for n in (TABLE, OTHER):
                self.assertFalse(maya.sha256_checked(self.dst / n, self.m["sha256"][n]))
                self.assertEqual((self.dst / n).read_bytes(), self.wrong[n])                  # (nobody rewrote it)

    def test_only_the_table_that_is_missing_is_linked(self):
        self.hold(self.right)
        self.dst.mkdir(parents=True)
        (self.dst / TABLE).write_bytes(self.right[TABLE])          # (downloaded already: left as it is)
        keep = (self.dst / TABLE).stat().st_ino
        self.link()
        self.assertEqual((self.dst / TABLE).stat().st_ino, keep)
        self.assertEqual((self.dst / OTHER).stat().st_ino, (self.held / OTHER).stat().st_ino)


if __name__ == "__main__":
    unittest.main()
