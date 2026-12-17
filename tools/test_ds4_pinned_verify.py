"""A DeepSeek EXL3 installation that is already there: a whole-looking file must still be the bytes the manifest pins.

Every one of these folders is complete - every pinned file present at its published size - which is exactly the state
in which the setup used to trust them: size and modification time are no proof of what the bytes are, and the n-gram
(Engram) tables of DeepSeek-V4.1-Flash-1214 and the pair Maya's EXL3 quants of 1017 read are two files of the same two
names and the same two sizes to the byte (model-00047-of-00048.safetensors and model-00048-of-00048.safetensors).  A
hard link moves such a file from one model's folder into the other's keeping its time stamps, and the verification
record the setups before v1.2.19 wrote says nothing about what it checked.  So an installation with another model's
tables in it must stop the setup by name before its pack is built or an older pack of it is reused - and an
installation whose bytes are right must cost nothing, because the record that names the accepted digest is believed.
Believed, that is, only while it is a record of *these* bytes: its digest travels with the file's size, its
modification time, the inode's change time and the inode itself, because a file written over a checked one - or
another file of the same length carrying the same stamps - can otherwise take over a check it never earned.

No GPU, no network, no model files: the shards are a few kilobytes each.

python -m unittest tools.test_ds4_pinned_verify
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maya                                                       # noqa: E402  (the setup itself)

TABLE, OTHER = "model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"
SHARD_A, SHARD_B = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
NAMES = ("config.json", "model.safetensors.index.json", SHARD_A, SHARD_B, TABLE, OTHER)
REPO, REV = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw", "40b48425604a06314c4da7c33961719539d16ff0"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def blob(what: str, size: int = 4096) -> bytes:
    """`size` bytes saying what they are: bytes that differ, whatever the words that fill them happen to weigh."""
    return (what.encode() * (size // len(what) + 2))[:size]


class PinnedVerifyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / "models"
        self.d = self.models / "DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"      # (the folder being set up)
        self.donor = self.models / maya.DS4_EXL3["exl3"]["dir"]            # (a 1017 EXL3 folder beside it)
        self.d.mkdir(parents=True)
        self.donor.mkdir(parents=True)
        self.a = type("A", (), {"model_dir": None, "download_model": False, "yes": True})()
        # (this model's files: the tables are as DeepSeek's 1214 repo publishes them)
        self.right = {n: blob(f"the 1214 file of {n}") for n in NAMES}
        self.right["config.json"] = json.dumps({"model_type": "deepseek_v41",
                                               "quantization_config": {"quant_method": "exl3"}}).encode()
        # (the 1017 pair: the same two names, the same two sizes to the byte, other bytes - as in the real repos,
        #  where both pairs are 101,535,150,936 and 101,537,926,640 bytes)
        self.wrong = {n: blob(f"the 1017 table of {n}") for n in (TABLE, OTHER)}
        for n in (TABLE, OTHER):
            self.assertEqual(len(self.right[n]), len(self.wrong[n]))
        self.m = {"about": maya.DS4_1214, "format": "ds4", "repo": REPO, "revision": REV, "folder": "",
                  "files": {n: len(self.right[n]) for n in NAMES},
                  "sha256": {n: sha(self.right[n]) for n in NAMES},
                  "sources": {n: ("deepseek-ai/DeepSeek-V4.1-Flash-1214", REV, "") for n in (TABLE, OTHER)}}
        self.warns, self.reads = [], []
        real_sha = maya.sha256_of

        def counted(p):                                        # (what the check actually read, file by file)
            self.reads.append(p.name)
            return real_sha(p)

        for p in [patch.object(maya, "sha256_of", side_effect=counted), patch.object(maya, "say"),
                  patch.object(maya, "ok"), patch.object(maya, "step"),
                  patch.object(maya, "configs", return_value=[]),          # (never this machine's own configs)
                  patch.object(maya, "rotational", return_value=False),
                  patch.object(maya, "warn", side_effect=self.warns.append)]:
            p.start()
        self.addCleanup(patch.stopall)

    def install(self, files: dict | None = None, record: str = "legacy"):
        """Write an installation: the files given over the default (right) ones, and a verification record for each -
        "legacy" as the setups before v1.2.19 wrote it (its size and modification time, no digest), "digest" as v1.2.19
        did (the digest with its size and modification time, no inode and no change time), "verified" as the setup
        writes it now through maya.remember_verified (the digest with the full identity of those bytes), "other" naming
        another digest, "none" for no record at all.  "verified" names the digest of the bytes that were written,
        wrong ones included, exactly as a check of a damaged folder would have."""
        files = dict(self.right, **(files or {}))
        for n, b in files.items():
            (self.d / n).write_bytes(b)
        if record == "verified":
            for n, b in files.items():
                maya.remember_verified(self.d / n, sha(b))
            return files
        book = {}
        if record != "none":
            for n, b in files.items():
                st = (self.d / n).stat()
                r = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
                if record == "digest":
                    r["sha256"] = self.m["sha256"][n]
                elif record == "other":
                    r["sha256"] = sha(b"checked as something else")
                book[n] = r
            (self.d / maya.VERIFIED).write_text(json.dumps(book), encoding="utf-8")
        return files

    def swap(self, name: str, blob: bytes) -> None:
        """Write other bytes over a file that has been checked, of the same length, and put its modification time back
        exactly: the shape of a folder a copy, a link or a `touch -r` has changed under.  What cannot be put back is
        the inode's change time - and its inode, if the file was replaced rather than written over."""
        p = self.d / name
        assert p.stat().st_size == len(blob)
        st = p.stat()
        p.write_bytes(blob)
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))

    def run_model_step(self):
        """ds4_model_step's answer, with its text returned whatever it says: the files it accepted, or None when the
        setup stopped."""
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                files = maya.ds4_model_step(self.a, self.d, self.m, announce=False)
        except SystemExit:
            return None, out.getvalue()
        return files, out.getvalue()

    def book(self) -> dict:
        return json.loads((self.d / maya.VERIFIED).read_text()) if (self.d / maya.VERIFIED).exists() else {}

    # --- what must stop the setup ---------------------------------------------------------------------------
    def test_complete_install_with_wrong_same_size_engram_shards_stops(self):
        """A 1214 install whose two n-gram tables are the 1017 pair: same names, same sizes to the byte.  Every file
        is whole and the record says it was checked: only the digest says what the bytes are, and the setup stops."""
        self.install({TABLE: self.wrong[TABLE], OTHER: self.wrong[OTHER]})
        files, said = self.run_model_step()
        self.assertIsNone(files, f"the setup went on over another model's tables: {said}")
        self.assertIn(TABLE, said)
        self.assertIn(OTHER, said)
        self.assertIn("not the bytes", said)
        self.assertIn(REPO, said)                             # (which pin the file is measured against)

    def test_the_wrong_file_stays_and_the_pack_is_never_reached(self):
        """Nothing is deleted, replaced or moved to make the run pass, and no pack is built or reused on those bytes."""
        self.install({TABLE: self.wrong[TABLE]})
        before = {n: (self.d / n).read_bytes() for n in NAMES}
        with patch.object(maya, "ds4_pack_step", side_effect=AssertionError("the pack was reached")):
            files, said = self.run_model_step()
        self.assertIsNone(files, f"the pack was reached on other bytes: {said}")
        self.assertEqual(before, {n: (self.d / n).read_bytes() for n in NAMES})   # (untouched, wrong as they were)
        self.assertNotEqual(self.m["sha256"][TABLE], str(self.book().get(TABLE, {}).get("sha256")))
                                                                    # (never remembered as a file that was checked)

    def test_wrong_hardlinked_shard_stops_and_the_donor_is_untouched(self):
        """A weight shard hard-linked in from the folder beside it (its name and size pinned, its bytes another
        quant's): the setup stops on it, and the folder it was linked from keeps its file and its own record."""
        self.install()
        self.donor.joinpath(SHARD_A).write_bytes(blob(f"the 2.9 bpw shard of {SHARD_A}"))
        self.assertEqual((self.donor / SHARD_A).stat().st_size, (self.d / SHARD_A).stat().st_size)
        (self.d / SHARD_A).unlink()
        os.link(self.donor / SHARD_A, self.d / SHARD_A)       # (the way a link moves a file: same times, same inode)
        donor_sha = sha((self.donor / SHARD_A).read_bytes())
        (self.donor / maya.VERIFIED).write_text(json.dumps({"x": {"size": 1}}), encoding="utf-8")
        files, said = self.run_model_step()
        self.assertIsNone(files, f"a foreign shard passed as this model's: {said}")
        self.assertIn(SHARD_A, said)
        self.assertEqual(donor_sha, sha((self.donor / SHARD_A).read_bytes()))     # (the donor's bytes as they were)
        self.assertEqual({"x": {"size": 1}}, json.loads((self.donor / maya.VERIFIED).read_text()))
        self.assertTrue((self.d / SHARD_A).exists())          # (stopped, not deleted)

    def test_the_link_step_names_a_wrong_table_it_leaves_alone(self):
        """The table the folder holds already is the file the model reads: a wrong one of them - what a setup that
        linked by name and size left behind - is named there, left exactly where it is, and stops the model step."""
        self.install({TABLE: self.wrong[TABLE]})
        (self.d / maya.VERIFIED).unlink()                     # (no record: nothing has been checked here)
        maya.ds4_link_engram(self.d, self.m, self.models, {})
        self.assertEqual(self.wrong[TABLE], (self.d / TABLE).read_bytes())        # (left as found)
        self.assertTrue(any(TABLE in w and "not this model's n-gram table" in w for w in self.warns), self.warns)
        files, said = self.run_model_step()
        self.assertIsNone(files, f"the link step's warning went nowhere: {said}")
        self.assertIn(TABLE, said)

    # --- the record of a check: which bytes it was a check of -----------------------------------------------
    def test_replaced_bytes_of_equal_size_and_time_are_not_believed(self):
        """The false pass neither the digest nor the timestamps catch: a file the setup had verified is written over
        with other bytes of the same length, its modification time put back to the ns.  Size and mtime still answer to
        the record - the inode's change time does not - so the file is read again and the folder is stopped by name."""
        self.install(record="verified")
        self.assertIsNotNone(self.run_model_step()[0], "the fast path itself does not hold")
        self.assertEqual([], self.reads, "a believed record still cost a read")
        self.swap(TABLE, self.wrong[TABLE])
        st = (self.d / TABLE).stat()
        was = self.book()[TABLE]
        self.assertEqual((was["size"], was["mtime_ns"]), (st.st_size, st.st_mtime_ns))
                                                    # (a check of size and mtime alone would pass here)
        self.assertNotEqual(was.get("ctime_ns"), st.st_ctime_ns)          # (what gives it away)
        self.assertIsNone(maya.verified_record(self.d / TABLE, self.m["sha256"][TABLE]))
        files, said = self.run_model_step()
        self.assertIsNone(files, f"other bytes inherited a check they never earned: {said}")
        self.assertIn(TABLE, self.reads, "it was not even read")
        self.assertIn(TABLE, said)

    def test_a_file_rewritten_with_its_own_bytes_is_read_back_and_accepted(self):
        """The same, but the bytes are the model's own: read once because the record no longer speaks of these
        bytes, accepted, and believed from then on."""
        self.install(record="verified")
        self.run_model_step()
        self.swap(SHARD_A, self.right[SHARD_A])
        self.reads.clear()
        files, said = self.run_model_step()
        self.assertIsNotNone(files, said)
        self.assertEqual([SHARD_A], self.reads)
        self.reads.clear()
        self.assertIsNotNone(self.run_model_step()[0], "the rewritten record was not believed")
        self.assertEqual([], self.reads)

    def test_another_files_bytes_kept_in_the_same_inode_shape_are_read_back(self):
        """A copy that carries its time stamps is a different inode: not the file the record was written about, so it
        is read again - whatever its size and modification time say."""
        self.install(record="verified")
        self.run_model_step()
        self.reads.clear()
        src = self.d / SHARD_B
        held = self.root / "carried-over"
        held.mkdir()
        shutil.copy2(src, held / SHARD_B)
        os.replace(held / SHARD_B, src)                   # (a different inode, the same bytes, size and times)
        self.assertIsNone(maya.verified_record(src, self.m["sha256"][SHARD_B]))
        files, said = self.run_model_step()
        self.assertIsNotNone(files, said)
        self.assertEqual([SHARD_B], self.reads)

    def test_a_hard_linked_table_keeps_the_fast_path(self):
        """The dedup the installer lives on: a table linked from the folder beside it is the same inode, so the record
        that travels with the link is still a record of these bytes and nothing is read for it twice."""
        (self.donor / TABLE).write_bytes(self.right[TABLE])
        maya.remember_verified(self.donor / TABLE, sha(self.right[TABLE]))
        self.install({OTHER: self.wrong[OTHER]})           # (the other table already here, and the wrong one)
        (self.d / TABLE).unlink()                          # (the one to be linked in is not there yet)
        self.reads.clear()
        maya.ds4_link_engram(self.d, self.m, self.models, {})
        self.assertEqual((self.donor / TABLE).stat().st_ino, (self.d / TABLE).stat().st_ino)     # (a link, no copy)
        self.assertNotIn(TABLE, self.reads, "a record the link step could believe still cost a read")
                                                    # (the table still here has only a legacy record: it is read)
        self.reads.clear()
        files, said = self.run_model_step()
        self.assertIsNone(files, "the wrong table went unseen")            # (the folder still stops on OTHER)
        self.assertNotIn(TABLE, self.reads, "the record that came with the link was not believed")
        self.assertIn(OTHER, self.reads)

    def test_a_record_of_the_digest_but_not_the_file_is_read_back_once(self):
        """v1.2.19's record - the digest, its size and its modification time, no inode and no change time - promises
        less than the setup needs to know it is speaking about these bytes: one pass over the folder, and the fast
        path holds after it."""
        self.install(record="digest")
        files, said = self.run_model_step()
        self.assertIsNotNone(files, said)
        self.assertEqual(sorted(NAMES), sorted(self.reads))
        self.assertEqual(list(maya.MI.file_identity(self.d / TABLE)),
                         [k for k in self.book()[TABLE] if k != "sha256"])     # (rewritten with the whole identity)
        self.reads.clear()
        self.assertIsNotNone(self.run_model_step()[0], "the full record just written was not believed")
        self.assertEqual([], self.reads)

    # --- what must keep working, and cheaply -------------------------------------------------------------
    def test_valid_install_with_cached_verification_reads_nothing(self):
        """The normal case: every record names the digest this manifest pins, so the installation is accepted without
        one byte of it being read."""
        self.install(record="verified")
        files, said = self.run_model_step()
        self.assertIsNotNone(files, said)
        self.assertEqual([], self.reads, "a believed record still cost a read")
        self.assertEqual(len(NAMES), len(files))

    def test_legacy_record_is_read_back_once_then_believed(self):
        """An installation set up before the digest was kept: its files are whole and right, so one pass over them
        proves them and writes the digests; the setup after that one reads nothing."""
        self.install(record="legacy")
        files, said = self.run_model_step()
        self.assertIsNotNone(files, said)
        self.assertEqual(sorted(NAMES), sorted(self.reads))         # (every pinned file, once)
        self.assertEqual({n: self.m["sha256"][n] for n in NAMES},
                         {n: r.get("sha256") for n, r in self.book().items()})
        self.reads.clear()
        again, said = self.run_model_step()
        self.assertIsNotNone(again, said)
        self.assertEqual([], self.reads, "the digest just written was not believed")

    def test_record_of_other_bytes_is_read_back(self):
        """A record naming a digest nobody is asking for is no check: the file is read again, and only the pinned
        bytes are accepted."""
        self.install(record="other")
        files, said = self.run_model_step()
        self.assertIsNotNone(files, said)
        self.assertEqual(sorted(NAMES), sorted(self.reads))
        self.assertEqual(self.m["sha256"][TABLE], self.book()[TABLE]["sha256"])

    def test_a_short_file_is_still_the_downloads_business(self):
        """What is not whole is not this check's to judge: the download is offered, and the step's answer when nothing
        is downloaded stays as it was."""
        self.install({SHARD_B: self.right[SHARD_B][: len(self.right[SHARD_B]) // 2]})
        with patch.object(maya, "offer_download", return_value=False) as off:
            files, said = self.run_model_step()
        self.assertIsNone(files)
        self.assertTrue(off.called, "a short file did not reach the download")
        self.assertEqual([], self.reads, "a short file was hashed instead of fetched")


if __name__ == "__main__":
    unittest.main()
