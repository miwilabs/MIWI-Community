import ast
from contextlib import closing
import hashlib
from pathlib import Path
import tempfile
import unittest

from core.infinite_cortex import InfiniteCortex
from core.revisions import Revisions
from research.motion.prepare import prepare

ROOT = Path(__file__).resolve().parents[1]


class TestHistory(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "notes.db"
        self.db = InfiniteCortex(self.path)
        self.log = Revisions(self.db, "water")

    def test_round_trip(self):
        first = self.log.apply((0, ""), {"seed": 42}, approved=True)
        second = self.log.apply(first, {"seed": 137}, approved=True)
        reverted = self.log.undo(second, approved=True)
        self.assertEqual(reverted, (3, first[1]))
        self.assertEqual(Revisions(InfiniteCortex(self.path), "water").current(), {"seed": 42})
        self.assertIsNone(Revisions(self.db, "sky").current())
        with self.assertRaises(ValueError):
            self.log.apply(first, {"seed": 256}, approved=True)
        self.assertEqual(self.log.undo(reverted, approved=True), (4, ""))
        self.assertEqual(self.log.verify(), 4)

    def test_safe_defaults(self):
        with self.assertRaises(PermissionError):
            self.log.apply(self.log.state(), {})
        with self.assertRaises(ValueError):
            self.log.apply(self.log.state(), {"x": float("nan")}, approved=True)
        with self.assertRaises(ValueError):
            self.log.undo(self.log.state(), approved=True)
        with self.assertRaises(ValueError):
            self.log.apply(self.log.state(), {"payload": "x"*65536}, approved=True)
        self.assertEqual(self.log.state(), (0, ""))

    def test_corrupt_object(self):
        self.log.apply(self.log.state(), {"seed": 42}, approved=True)
        with closing(self.db._conn()) as c, c:
            c.execute("UPDATE revision_objects SET body=?", (b"{}",))
        with self.assertRaises(ValueError):
            self.log.verify()
        with self.assertRaises(ValueError):
            self.log.current()

    def test_corrupt_receipt(self):
        self.log.apply(self.log.state(), {"seed": 42}, approved=True)
        with closing(self.db._conn()) as c, c:
            c.execute("UPDATE revision_log SET receipt='invalid'")
        with self.assertRaises(ValueError):
            self.log.verify()


class TestTraining(unittest.TestCase):
    def test_index_bounds(self):
        # lossgrad processes ten logits per row, headgrad processes the last position only.
        src = ROOT / "research/ascension-v0.1.0/Backprop/Engine/engine.py"
        calls = {c.args[0].value: ast.unparse(c.args[1]) for c in ast.walk(ast.parse(src.read_bytes()))
                 if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "run"
                 and isinstance(c.args[0], ast.Constant)}
        self.assertEqual(calls["head"], "B * 10")
        self.assertEqual(calls["lossgrad"], "B")
        self.assertEqual(calls["headgrad"], "B * D")

    def test_offline_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "motion"
            prepare(path)
            files = sorted(path.glob("*.bvh"))
            self.assertEqual(len(files), 3)
            self.assertEqual(len({hashlib.sha256(f.read_bytes()).digest() for f in files}), 3)
            for f in files:
                records = f.read_text().splitlines()[1:]
                self.assertEqual(len(records), 96)
                self.assertTrue(all(len(row.split()) == 96 for row in records))
            with self.assertRaises(FileExistsError):
                prepare(path)
