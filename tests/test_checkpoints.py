from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import average_checkpoints
import torch
from average_checkpoints import average_checkpoints as average
from safetensors import safe_open
from safetensors.torch import save_file
from training_state import keep_recent_checkpoint

META = {"run_contract_sha256": "abc", "model_family": "nllb", "direction": "f2e"}


def write_resume(path: Path, step: int) -> None:
    """A stand-in restart checkpoint: weights, tokenizer file, optimizer state."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.safetensors").write_bytes(f"weights-{step}".encode())
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (path / "trainer_state.pt").write_bytes(b"optimizer")


def recent_steps(root: Path) -> list[str]:
    return sorted(path.name for path in (root / "recent").iterdir())


class RecentCheckpointTests(unittest.TestCase):
    def test_keeps_last_n_without_optimizer_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for step in range(10000, 80000, 10000):
                write_resume(root / "resume", step)
                keep_recent_checkpoint(root / "resume", root / "recent", 3, step, META)
            self.assertEqual(recent_steps(root), ["step-050000", "step-060000", "step-070000"])
            newest = root / "recent" / "step-070000"
            self.assertEqual((newest / "model.safetensors").read_bytes(), b"weights-70000")
            self.assertFalse((newest / "trainer_state.pt").exists())
            metadata = json.loads((newest / "experiment_metadata.json").read_text())
            self.assertEqual((metadata["step"], metadata["kind"]), (70000, "recent"))

    def test_survives_resume_without_losing_or_duplicating(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for step in (10000, 20000, 30000):
                write_resume(root / "resume", step)
                keep_recent_checkpoint(root / "resume", root / "recent", 3, step, META)
            # Preempted after saving resume/ for step 40000 but before keeping it.
            write_resume(root / "resume", 40000)
            # The resumed run re-keeps the resume step, then continues.
            keep_recent_checkpoint(root / "resume", root / "recent", 3, 40000, META)
            self.assertEqual(recent_steps(root), ["step-020000", "step-030000", "step-040000"])
            keep_recent_checkpoint(root / "resume", root / "recent", 3, 40000, META)
            self.assertEqual(recent_steps(root), ["step-020000", "step-030000", "step-040000"])
            write_resume(root / "resume", 50000)
            keep_recent_checkpoint(root / "resume", root / "recent", 3, 50000, META)
            self.assertEqual(recent_steps(root), ["step-030000", "step-040000", "step-050000"])

    def test_pruning_ignores_directories_it_did_not_create(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "recent" / "step-000001").mkdir(parents=True)
            (root / "recent" / "step-000001" / "notes.txt").write_text("mine", encoding="utf-8")
            (root / "recent" / "other").mkdir()
            for step in (10000, 20000):
                write_resume(root / "resume", step)
                keep_recent_checkpoint(root / "resume", root / "recent", 1, step, META)
            self.assertEqual(recent_steps(root), ["other", "step-000001", "step-020000"])

    def test_zero_keeps_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_resume(root / "resume", 10000)
            keep_recent_checkpoint(root / "resume", root / "recent", 0, 10000, META)
            self.assertFalse((root / "recent").exists())


def write_model(path: Path, step: int, values: list[float], meta: dict | None = None, tokenizer: str = "{}") -> None:
    path.mkdir(parents=True)
    save_file(
        {
            "shared.weight": torch.tensor(values, dtype=torch.float32),
            "half.weight": torch.tensor(values, dtype=torch.bfloat16),
            "ids": torch.tensor([step, 7]),
        },
        str(path / "model.safetensors"),
        metadata={"format": "pt"},
    )
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "tokenizer.json").write_text(tokenizer, encoding="utf-8")
    record = {**(meta or META), "step": step, "kind": "recent", "best_value": 1.0}
    (path / "experiment_metadata.json").write_text(json.dumps(record), encoding="utf-8")


class AverageCheckpointTests(unittest.TestCase):
    def test_elementwise_mean_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_model(root / "a", 10000, [1.0, 2.0])
            write_model(root / "b", 20000, [3.0, 6.0])
            metadata = average(
                [root / "a", root / "b"],
                root / "out",
            )
            with safe_open(root / "out" / "model.safetensors", framework="pt") as handle:
                self.assertEqual(handle.get_tensor("shared.weight").tolist(), [2.0, 4.0])
                half = handle.get_tensor("half.weight")
                self.assertEqual(half.dtype, torch.bfloat16)
                self.assertEqual(half.tolist(), [2.0, 4.0])
                self.assertEqual(handle.get_tensor("ids").tolist(), [10000, 7])
            self.assertEqual([item["step"] for item in metadata["sources"]], [10000, 20000])
            written = json.loads((root / "out" / "experiment_metadata.json").read_text())
            self.assertEqual(written["kind"], "averaged")
            self.assertEqual(written["run_contract_sha256"], "abc")
            self.assertNotIn("best_value", written)
            self.assertNotIn("step", written)
            self.assertTrue((root / "out" / "tokenizer.json").is_file())
            self.assertTrue((root / "out" / "config.json").is_file())

    def test_writes_shards_with_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_model(root / "a", 1, [1.0, 2.0])
            write_model(root / "b", 2, [3.0, 4.0])
            original = average_checkpoints.SHARD_BYTES
            average_checkpoints.SHARD_BYTES = 8
            try:
                average([root / "a", root / "b"], root / "out")
            finally:
                average_checkpoints.SHARD_BYTES = original
            index = json.loads((root / "out" / "model.safetensors.index.json").read_text())
            self.assertEqual(set(index["weight_map"]), {"shared.weight", "half.weight", "ids"})
            for shard in set(index["weight_map"].values()):
                self.assertTrue((root / "out" / shard).is_file())
            self.assertFalse(list((root / "out").glob("*.tmp")))

    def test_refuses_mismatched_contract_tokenizer_and_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_model(root / "a", 1, [1.0, 2.0])
            write_model(root / "b", 2, [3.0, 4.0], meta={**META, "run_contract_sha256": "other"})
            write_model(root / "c", 3, [3.0, 4.0], tokenizer='{"x": 1}')
            with self.assertRaises(SystemExit):
                average([root / "a", root / "b"], root / "out1")
            with self.assertRaises(SystemExit):
                average([root / "a", root / "c"], root / "out2")
            with self.assertRaises(SystemExit):
                average([root / "a"], root / "out3")
            (root / "busy").mkdir()
            (root / "busy" / "file").write_text("x", encoding="utf-8")
            with self.assertRaises(SystemExit):
                average([root / "a", root / "a"], root / "busy")
            self.assertFalse((root / "out1" / "model.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
