#!/usr/bin/env python3
"""Average the weights of several checkpoints from one training run."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from mt_common import write_json
from safetensors import safe_open
from safetensors.torch import save_file

SHARD_BYTES = 5 * 2**30
WEIGHT_INDEX = "model.safetensors.index.json"
# Metadata fields that describe one checkpoint, not the run.
SOURCE_ONLY_FIELDS = {"step", "kind", "validation", "best_metric", "best_value", "best_step", "planned_steps"}


def is_weight_file(path: Path) -> bool:
    return path.suffix == ".safetensors" or path.name == WEIGHT_INDEX


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def support_files(directory: Path) -> dict[str, str]:
    """Hashes of config and tokenizer files, which must match across checkpoints."""
    return {
        path.name: file_digest(path)
        for path in sorted(directory.iterdir())
        if path.is_file() and not is_weight_file(path) and path.name != "experiment_metadata.json"
    }


def read_metadata(directory: Path) -> dict:
    path = directory / "experiment_metadata.json"
    if not path.is_file():
        raise SystemExit(f"Checkpoint has no experiment metadata: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def tensor_locations(directory: Path) -> dict[str, Path]:
    index = directory / WEIGHT_INDEX
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return {name: directory / shard for name, shard in weight_map.items()}
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"Checkpoint has no safetensors weights: {directory}")
    locations: dict[str, Path] = {}
    for file in files:
        with safe_open(file, framework="pt") as handle:
            locations.update(dict.fromkeys(handle.keys(), file))
    return locations


def check_compatible(directories: list[Path]) -> list[dict]:
    metadata = [read_metadata(directory) for directory in directories]
    contract = metadata[0].get("run_contract_sha256")
    if not contract:
        raise SystemExit(f"Checkpoint metadata has no run contract hash: {directories[0]}")
    reference = support_files(directories[0])
    for directory, record in zip(directories[1:], metadata[1:], strict=True):
        if record.get("run_contract_sha256") != contract:
            raise SystemExit(f"Run contract differs from {directories[0]}: {directory}")
        if support_files(directory) != reference:
            raise SystemExit(f"Tokenizer or config files differ from {directories[0]}: {directory}")
    return metadata


class ShardWriter:
    """Write tensors to size-limited shards as they arrive, so only one shard is in memory."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self.pending: dict[str, torch.Tensor] = {}
        self.pending_bytes = 0
        self.shard_of: dict[str, int] = {}
        self.count = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        size = tensor.numel() * tensor.element_size()
        if self.pending and self.pending_bytes + size > SHARD_BYTES:
            self.flush()
        self.pending[name] = tensor.contiguous()
        self.pending_bytes += size
        self.shard_of[name] = self.count

    def flush(self) -> None:
        if self.pending:
            save_file(self.pending, str(self.output / f"shard-{self.count:05d}.tmp"), metadata={"format": "pt"})
            self.pending = {}
            self.pending_bytes = 0
            self.count += 1

    def finish(self) -> None:
        self.flush()
        if self.count == 1:
            (self.output / "shard-00000.tmp").replace(self.output / "model.safetensors")
            return
        names = [f"model-{index + 1:05d}-of-{self.count:05d}.safetensors" for index in range(self.count)]
        for index, name in enumerate(names):
            (self.output / f"shard-{index:05d}.tmp").replace(self.output / name)
        weight_map = {name: names[shard] for name, shard in self.shard_of.items()}
        write_json(self.output / WEIGHT_INDEX, {"metadata": {}, "weight_map": weight_map})


def average_weights(directories: list[Path], output: Path) -> None:
    locations = [tensor_locations(directory) for directory in directories]
    if any(set(item) != set(locations[0]) for item in locations[1:]):
        raise SystemExit("Checkpoints do not have the same weight names")
    handles: dict[Path, object] = {}

    def load(index: int, name: str) -> torch.Tensor:
        path = locations[index][name]
        if path not in handles:
            handles[path] = safe_open(path, framework="pt")
        return handles[path].get_tensor(name)

    writer = ShardWriter(output)
    for name in locations[0]:
        first = load(0, name)
        if not first.is_floating_point():
            writer.add(name, first)
            continue
        total = first.to(torch.float32)
        for index in range(1, len(directories)):
            other = load(index, name)
            if other.shape != first.shape or other.dtype != first.dtype:
                raise SystemExit(f"Weight {name} has a different shape or dtype in {directories[index]}")
            total += other.to(torch.float32)
        writer.add(name, (total / len(directories)).to(first.dtype))
    writer.finish()


def average_checkpoints(directories: list[Path], output: Path) -> dict:
    if len(directories) < 2:
        raise SystemExit("Give at least two checkpoints to average")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output}")
    metadata = check_compatible(directories)
    output.mkdir(parents=True, exist_ok=True)
    try:
        average_weights(directories, output)
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    for path in directories[0].iterdir():
        if path.is_file() and not is_weight_file(path) and path.name != "experiment_metadata.json":
            shutil.copy2(path, output / path.name)
    result = {key: value for key, value in metadata[0].items() if key not in SOURCE_ONLY_FIELDS}
    result["kind"] = "averaged"
    result["sources"] = [
        {"path": str(directory), "step": record.get("step")} for directory, record in zip(directories, metadata, strict=True)
    ]
    write_json(output / "experiment_metadata.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path, help="Checkpoint directories, e.g. recent/step-*.")
    parser.add_argument("--output", type=Path, required=True, help="New checkpoint directory.")
    args = parser.parse_args()
    metadata = average_checkpoints(args.checkpoints, args.output)
    steps = [source["step"] for source in metadata["sources"]]
    print(f"averaged {len(steps)} checkpoints (steps {steps}) into {args.output}")


if __name__ == "__main__":
    main()
