"""Bounded batches of packed tokens from verified prepared datasets."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import Tensor

from .paths import file_path, workspace_path


@dataclass(frozen=True)
class PackedDataset:
    path: Path
    manifest: dict

    @property
    def block_size(self) -> int:
        return self.manifest["block_size"]

    @property
    def vocab_size(self) -> int:
        return self.manifest["vocab_size"]

    @property
    def pad_token_id(self) -> int:
        return self.manifest["pad_token_id"]

    @property
    def tokenizer(self) -> Path:
        return file_path(self.path, "tokenizer.json")

    def rows(self, split: str) -> int:
        return self.manifest["splits"][split]["rows"]

    def batches(
        self, split: str, batch_size: int, *, start: int = 0, cycle: bool = False
    ) -> Iterator[Tensor]:
        if split not in {"train", "validation"} or batch_size < 1 or start < 0:
            raise ValueError("invalid dataset batch request")
        count = self.rows(split)
        if not count:
            if cycle:
                raise ValueError(f"{split} dataset has no packed rows")
            return
        width = self.block_size + 1
        pretrained = "pretrained" in self.manifest
        vocab_size = (
            self.manifest["tokenizer_identity"]["vocab_size"] if pretrained else self.vocab_size
        )
        padding = (
            count * self.block_size - self.manifest["splits"][split]["target_tokens"]
            if pretrained
            else 0
        )
        expected_type = pa.list_(pa.field("element", pa.int32(), nullable=False), width)
        path = file_path(self.path, f"{split}.parquet")
        with pq.ParquetFile(path) as parquet:
            if parquet.schema_arrow.names != ["input_ids"] or (
                parquet.schema_arrow.field(0).type != expected_type
            ):
                raise ValueError(f"invalid packed dataset schema: {split}")
            if parquet.metadata.num_rows != count:
                raise ValueError(f"packed dataset row count mismatch: {split}")
            while cycle or start < count:
                skip = start % count
                remaining = count - skip
                group = 0
                while skip >= parquet.metadata.row_group(group).num_rows:
                    skip -= parquet.metadata.row_group(group).num_rows
                    group += 1
                parts = []
                buffered = 0
                for record_batch in parquet.iter_batches(
                    batch_size=batch_size,
                    row_groups=range(group, parquet.num_row_groups),
                    columns=["input_ids"],
                    use_threads=False,
                ):
                    rows = record_batch.column(0)
                    if skip:
                        drop = min(skip, len(rows))
                        rows = rows.slice(drop)
                        skip -= drop
                    if not len(rows):
                        continue
                    values = rows.values.slice(rows.offset * width, len(rows) * width)
                    if rows.null_count or values.null_count:
                        raise ValueError(f"packed dataset contains null tokens: {split}")
                    raw = values.to_numpy(zero_copy_only=True)
                    remaining -= len(rows)
                    content = raw
                    if remaining == 0 and padding:
                        # Qwen padding uses a negative ignore index outside the real vocabulary.
                        # It must occur only in the declared suffix of the last physical row.
                        if not np.all(raw[-padding:] == self.pad_token_id):
                            raise ValueError(f"invalid packed dataset padding: {split}")
                        content = raw[:-padding]
                    if content.min() < 0 or content.max() >= vocab_size:
                        raise ValueError(f"packed dataset contains out-of-range tokens: {split}")
                    tensor = torch.from_numpy(raw.astype(np.int64).reshape(-1, width))
                    room = batch_size - buffered
                    parts.append(tensor[:room])
                    if len(tensor) >= room:
                        yield parts[0] if len(parts) == 1 else torch.cat(parts)
                        parts = [tensor[room:]] if len(tensor) > room else []
                        buffered = len(tensor) - room
                    else:
                        buffered += len(tensor)
                if parts:
                    yield parts[0] if len(parts) == 1 else torch.cat(parts)
                start = 0
                if not cycle:
                    return


def open_dataset(workspace: Path, relative: object) -> PackedDataset:
    from .data import load_manifest

    path = workspace_path(workspace, relative)
    return PackedDataset(path, load_manifest(path, verify_files=True))
