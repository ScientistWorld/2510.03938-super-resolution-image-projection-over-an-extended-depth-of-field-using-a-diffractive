import gzip
import struct
import zipfile
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Subset


ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "data" / "downloads" / "emnist-gzip.zip"


def _read_idx_from_zip(member: str) -> torch.Tensor:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"{ZIP_PATH} is missing. Run scripts/download.sh on an internet-enabled node."
        )
    with zipfile.ZipFile(ZIP_PATH) as zf:
        with zf.open(member) as raw:
            with gzip.GzipFile(fileobj=raw) as gz:
                data = gz.read()
    magic, count = struct.unpack(">II", data[:8])
    writable = bytearray(data)
    if magic == 2051:
        rows, cols = struct.unpack(">II", data[8:16])
        values = torch.frombuffer(writable, dtype=torch.uint8, offset=16)
        return values.reshape(count, rows, cols).clone()
    if magic == 2049:
        values = torch.frombuffer(writable, dtype=torch.uint8, offset=8)
        return values.clone()
    raise ValueError(f"Unexpected IDX magic {magic} in {member}")


class EMNISTLetters24(Dataset):
    """EMNIST Letters split resized to the paper's 24 x 24 grayscale target."""

    def __init__(self, split: str):
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'")
        prefix = f"gzip/emnist-letters-{split}"
        images = _read_idx_from_zip(f"{prefix}-images-idx3-ubyte.gz").float() / 255.0
        labels = _read_idx_from_zip(f"{prefix}-labels-idx1-ubyte.gz").long() - 1
        # EMNIST is stored transposed/flipped relative to ordinary display.
        images = images.transpose(1, 2).flip(1).unsqueeze(1)
        self.images = F.interpolate(images, size=(24, 24), mode="bicubic", align_corners=False).clamp(0, 1)
        self.labels = labels

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, index: int):
        image = self.images[index]
        return image, image, self.labels[index]


def split_subset(split: str, count: int | None, offset: int = 0) -> Dataset:
    dataset = EMNISTLetters24(split)
    if count is None or count >= len(dataset):
        return dataset
    return Subset(dataset, range(offset, min(offset + count, len(dataset))))


def make_gratings() -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.arange(24)
    horizontal = ((xs[:, None] // 4) % 2).float().expand(24, 24)
    vertical = ((xs[None, :] // 4) % 2).float().expand(24, 24)
    images = torch.stack([horizontal, vertical], dim=0).unsqueeze(1)
    return images, images.clone()
