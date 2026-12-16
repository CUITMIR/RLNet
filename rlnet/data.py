"""Read the three OpenSTL layouts. Never reuse validation data for testing."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


SPLITS = ("train", "val", "test")
COUNTS = {"hko7": (3872, 828, 834), "sc_128": (4040, 863, 862),
          "imerg": (4367, 935, 935)}


def _records(path, dataset):
    text = path.read_text(encoding="utf-8-sig")
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = ast.literal_eval(text)  # HKO-7 and IMERG also use Python literals.
    size = 2 if dataset == "imerg" else 20
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError(f"Empty or malformed split: {path}")
    result = []
    for i, row in enumerate(rows):
        if not isinstance(row, (tuple, list)) or len(row) != size:
            raise ValueError(f"{path}, row {i}: expected {size} entries")
        if dataset == "imerg":
            if any(not str(v).isascii() or not str(v).isdigit() for v in row):
                raise ValueError(f"{path}, row {i}: expected two block IDs")
            row = tuple(map(int, row))
        else:
            if any(not isinstance(v, str) or not v or "/" in v or "\\" in v
                   or ":" in v or v in (".", "..") for v in row):
                raise ValueError(f"{path}, row {i}: expected frame filenames")
            if dataset == "sc_128":
                row = tuple(v.removesuffix(".pt") for v in row)
        result.append(tuple(row))
    return result


def read_splits(root, dataset, custom=False):
    """Check all three manifests before creating a loader, without reading images."""
    root = Path(root).expanduser().resolve()
    if not (root / "train_set.txt").is_file():
        root = root / dataset
    records, hashes, seen = {}, {}, set()
    for split, count in zip(SPLITS, COUNTS[dataset]):
        path = root / f"{split}_set.txt"
        if split == "val" and dataset == "hko7" and not path.is_file():
            path = root / "valid_set.txt"
        rows = _records(path, dataset)
        ids = {v if isinstance(v, int) else v.casefold() for row in rows for v in row}
        if not seen.isdisjoint(ids):
            raise ValueError(f"{path}: frame or block IDs overlap another split")
        seen.update(ids)
        if not custom and len(rows) != count:
            raise ValueError(f"{path}: expected {count} samples, found {len(rows)}. "
                             "Use --custom-splits only for a different protocol.")
        records[split] = rows
        raw = json.dumps(rows, separators=(",", ":")).encode()
        hashes[split] = hashlib.sha256(raw).hexdigest()
        print(f"{split}: {len(rows)} clips, {path}, sha256={hashes[split][:12]}")
    return root, records, hashes


def _tensor(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, torch.Tensor):
        raise TypeError(f"Expected one preprocessed tensor: {path}")
    return data.float()


class ForecastDataset(Dataset):
    def __init__(self, root, dataset, rows):
        self.rows = rows
        self.dataset = dataset
        self.folder = root
        if dataset == "hko7":
            self.folder = root / "denoised_images"
            if not self.folder.is_dir():
                self.folder = root / "images"
        elif dataset == "sc_128":
            self.folder = root / "128x128"
        elif (root / "image_data").is_dir():
            self.folder = root / "image_data"
        elif (root / "train_v2").is_dir() and (root / "val_v2").is_dir():
            self.n_train = sum(1 for _ in (root / "train_v2").glob("*.pt"))
        if not self.folder.is_dir():
            raise FileNotFoundError(self.folder)

    def _block(self, i):
        folder = self.folder
        if hasattr(self, "n_train"):
            if i < self.n_train:
                folder = folder / "train_v2"
            else:
                folder = folder / "val_v2"
                i -= self.n_train
        return _tensor(folder / f"{i}.pt")

    def _frame(self, name):
        if self.dataset == "sc_128":
            return _tensor(self.folder / f"{name}.pt")
        with Image.open(self.folder / name) as im:
            img = im.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
            return torch.from_numpy(np.array(img)).unsqueeze(0).float().div_(255)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.dataset == "imerg":
            x, y = (self._block(i) for i in row)
        else:
            seq = torch.stack([self._frame(name) for name in row])
            x, y = seq[:10], seq[10:]
        if x.shape != (10, 1, 128, 128) or x.shape != y.shape:
            raise ValueError(f"{self.dataset} clip {index}: invalid shapes {x.shape}, {y.shape}")
        return x, y

    def __len__(self):
        return len(self.rows)
