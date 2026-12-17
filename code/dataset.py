"""Course split reader. Do not infer labels from the path after review."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import io
import zipfile

import openpyxl
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "Animals-10.zip"
OUT = ROOT / "results"
CLASSES = "butterfly cat chicken cow dog elephant horse sheep spider squirrel".split()
COUNTS = {"train": 20943, "val": 2618, "test": 2618}
ZIP_HASH = "4d3d13383fb8f2170f8635f01eb0aa23880c6b4a1bd82111b7ce301c4d30961d"


@lru_cache(None)
def split_rows(split):
    book = openpyxl.load_workbook(ROOT / f"{split}.xlsx", read_only=True, data_only=True)
    rows = book.active.iter_rows(values_only=True)
    assert next(rows) == ("relative_path", "class_name", "class_id", "split")
    data = []
    for path, name, idx, section in rows:
        assert CLASSES[idx] == name and section == split, path
        data.append((path, idx))
    book.close()
    assert len(data) == COUNTS[split]
    return data


def validate():
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ZIP_HASH:
            raise RuntimeError("Need the original archive; run git lfs pull or see README.")
    files = []
    for split in COUNTS:
        data = split_rows(split)
        files.extend(p for p, _ in data)
        print(split, len(data), sorted(Counter(x for _, x in data).items()))
    with zipfile.ZipFile(ARCHIVE) as z:
        members = [i.filename for i in z.infolist() if not i.is_dir()]
        assert len(set(files)) == len(files) and sorted(files) == sorted(members)
        hashes = Counter(hashlib.sha256(z.read(p)).digest() for p in files)
        print("Images:", len(files), "identical extra copies:", len(files)-len(hashes))


def rgb(z, path):
    with Image.open(io.BytesIO(z.read(path))) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


if __name__ == "__main__":
    validate()


class Animals:
    """Open one ZIP per loader worker, retaining the complete image in the resize."""
    def __init__(self, split, side):
        self.rows = split_rows(split)
        self.side = side
        self.archive = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import numpy as np
        if self.archive is None:
            self.archive = zipfile.ZipFile(ARCHIVE)
        path, label = self.rows[index]
        img = rgb(self.archive, path).resize((self.side, self.side), Image.Resampling.BICUBIC)
        return np.asarray(img).copy(), label
