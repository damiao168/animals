"""读取课程划分表并加载图片。类别以表内编号为准，不从文件夹名猜测。"""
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
    """读取 train、val 或 test 表，按原始行序返回 (ZIP 内相对路径, 类别编号) 列表。"""
    book = openpyxl.load_workbook(ROOT / f"{split}.xlsx", read_only=True, data_only=True)
    rows = book.active.iter_rows(values_only=True)
    assert next(rows) == ("relative_path", "class_name", "class_id", "split")
    # 保留工作簿顺序，让图片、标签和缓存特征逐行对应。
    data = []
    for path, name, idx, section in rows:
        assert CLASSES[idx] == name and section == split, path
        data.append((path, idx))
    book.close()
    assert len(data) == COUNTS[split]
    return data


def validate():
    """核对压缩包、三份表与图片是否匹配，打印各类数量和完全重复的文件数。"""
    # 校验 ZIP 的摘要，避免把 Git LFS 指针或其他版本当作原始数据。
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
        # 只统计内容完全相同的文件，不检测仅在视觉上相似的图。
        hashes = Counter(hashlib.sha256(z.read(p)).digest() for p in files)
        print("Images:", len(files), "identical extra copies:", len(files)-len(hashes))


def rgb(z, path):
    """从已打开的 ZIP 读取指定图片，按 EXIF 转正后返回 RGB 图片。"""
    with Image.open(io.BytesIO(z.read(path))) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


if __name__ == "__main__":
    validate()


class Animals:
    """按工作簿行号取图，缩放完整画面供批量加载器使用。"""
    def __init__(self, split, side):
        """split 指定数据划分，side 指定缩放后的边长。"""
        self.rows = split_rows(split)
        self.side = side
        self.archive = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        """返回第 index 行的 RGB 像素数组和原始类别编号。"""
        import numpy as np
        # 第一次需要读图时才打开 ZIP，后续读取复用同一文件。
        if self.archive is None:
            self.archive = zipfile.ZipFile(ARCHIVE)
        path, label = self.rows[index]
        img = rgb(self.archive, path).resize((self.side, self.side), Image.Resampling.BICUBIC)
        return np.asarray(img).copy(), label
