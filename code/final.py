"""只用 CPU 做动物分类。先看 224 整图，没把握时再读 448 整图重判。"""
import os
# 在导入 PyTorch 前禁用 CUDA，不使用 GPU。
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import hashlib
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import timm
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import confusion_matrix, f1_score

from dataset import ARCHIVE, CLASSES, ROOT, Animals, rgb, split_rows

MODEL = "vit_small_patch14_dinov2.lvd142m"
HEAD = ROOT / "model" / "head.pt"
CACHE = ROOT / ".features"
# 最高类别概率低于 98% 才重判。
GATE = .98
SIDE, HIGH = 224, 448


def training_rows():
    """应用训练标签修正，返回保留行号、新标签和清单摘要，不改动原表。"""
    rows = split_rows("train")
    labels = dict(rows)
    edited = set()
    with (ROOT / "corrections.csv").open(encoding="utf-8") as f:
        for item in csv.DictReader(f):
            path, new = item["relative_path"], item["corrected"]
            if (path not in labels or path in edited or CLASSES[labels[path]] != item["original"]
                    or not item["evidence"].strip() or new == item["original"]):
                raise ValueError(f"Invalid training decision: {path}")
            edited.add(path)
            # -1 代表从训练中排除，不是第十一类。
            labels[path] = -1 if new == "exclude" else CLASSES.index(new)
    kept = [i for i,(p,_) in enumerate(rows) if labels[p] >= 0]
    data = [(rows[i][0],labels[rows[i][0]]) for i in kept]
    # 摘要同时记录样本顺序和标签，便于核对训练权重是否匹配。
    packed = "".join(f"{p}\t{idx}\n" for p,idx in data).encode()
    return kept, torch.tensor([idx for _,idx in data]), hashlib.sha256(packed).hexdigest()


def backbone(side):
    """按给定分辨率载入预训练的 DINOv2，去掉它原来的分类层。"""
    return timm.create_model(MODEL, pretrained=True, img_size=side, num_classes=0).eval()


def tensor(ims, side):
    """将一批 RGB 图片整张缩到 side×side，返回批量像素张量。"""
    return torch.from_numpy(np.stack([np.asarray(im.resize((side, side), Image.Resampling.BICUBIC))
                                      for im in ims]))


@torch.inference_mode()
def encode(net, x):
    """标准化 RGB 像素，用固定的 DINOv2 提取全图特征和图块平均特征。"""
    x = x.permute(0, 3, 1, 2).float().div_(255.)
    x.sub_(x.new_tensor([.485,.456,.406])[None,:,None,None])
    x.div_(x.new_tensor([.229,.224,.225])[None,:,None,None])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = net.forward_features(x).float()
    # 第 0 个向量代表整图，其余向量分别来自各个图块。
    return torch.cat((h[:,0], h[:,1:].mean(1)), dim=1)


def normalize(raw):
    """将两个 384 维向量分别归一化，拼成 768 维，再按整条向量归一化。"""
    return F.normalize(torch.cat([F.normalize(x) for x in raw.chunk(2,dim=1)], dim=1))


def features(split):
    """读取或生成指定划分的 224 整图特征；每行对应工作簿的一张图。"""
    CACHE.mkdir(exist_ok=True)
    target = CACHE / f"dino_{SIDE}_{split}.pt"
    if not target.exists():
        net = backbone(SIDE)
        parts = []
        data = torch.utils.data.DataLoader(Animals(split,SIDE),batch_size=16,shuffle=False)
        for j,(images,_) in enumerate(data):
            parts.append(encode(net,images))
            if j % 50 == 0:
                print(f"{split}: batch {j+1}/{len(data)}", flush=True)
        # 先写临时文件，写完才替换缓存，避免读到半写入的文件。
        torch.save(torch.cat(parts),target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
    raw = torch.load(target, map_location="cpu", weights_only=True)
    if raw.shape != (len(split_rows(split)),768):
        raise ValueError("Unexpected shape; clear .features/ and regenerate.")
    return normalize(raw)


class Probe(nn.Module):
    """一个可训练的线性层，将 768 个特征值变成 10 个类别分数。"""
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(768,10)

    def forward(self,x):
        return self.head(x)


def train():
    """用修正后的标签训练线性层，按验证表现保存一份最佳权重。"""
    keep, y, fingerprint = training_rows()
    x = features("train")[keep]
    val = features("val")
    truth = torch.tensor([i for _,i in split_rows("val")])
    torch.manual_seed(2026)
    head = Probe()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.045, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,20,eta_min=.001)
    best = (-1, -float("inf"))
    HEAD.parent.mkdir(exist_ok=True)
    # 图像特征已提前提取，每轮只更新分类层；测试集不参与选模型。
    for epoch in range(1,21):
        for idx in torch.randperm(len(y)).split(256):
            loss = F.cross_entropy(head(x[idx]),y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        # 验证集先比答对张数，平局时选交叉熵更小的权重。
        with torch.no_grad():
            scores = head(val)
            key = (int((scores.argmax(1)==truth).sum()), -F.cross_entropy(scores,truth).item())
        print(epoch, key[0], -key[1], flush=True)
        if key > best:
            best = key
            torch.save(dict(state=head.state_dict(), epoch=epoch,
                            training_rows_sha256=fingerprint),HEAD)


def load_head(verify_data=True):
    """在 CPU 加载分类权重。复测时核对训练清单，单图预测不需要课程数据。"""
    state = torch.load(HEAD, map_location="cpu", weights_only=True)
    if verify_data and state["training_rows_sha256"] != training_rows()[2]:
        raise ValueError("Unexpected training labels/order. Retrain first.")
    head = Probe()
    head.load_state_dict(state["state"])
    return head.eval()


@torch.inference_mode()
def evaluate(split):
    """用固定权重评估指定划分，返回准确率、宏平均 F1 和混淆矩阵等统计。"""
    head = load_head()
    rows = split_rows(split)
    probs = head(features(split)).softmax(1)
    ids = torch.where(probs.amax(1) < GATE)[0]
    # 只重判低置信度的图，从原始文件读 448 整图，不放大 224 小图。
    if len(ids):
        net = backbone(HIGH)
        with ZipFile(ARCHIVE) as z:
            for group in ids.split(8):
                images = [rgb(z,rows[i][0]) for i in group]
                x = normalize(encode(net,tensor(images,HIGH)))
                # 第二次结果直接替换第一次，不做平均或投票。
                probs[group] = head(x).softmax(1)
    # 验证、测试都与原表标签比较，不应用训练标签修正。
    y = torch.tensor([i for _,i in rows])
    pred = probs.argmax(1)
    cm = confusion_matrix(y,pred,labels=list(range(10)))
    n = len(y)
    stats = dict(n=n, second_pass=len(ids), correct=int(cm.trace()), accuracy=float(cm.trace()/n),
                 macro_f1=float(f1_score(y,pred,average="macro")),confusion=cm.tolist())
    print(split, stats, flush=True)
    return stats


@torch.inference_mode()
def classify(path):
    """识别一张本地图片，打印类别、概率和最终使用的分辨率。"""
    head = load_head(verify_data=False)
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    for side in (SIDE,HIGH):
        x = normalize(encode(backbone(side),tensor([image],side)))
        p = head(x).softmax(1)[0]
        # 224 首轮有把握就停止，否则用 448 的判断作为最终答案。
        if float(p.max()) >= GATE:
            break
    print(json.dumps({"class":CLASSES[int(p.argmax())],"probability":float(p.max()),"side":side}))


def draw_confusion(stats):
    """绘制混淆矩阵：行是原表标签，列是预测。格内写张数，颜色按行内比例加深。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    cm = np.array(stats["confusion"])
    rates = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8,7), layout="constrained")
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                color="white" if rates[i,j] > .5 else "#20354a")
    ax.set_xticks(range(10),CLASSES,rotation=40,ha="right")
    ax.set_yticks(range(10),CLASSES)
    ax.set(xlabel="Predicted class",ylabel="Original test label",title="Test confusion matrix")
    fig.savefig(ROOT/"confusion.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    # train 重训分类层，evaluate 评估两份数据，predict 处理单张图片。
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","evaluate","predict"])
    parser.add_argument("image",nargs="?")
    opts = parser.parse_args()
    torch.set_num_threads(7)
    if opts.action == "train":
        train()
    elif opts.action == "evaluate":
        metrics = {k:evaluate(k) for k in ("val","test")}
        draw_confusion(metrics["test"])
        (ROOT / "metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    elif opts.image:
        classify(opts.image)
    else:
        parser.error("predict requires a path to an image")
