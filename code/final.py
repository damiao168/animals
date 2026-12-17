"""CPU only. Train one probe; on uncertainty, replace the answer with a larger full-frame read."""
import os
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
GATE = .98
SIDE, HIGH = 224, 448


def training_rows():
    """Apply only reviewed training overrides; keep the official workbook order."""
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
            labels[path] = -1 if new == "exclude" else CLASSES.index(new)
    kept = [i for i,(p,_) in enumerate(rows) if labels[p] >= 0]
    data = [(rows[i][0],labels[rows[i][0]]) for i in kept]
    packed = "".join(f"{p}\t{idx}\n" for p,idx in data).encode()
    return kept, torch.tensor([idx for _,idx in data]), hashlib.sha256(packed).hexdigest()


def backbone(side):
    return timm.create_model(MODEL, pretrained=True, img_size=side, num_classes=0).eval()


def tensor(ims, side):
    return torch.from_numpy(np.stack([np.asarray(im.resize((side, side), Image.Resampling.BICUBIC))
                                      for im in ims]))


@torch.inference_mode()
def encode(net, x):
    x = x.permute(0, 3, 1, 2).float().div_(255.)
    x.sub_(x.new_tensor([.485,.456,.406])[None,:,None,None])
    x.div_(x.new_tensor([.229,.224,.225])[None,:,None,None])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = net.forward_features(x).float()
    return torch.cat((h[:,0], h[:,1:].mean(1)), dim=1)


def normalize(raw):
    # Global CLS and mean local tokens each have 384 coordinates.
    return F.normalize(torch.cat([F.normalize(x) for x in raw.chunk(2,dim=1)], dim=1))


def features(split):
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
        torch.save(torch.cat(parts),target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
    raw = torch.load(target, map_location="cpu", weights_only=True)
    if raw.shape != (len(split_rows(split)),768):
        raise ValueError("Unexpected shape; clear .features/ and regenerate.")
    return normalize(raw)


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(768,10)

    def forward(self,x):
        return self.head(x)


def train():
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
    for epoch in range(1,21):
        for idx in torch.randperm(len(y)).split(256):
            loss = F.cross_entropy(head(x[idx]),y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        with torch.no_grad():
            scores = head(val)
            key = (int((scores.argmax(1)==truth).sum()), -F.cross_entropy(scores,truth).item())
        print(epoch, key[0], -key[1], flush=True)
        if key > best:
            best = key
            torch.save(dict(state=head.state_dict(), epoch=epoch,
                            training_rows_sha256=fingerprint),HEAD)


def load_head(verify_data=True):
    state = torch.load(HEAD, map_location="cpu", weights_only=True)
    if verify_data and state["training_rows_sha256"] != training_rows()[2]:
        raise ValueError("Unexpected training labels/order. Retrain first.")
    head = Probe()
    head.load_state_dict(state["state"])
    return head.eval()


@torch.inference_mode()
def evaluate(split):
    head = load_head()
    rows = split_rows(split)
    probs = head(features(split)).softmax(1)
    ids = torch.where(probs.amax(1) < GATE)[0]
    # Re-open ORIGINAL full frames; do not enlarge the 224-pixel thumbnails.
    if len(ids):
        net = backbone(HIGH)
        with ZipFile(ARCHIVE) as z:
            for group in ids.split(8):
                images = [rgb(z,rows[i][0]) for i in group]
                x = normalize(encode(net,tensor(images,HIGH)))
                probs[group] = head(x).softmax(1)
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
    head = load_head(verify_data=False)
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    for side in (SIDE,HIGH):
        x = normalize(encode(backbone(side),tensor([image],side)))
        p = head(x).softmax(1)[0]
        if float(p.max()) >= GATE:
            break
    print(json.dumps({"class":CLASSES[int(p.argmax())],"probability":float(p.max()),"side":side}))


def draw_confusion(stats):
    """Draw counts using row-normalized shading; rows are workbook labels."""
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
