# Animals-10 动物图像分类

**单个 DINOv2 ViT-S/14 模型，全程 CPU。** 先识别 224×224 整图。如果最高类别概率低于 98%，就从原始文件重读一张 448×448 整图，用同一套权重重新判断，直接采用第二次结果。

| 划分 | 正确 / 总数 | 准确率 | 宏平均 F1 | 需要重看 |
|---|---:|---:|---:|---:|
| 验证 | 2,598 / 2,618 | 99.24% | 0.9920 | 107 |
| 测试 | 2,594 / 2,618 | 99.08% | 0.9896 | 117 |

[汇总与混淆矩阵](metrics.json) · [报告 PDF](report/第__组+基于迁移学习的动物图像分类.pdf) · [汇报 PPT](slides/第__组+基于迁移学习的动物图像分类.pptx)

这是课程固定划分上的复测，不是独立盲测。训练原有 20,943 张，按[复核清单](corrections.csv)更正 29 张、排除 48 张，共用 20,895 张；原图及三份工作簿不变。封面信息与文件名中的组号请在本地填写。

## 运行

Python 3.12，x86-64 Linux 或 Windows。首次使用自动下载 [DINOv2 预训练权重](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)。单图预测无需课程数据，直接使用 model/head.pt。将示例路径替换为本地图片。

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python code/final.py predict "your_image.jpg"
```

## 复测课程数据

仅复测或重训时需要原始输入。从[课程原仓库](https://github.com/damiao168/animal/tree/4f6b290e305a4c7a4b51969c9540b73c26920c85) 取以下四个文件放到本项目根目录。无需解压，也不要使用 Git LFS 的指针文件：

- [Animals-10.zip（612,453,788 字节）](https://media.githubusercontent.com/media/damiao168/animal/4f6b290e305a4c7a4b51969c9540b73c26920c85/Animals-10.zip)
- [train.xlsx](https://raw.githubusercontent.com/damiao168/animal/4f6b290e305a4c7a4b51969c9540b73c26920c85/train.xlsx) · [val.xlsx](https://raw.githubusercontent.com/damiao168/animal/4f6b290e305a4c7a4b51969c9540b73c26920c85/val.xlsx) · [test.xlsx](https://raw.githubusercontent.com/damiao168/animal/4f6b290e305a4c7a4b51969c9540b73c26920c85/test.xlsx)

```bash
python code/dataset.py
python code/final.py evaluate
```

评估命令使用随仓库提供的分类层，生成 metrics.json 和本地 confusion.png。矩阵的行是原标、列是预测，顺序与工作簿的 0 到 9 编号一致：蝴蝶、猫、鸡、牛、狗、大象、马、羊、蜘蛛、松鼠。

## 重新训练

```bash
python code/final.py train
python code/final.py evaluate
```

冻结预训练网络，拼接 384 维全局标记与 384 维图块特征均值，只训练十分类线性层。批量 256、AdamW、交叉熵、随机种子 2026，训练 20 轮，以验证正确数最多、同分时交叉熵最低的轮次覆盖 model/head.pt。本次为第 15 轮。默认复用本地 .features/ 缓存；若更换图片、划分、预处理或模型，请先清空该缓存。
