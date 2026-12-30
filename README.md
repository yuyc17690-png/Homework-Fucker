# Homework Fucker

**从几页笔记里，能学到一个人怎样写字？**

HomeworkFucker-handwriting 帮你找出同一个字的不同写法，比较相邻字的间距，再用两个小型神经网络试验笔画修复与字形调整。可以先让 Agent 分析笔记，也可以用自己的数据在本地训练。

[下载项目](https://github.com/yuyc17690-png/Homework-Fucker/archive/refs/heads/main.zip)　·　[第一次使用](#第一次使用)　·　[看实验结果](#看实验结果)　·　[训练指南](skills/homeworkfucker-handwriting/references/experiments.md)　·　[English](#english)

![AI 生成的封面插图，钢笔在横线纸上写下 Practice makes progress](docs/pen.jpg)

<sub>封面为 AI 生成的场景示意。下方实验图来自仓库里的训练脚本。</sub>

## 第一次使用

**1 · 加载 Skill**　解压后将 [homeworkfucker-handwriting](skills/homeworkfucker-handwriting) 整个文件夹复制到 Agent 的技能目录，保留原名。支持共享目录的客户端可用 `~/.agents/skills/`。重新加载技能。如果客户端没有技能入口，直接让它读取 [SKILL.md](skills/homeworkfucker-handwriting/SKILL.md) 和相对路径下的参考文件。

**2 · 给出样本**　选几张同一人写的清晰笔记，保留完整行和页边。最好有重复出现的字或词。再附上想试写的一句话。只做分析时，需要能看图的 Agent，无需先装 PyTorch。

**3 · 复制这段话**

```text
请用 $homeworkfucker-handwriting 分析这些授权笔记。
先找出同一个字的不同写法，圈出容易误判为断笔的位置。
把我给的句子分成有原字、需要补字和暂时缺字三类。
先给一行试排，标出原样保留和推测补写的部分，再判断是否值得训练。
```

例如，试写「我们一起学习，我们一起进步」时，可以先对照两处「我们」。观察「我」的斜钩和「们」的间距是否自然变化，再看整行有没有忽粗忽细、上下错位或混入印刷字。

## 看实验结果

每张图有两个留出的测试样本。**从左到右依次看输入、模型预测、目标。** 先看中间一列改了哪里，再对照最右列判断改得好不好。

| 调整字形 · shape | 修复混合缺损 · repair | 检查干净笔画 · repair |
| :---: | :---: | :---: |
| <img src="docs/shape.png" width="240" alt="两条细折线经过形变后与目标对照"> | <img src="docs/mixed.png" width="240" alt="混合缺损的折线经修复后仍有残留缺口"> | <img src="docs/clean.png" width="240" alt="干净折线在修复前后和目标的对照"> |
| 0.539 → 0.765 | 0.717 → 0.772 | 1.000 → 0.963 |
| 轮廓更接近目标 | 部分缺口仍在 | 原本正确的像素也被改动 |

数字是两张测试图的平均墨迹交并比（IoU）。越接近 1，墨迹位置重合越多。第三组说明，修复时值得单独保护原本完整的笔画。

<details>
<summary>实验怎样跑的？还有哪些结果？</summary>

沿用 [smoke.py](smoke.py) 的 8 张合成折线，训练、验证和测试各用 4、2、2 张。两种任务分别训练 500 步，随机种子 744，使用 CUDA。两个任务均由验证集选中第 500 步，修复阈值为 0.75。上图取自两次运行的 `test.png`，修复图按条件截取对应行。

修复任务的其余两组为局部擦除 0.976 → 0.948，局部增粗 0.923 → 0.930。样本很少，这些数字只展示如何读结果，无法衡量真实手稿上的个人相似度。

要复现实验，可在仓库根目录复制一份 `smoke.py`，将副本中 `'--steps','4'` 的步数改成 `'500'`。在临时目录退出前保存各任务的 `test.png` 与 `metrics.json`。设备与运行环境可能影响结果。

</details>

## 在本地训练

先在独立 Python 环境中打开仓库根目录，运行基础检查。默认测试会生成临时数据、短跑两个网络并检查同源样本跨组泄漏。看到 `passed` 说明检查通过，临时数据会自动清理。

```sh
python -m pip install -r skills/homeworkfucker-handwriting/requirements.txt
python smoke.py
```

再按[清单示例](skills/homeworkfucker-handwriting/references/experiments.md)制作 UTF-8 CSV。每次只用一位书写者，先按来源分组，再切字并核对标签。训练脚本读取单字裁片，不能直接接收整页照片。

| 你想做什么 | 准备什么 | 选哪个任务 |
| --- | --- | --- |
| 检查断笔和局部增粗能否修复 | 干净的字迹裁片，脚本会模拟损伤 | `repair` |
| 调整已有字形的比例和位置 | 手写裁片与独立绘制的同字结构图 | `shape` |

```sh
python skills/homeworkfucker-handwriting/scripts/train.py samples.csv runs/r1 --task repair --steps 500
python skills/homeworkfucker-handwriting/scripts/train.py samples.csv runs/s1 --task shape --steps 500
```

每次换一个新输出目录。先打开 `test.png`，用 `test.csv` 定位退步的样本，再用 `metrics.json` 查看各组均值。脚本优先使用 CUDA，也支持 CPU。整行排版和连笔分析由 Agent 按指南处理，仓库没有整页自动生成器。

> **保护手稿**　只使用获准处理的样本。照片、清单和包含参考张量的 `model.pt` 请保存在公开仓库之外。分享试写图时标明合成部分。

## English

**HomeworkFucker-handwriting** is a portable Agent Skill for studying handwriting from a few authorized samples. Load the [skill folder](skills/homeworkfucker-handwriting) in your agent or ask it to read [SKILL.md](skills/homeworkfucker-handwriting/SKILL.md). Start with a full line so the agent can inspect spacing, repeated letters and uncertain cuts.

For local training, install the requirements and run `python smoke.py` from the repository root. The two PyTorch baselines repair damaged strokes and deform independent glyph guides. The examples above show synthetic inputs, predictions and targets from left to right. No private notes or trained weights are included.
