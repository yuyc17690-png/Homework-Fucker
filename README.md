# HomeworkFucker-handwriting-skill

**HomeworkFucker 系列 · 手写子项目**

给视觉 Agent 几页授权手稿和要写的文字，让它从单字与连续词学习个人笔迹，再用整行网络生成 PNG 和 PDF。训练完成后，独立试写只需要文字、模型权重与运行代码。

[下载项目](https://github.com/yuyc17690-png/HomeworkFucker-handwriting-skill/archive/refs/heads/main.zip) · [复制提示词](#第一次使用) · [完整流程](skills/homeworkfucker-handwriting-skill/references/workflow.md) · [整行网络](skills/homeworkfucker-handwriting-skill/scripts/line_ink.py)

## 为什么要按整行学习

把标准字拉长、压窄或倾斜，常会留下原字体的笔画关系。例如，两字共用的长横在单字切分时已经断开，单独移动轮廓很难把它接回来。

1. **保留连写。** Agent 校对原稿，分别标出清晰单字、完整短语、数字和运算符。网络为单字与短语学习不同写法。
2. **换邻字训练。** 同时学习原稿中真实的相连笔画和重新组合后应该分开的笔画，减少公式中等号与字母粘连。
3. **整行生成。** 字符和候选写法一起送进卷积解码器，再按行调整间距、上标与基线。对照检查淡笔、误连与数字歧义。

| 使用目的 | 命令 | 生成时读取原字图片 |
|---|---|---|
| 默认生成个人风格的新句子 | `learn-lines` → `generate` | 否 |
| 明确允许保留原词原貌 | `fit` → `write` | 是 |
| 测试未见字变形或模拟破损 | `train.py` | 使用独立结构图或测试裁片 |

**能力边界**　整行网络可能记住训练短语。训练时缺少的字需要补采或显式提供结构辅助，程序会列出辅助字。未训练的字符无法仅凭文字自动推断。页面配色和上标位置由程序排版。

## 单字基线实验

以下对照专门展示形变网络，不能代表上面的整行生成效果。

**给模型看过「清、河、日、林」，再让它试写「春、風、山、水」。它学到了多少？**

![未见字实验。左边为训练样本和独立的结构图，绿色为网络预测，右侧是未用于训练的目标字形](docs/overview.png)

**先看绿色，再看最右边。** 绿色是模型实际输出。最右边是事先留出的答案，训练和选模型时都没用过。第二列提供新字怎么写的基本结构，模型要学的是怎样把它调整得更像样本中的写法。

[下载项目](https://github.com/yuyc17690-png/HomeworkFucker-handwriting-skill/archive/refs/heads/main.zip) · [中文对照](#中文对照) · [英文对照](#英文对照) · [第一次使用](#第一次使用) · [训练指南](skills/homeworkfucker-handwriting-skill/references/experiments.md) · [English](#english)

## 结构形变实验如何训练

**HomeworkFucker-handwriting-skill** 是一套给 Agent 执行的工作流程。Agent 按 [SKILL.md](skills/homeworkfucker-handwriting-skill/SKILL.md) 整理样本、调用 [PyTorch 训练脚本](skills/homeworkfucker-handwriting-skill/scripts/train.py)，再检查输出。单独加载 Skill 不会启动训练。

1. **先把答案收起来。** 从同一人的笔记中保留完整行，切出能确认的单字，记录字和来源。按来源与字分组，测试字不进入训练、参考库或验证集。这里用公开手写字体代替个人原稿，中英文各训练一个网络。
2. **用见过的字教模型。** 例如给它另一套字体的「清」和目标写法的「清」。内容分支读取结构，风格分支把前 12 个训练字的特征取平均。网络给 48 × 48 网格上的每个位置预测横向、纵向位移，按位移重新采样。
3. **根据误差更新权重。** 训练脚本在三个尺度比较预测和目标的墨迹重合程度，同时限制过大或不平滑的位移。每隔 50 步用验证字选模型，测试字不参与选择。
4. **换一个没学过的字。** 输入另一套字体的「風」，沿用训练参考和选好的权重，得出绿色预测。最后才拿出目标字体的「風」核对。脚本另有 `repair` 网络处理缺损，本节新字实验只用 `shape`。

## 中文对照

![8 个汉字逐列对照，依次为训练参考、输入结构、模型预测和留出目标](docs/han.png)

**看「風」的外框和「月」的横画。** 「風」的右侧开始向外伸展，里面仍保留了不少输入字形的细节。「月」的两横弯曲，左上角有粘连，即使像素重合度提高了 0.013，也不适合直接采用。

## 英文对照

![note 和 sky 的七个字母分别预测，o 更倾斜，t 的下钩仍未学到](docs/latin.png)

**看 o 的倾斜和 t 的收笔。** 原本直立的 o 开始右倾，接近目标的椭圆形。t 底部仍然缺少目标写法的弯钩。这里的 note 和 sky 是逐字母预测后按顺序排列，未学习真实单词的间距或连笔。

| 独立实验 | 训练 / 验证 / 测试 | 选中步数 | 平均墨迹 IoU，输入 → 预测 | 提高 | 退步 |
| --- | --- | ---: | --- | --- | --- |
| 汉字 | 60 / 5 / 8 | 450 | 0.159 → 0.207 | 6 个 | 春、光 |
| 英文小写 | 16 / 3 / 7 | 50 | 0.304 → 0.382 | 5 个 | t、k |

IoU 衡量两张图中墨迹重合的比例。图底部数字是预测与输入相比的变化量。所有测试字都已展示。每组只训练一种目标风格，参考向量固定，单凭这次结果无法分辨风格来自参考分支还是网络权重，也无法证明模型能直接模仿新的书写者。

<details>
<summary>复现实验 · 字体来源、运行命令和输出</summary>

按下方本地训练步骤安装基础依赖。中文示例额外使用 fonttools，在内存中移除影响渲染的 TrueType 提示指令。自行下载以下字体，按命令中的文件名保存或改成实际路径。

- 中文结构用[霞鹜文楷 Regular](https://github.com/lxgw/LxgwWenKai)，目标用[辰宇落雁体 2.0 Thin](https://github.com/Chenyu-otf/chenyuluoyan_thin/tree/6e36815b0bec9f4f948298698d00b27a5f0b65c1)。
- 英文结构用 [Patrick Hand Regular](https://github.com/google/fonts/tree/main/ofl/patrickhand)，目标用 [Caveat 可变字体](https://github.com/google/fonts/tree/main/ofl/caveat) 默认字重。

```sh
python -m pip install fonttools
python docs/holdout.py zh wen.ttf cn.ttf runs/zh
python docs/holdout.py en guide.ttf target.ttf runs/en
```

[实验脚本](docs/holdout.py) 固定字表、随机种子 744 和 500 次更新。每次指定新的输出目录。查看各自的 `samples.csv` 和 `run/test.png`（每行从左到右为输入、预测、目标），用 `run/test.csv` 复核逐字分数。首页图将相同数据按列放大并用绿色标识预测。字体版本、运行环境和设备会影响结果。本次使用 CUDA，字体文件的 SHA-256 如下。

```text
wen.ttf  9fe0868ce1910bfab748506c4d01015f257a1bcbc4ef08658b1744a6548ddc90
cn.ttf  1289e42a6d1ec995d0cb23aee89efc69fc95749fbd54a610057a3e992dc453db
guide.ttf  0f173b3e6cb6d1af25babf7f0057c5ac4ee11f9992b0469bb817e967ef4ad0fc
target.ttf  0bdb6b660482d31531b3945849fba5916b3ef8695da7024a9e6b9ee3c4157988
```

</details>

## 第一次使用

**1 · 加载 Skill**　解压后将 [homeworkfucker-handwriting-skill](skills/homeworkfucker-handwriting-skill) 整个文件夹复制到 Agent 的技能目录，保留原名。支持共享目录的客户端可用 `~/.agents/skills/`。重新加载技能。如果客户端没有技能入口，直接让它读取 [SKILL.md](skills/homeworkfucker-handwriting-skill/SKILL.md) 和相对路径下的参考文件。

**2 · 给出样本**　选几张同一人写的清晰笔记，保留完整行和页边。最好有重复出现的字或词。再附上想试写的一句话。只做分析时，需要能看图的 Agent，无需先装 PyTorch。

**3 · 复制这段话**

```text
请用 $homeworkfucker-handwriting-skill 分析这些图片中的字体和字形，学习并模仿这个人的字迹、排版、倾斜度、字号、行距、宽窄、重心、连笔方式和笔画粗细。
请用整行网络生成同风格的指定文字，不拼接原字，保持原文和标点，先生成一页 PNG 和 PDF 给我检查。请单独说明哪些字来自模型补写。
```

例如，试写「我们一起学习，我们一起进步」时，可以先对照两处「我们」。观察「我」的斜钩和「们」的间距是否自然变化，再看整行有没有忽粗忽细、上下错位或混入印刷字。

## 补充实验 · 笔画修复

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

## 运行流程

按 [标注和命令示例](skills/homeworkfucker-handwriting-skill/references/workflow.md) 依次运行 `scan`、`learn-lines` 和 `generate`。如允许复用原字，可改用 `scan`、`fit` 和 `write`。每次输出包含高清页图、整本 PDF 和逐词检查记录。建议把样本、裁片和权重放在仓库外。

安装下方依赖后，可在仓库根目录用 `python check_workflow.py /path/to/latin.ttf` 验证完整流程，替换为本机支持小写英文字母的字体。测试使用临时生成的几何图形，不包含真实手稿。

## 在本地训练

先在独立 Python 环境中打开仓库根目录，运行基础检查。默认测试会生成临时数据、短跑两个网络并检查同源样本跨组泄漏。看到 `passed` 说明检查通过，临时数据会自动清理。

```sh
python -m pip install -r skills/homeworkfucker-handwriting-skill/requirements.txt
python smoke.py
```

再按[清单示例](skills/homeworkfucker-handwriting-skill/references/experiments.md)制作 UTF-8 CSV。每次只用一位书写者，先按来源分组，再切字并核对标签。训练脚本读取单字裁片，不能直接接收整页照片。

| 你想做什么 | 准备什么 | 选哪个任务 |
| --- | --- | --- |
| 检查断笔和局部增粗能否修复 | 干净的字迹裁片，脚本会模拟损伤 | `repair` |
| 调整已有字形的比例和位置 | 手写裁片与独立绘制的同字结构图 | `shape` |

```sh
python skills/homeworkfucker-handwriting-skill/scripts/train.py samples.csv runs/r1 --task repair --steps 500
python skills/homeworkfucker-handwriting-skill/scripts/train.py samples.csv runs/s1 --task shape --steps 500
```

每次换一个新输出目录。先打开 `test.png`，用 `test.csv` 定位退步的样本，再用 `metrics.json` 查看各组均值。脚本优先使用 CUDA，也支持 CPU。writer.py 另提供整页输出。原词内部的连笔可以直接保留。跨字抬笔、真实压力以及新词连写仍需单独验证。

> **保护手稿**　只使用获准处理的样本。照片、清单和包含参考张量的 `model.pt` 请保存在公开仓库之外。分享试写图时标明合成部分。

## English

**HomeworkFucker-handwriting-skill** is a portable Agent Skill for studying handwriting from a few authorized samples. Load the [skill folder](skills/homeworkfucker-handwriting-skill) in your agent or ask it to read [SKILL.md](skills/homeworkfucker-handwriting-skill/SKILL.md). Start with a full line so the agent can inspect spacing, repeated letters and uncertain cuts.

The default line decoder generates ink from text and trained weights. Unknown symbols require training samples or declared auxiliary guides. For full-page output, follow the [workflow](skills/homeworkfucker-handwriting-skill/references/workflow.md). A vision agent supplies verified line boxes and text. The renderer exports PNG pages, a PDF and a token audit. For local training, install the requirements and run `python smoke.py` from the repository root. The two PyTorch baselines repair damaged strokes and deform independent glyph guides. The glyph baseline shows training examples, an independent guide, the prediction in green and the held-out target. Chinese and English models were trained separately on public handwriting fonts. The detailed panels show every test glyph, including regressions. The final repair examples use synthetic strokes. No private notes or trained weights are included.
