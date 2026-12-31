# HomeworkFucker-handwriting-skill

**用几张手写照片训练个人笔迹模型，让 AI 用你的书写风格写出指定内容。**

HomeworkFucker 系列的这款开源 Skill 适用于 Codex、Claude Code 等能读取技能指令并运行 Python 的 AI Agent。提供同一位书写者的授权笔记和目标文字后，视觉 Agent 会核对字形与排版，调用本地训练脚本，再生成手写页面供你检查。

[下载项目](https://github.com/yuyc17690-png/HomeworkFucker-handwriting-skill/archive/refs/heads/main.zip) · [核心功能](#核心功能) · [第一次使用](#第一次使用) · [网络架构](#网络架构) · [本地训练](#本地训练) · [中英文实验](docs/experiments.md) · [English](#english)

![训练时校对手稿并提取字词，学习个人模型 line.pt。试写时用模型和新文字生成页面。下方对比 sky、blue 样本和网络输出 blue sky。](docs/workflow.png)

**看图里的 y。** 左侧的手写体样本中，末笔向下回弯。右侧是网络直接预测的墨迹，回弯仍在，但变短了，整个词也更扁。这个例子展示了模型如何把学过的词排成新组合，也暴露了固定字格对宽高比例的影响。

<details>
<summary>复现 blue sky 示例，查看训练条件</summary>

安装下方依赖后，将 [Caveat 可变字体](https://github.com/google/fonts/tree/main/ofl/caveat) 下载到仓库外。用[示例脚本](docs/line_demo.py)从字体生成 7 个单字母和两个完整单词 `sky`、`blue`，直接构建训练样本库，跳过照片标注。脚本在新目录中训练 1,000 步，种子为 218。首页示例使用 CUDA。

```sh
python docs/line_demo.py "../Caveat[wght].ttf" ../blue-sky
```

查看 `sky.png`、`blue.png` 和 `prediction.png`。脚本重新加载权重，直接对 `blue sky` 做一次前向计算，输出白色墨迹与黑底。图中反转明暗并放大展示，未经过页面排版。训练期间两个词都见过，因此这个例子不能衡量陌生字符的生成能力或真人相似度。

字体 SHA-256 为 `0bdb6b660482d31531b3945849fba5916b3ef8695da7024a9e6b9ee3c4157988`。不同设备或字体版本可能影响结果。

</details>

## 核心功能

用固定字体排出「我们一起学习，我们一起进步」，两处「我们」往往一模一样。真实笔记里的「我」却可能有长短不同的斜钩，「们」和下一个字的距离也会变化。这个项目从重复字和连续词中学习这些差异，减少机械重复和生硬的断连。

| 功能 | 具体做法 |
| --- | --- |
| 笔迹特征分析 | 结合完整行和局部字形，观察倾斜度、字号、行距、字距、宽窄、重心、连笔方式和笔画粗细。 |
| 少样本训练 | 提取清晰单字和完整短语，为同一字词保留多种写法，按书写者分别训练并保存模型。 |
| 整行笔迹生成 | 结合相邻字符预测整行墨迹。样本里同一个字有多种写法时，生成时可从中选择。 |
| 自动排版与导出 | 按指定文字排版，输出高清 PNG、PDF 和逐词检查记录，方便核对内容与笔迹。 |
| 字形补全与修复（实验） | 用独立结构图辅助生成缺少样本的字，并测试断笔修复。[查看中英文对照与失败案例](docs/experiments.md) |

**适用场景**包括个人笔记数字化、个性化手写笔记和文创设计。研究者也可以用同一份手稿对比不同样本量下的字形、连笔和间距，开展书写习惯、少样本学习与生成模型实验。

## 第一次使用

**1 · 加载 Skill**　解压后将 [homeworkfucker-handwriting-skill](skills/homeworkfucker-handwriting-skill) 整个文件夹复制到 Agent 的技能目录，保留原名。支持共享目录的客户端可用 `~/.agents/skills/`。重新加载技能。如果客户端没有技能入口，直接让它读取 [SKILL.md](skills/homeworkfucker-handwriting-skill/SKILL.md) 和相对路径下的参考文件。

**2 · 给出样本**　选几张同一人写的清晰笔记，保留完整行和页边。最好有重复出现的字或词。再附上想试写的一句话。只做分析时，需要能看图的 Agent，无需先装 PyTorch。

**3 · 复制这段话**

```text
请用 $homeworkfucker-handwriting-skill 分析这些图片中的字体和字形，学习并模仿这个人的字迹、排版、倾斜度、字号、行距、宽窄、重心、连笔方式和笔画粗细。
请用整行网络生成同风格的指定文字，不拼接原字，保持原文和标点，先生成一页 PNG 和 PDF 给我检查。请列出缺字和使用辅助结构的字，说明哪些地方需要复核。
```

例如，试写「我们一起学习，我们一起进步」时，可以先对照两处「我们」。观察「我」的斜钩和「们」的间距是否自然变化，再看整行有没有忽粗忽细、上下错位或混入印刷字。

## 网络架构

项目用 Python 串联视觉 Agent、OpenCV 图像处理和 PyTorch 训练。目标文本包含常用汉字时，训练脚本自动选择 [DetailInk](skills/homeworkfucker-handwriting-skill/scripts/detail.py)。纯英文示例继续使用 LineInk，生成脚本可读取旧版 LineInk 权重。训练和推理均可在本地运行。

**个人笔迹存在哪里？** 每位书写者单独训练一份 `line.pt`。它保存网络权重、字符表和候选写法等信息，供生成脚本读取。它无法像 TTF 或 OTF 那样安装到系统字体目录。

### 中文手稿如何保留连写和细笔

给长行中的连写词标出起止位置，单独排除切断笔画的孤字。网络为每份真实写法及其词内位置分配编号，以 64 × 64 的字格学习。排版时参考同一位书写者的笔宽中位数，调节字重后检查笔画是否意外连在一起或断开。可疑位置局部回退，并记入检查记录。

[查看标注和检查示例](skills/homeworkfucker-handwriting-skill/references/workflow.md#中文训练与检查) · [中文回归测试](check_detail.py)

### 英文示例使用的 LineInk

![字符与写法分别嵌入，投影后沿整行拼接，经过三级卷积上采样输出墨迹概率。训练时与样本比较并用 AdamW 更新参数。](docs/lineink.png)

### Skill 怎样驱动训练

1. **视觉 Agent 核对原稿。** [SKILL.md](skills/homeworkfucker-handwriting-skill/SKILL.md) 指导 Agent 逐行确认文字和边界。遇到两字共用一笔时，保留整个词，另找清晰单字作参考。运行 [scan](skills/homeworkfucker-handwriting-skill/scripts/writer.py) 后检查切分图，排除横线和邻字残笔。
2. **训练脚本更换相邻字符。** [learn-lines](skills/homeworkfucker-handwriting-skill/scripts/line_ink.py) 用六个字符位置训练。DetailInk 从开始就混合完整词和单字组合。LineInk 在约三分之一训练步数后加入随机组合。
3. **网络根据墨迹误差调整参数。** 两种网络都沿宽度拼接特征，跨字卷积，再用三轮 PixelShuffle 放大。DetailInk 使用加权平方误差、绝对误差和二元交叉熵。LineInk 使用加权二元交叉熵和双尺度 Dice 损失。AdamW 根据梯度更新网络。
4. **生成脚本试写新句。** `generate` 优先匹配学过的长词，用整行上下文预测墨迹。随后程序处理字距、上标和基线，导出 PNG、PDF 和检查记录。试写时无需重新读取原稿。

> **缺字怎么办？** 默认流程会指出缺少的字符。优先补采后重新训练，也可以明确指定 `--guide` 辅助，辅助字会记入 `line.json`。网络可能记住训练短语。要判断学习效果，请另留几行手稿，训练后对照同一段文字检查字距、重复字和连笔。

## 本地训练

在独立 Python 环境中进入仓库根目录。按[标注示例](skills/homeworkfucker-handwriting-skill/references/workflow.md)准备照片、`boxes.json` 和 UTF-8 编码的 `target.txt`。以下命令将数据放在仓库的上一级目录，首次运行请使用新的模型和输出目录。

```sh
python -m pip install -r skills/homeworkfucker-handwriting-skill/requirements.txt
python skills/homeworkfucker-handwriting-skill/scripts/writer.py scan ../person --input ../boxes.json
# 核对切分结果后再训练
python skills/homeworkfucker-handwriting-skill/scripts/writer.py learn-lines ../person --input ../target.txt --steps 3200
python skills/homeworkfucker-handwriting-skill/scripts/writer.py generate ../person --input ../target.txt --out ../proof
```

| 阶段 | 打开哪些文件 | 重点检查 |
| --- | --- | --- |
| 提取样本 | `person/cuts.json`、`person/bank.npz` | 标签是否正确，是否切掉连笔 |
| 训练模型 | `person/line.json`、`person/line.pt` | 样本数、训练步数、辅助字清单 |
| 检查页面 | `proof/page-01.png`、`proof/pages.pdf`、`proof/audit.json` | 对照原文检查缺字、误连、断笔和错位 |

只使用获准处理的手稿。照片、裁片、个人权重和试写结果请留在公开仓库之外。分享生成页面时标明合成来源。

## 其他模式与实验

| 想验证什么 | 入口 |
| --- | --- |
| 保留原词的墨迹和连写，允许复用原图 | [fit 与 write](skills/homeworkfucker-handwriting-skill/references/workflow.md) |
| 提供独立结构图后，能否调整未见字符的形态 | [汉字对照](docs/experiments.md#中文对照) · [英文字母对照](docs/experiments.md#英文对照) |
| 模拟断笔与局部增粗，检查修复是否误伤正常笔画 | [笔画修复实验](docs/experiments.md#笔画修复) |
| 检查脚本能否运行 | [流程测试](check_workflow.py) · [单字网络测试](smoke.py) |

## English

Train a separate **DetailInk** (Han text) or **LineInk** checkpoint for each writer using authorized notes. A vision agent verifies transcripts and marks samples. PyTorch learns from isolated characters and short phrases. The renderer takes the checkpoint and new text, then exports PNG pages, a PDF and an audit file. Missing symbols require additional samples or an explicit guide.

The [blue sky demo](docs/line_demo.py) recombines two known words from a public font. The [Chinese and English glyph experiments](docs/experiments.md) test a separate model with independent character guides. No personal samples or weights are included. See the [skill](skills/homeworkfucker-handwriting-skill/SKILL.md) and [workflow](skills/homeworkfucker-handwriting-skill/references/workflow.md) for setup.
