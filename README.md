# Homework Fucker

**HomeworkFucker-handwriting** · 少样本个人笔迹学习与验证

A portable Agent Skill with two PyTorch baselines. Analyze a writer’s samples, repair damaged strokes and adapt independently drawn glyph guides. Bring your own authorized data. No handwriting samples, trained weights or API keys are included.

## 快速开始 / Quick start

1. 下载仓库，将 [homeworkfucker-handwriting](skills/homeworkfucker-handwriting) 整个目录复制到宿主的技能目录，保留目录名。支持共享目录的客户端可放在 `~/.agents/skills/`。重新加载后按宿主方式调用。只有 OpenAI 界面使用可选的 `agents/openai.yaml` 元数据。
2. If your agent has no skill loader, ask it to read [SKILL.md](skills/homeworkfucker-handwriting/SKILL.md) and resolve files relative to that document. A chat-only client can plan the work. Training requires Python execution and access to your files.
3. 需要训练时，在独立 Python 环境中从仓库根目录运行以下命令。仅阅读流程无需安装依赖。

```sh
python -m pip install -r skills/homeworkfucker-handwriting/requirements.txt
python smoke.py
```

测试在临时目录生成几何折线，短跑两种网络并检查数据泄漏拦截。通过只说明执行链路可用。脚本优先使用 CUDA，也可在 CPU 上运行。

### 调用示例

> 请用 $homeworkfucker-handwriting 分析这批授权笔记。保留连续词组，标出重复字和缺字，先给一行原稿、基线和候选对照。数据够时再训练，分别报告改善和退步。

> Read SKILL.md and audit the attached samples. Identify uncertain labels and missing glyphs. Compare the baseline with held-out predictions before accepting any edits.

## 从笔记到模型

先按书写者、原页和书写事件分组，再切字。保留词组、基线与相邻字距。由 Agent 或人工核对文字和切口后制作 UTF-8 CSV，字段为 `writer,label,parent,path,split,guide`。每次只训练一人，划分 train、val、test。详见[清单示例和评估流程](skills/homeworkfucker-handwriting/references/experiments.md)。

| 任务 | 输入 | 需要核对 |
| --- | --- | --- |
| repair | 清洁的深色字迹裁片，脚本模拟缺损 | 断笔是否修复，原本完整的笔画是否误改 |
| shape | 手写裁片和独立绘制的同字结构图 | 部件比例和重心，不能凭空补出缺失结构 |

```sh
python skills/homeworkfucker-handwriting/scripts/train.py samples.csv runs/r1 --task repair --steps 500
python skills/homeworkfucker-handwriting/scripts/train.py samples.csv runs/s1 --task shape --steps 500
```

每次使用新的输出目录。查看 `test.png` 的输入、预测和目标，再对照 `metrics.json`、`test.csv` 与整行试排。像素重合度无法衡量个人风格。整行布局、连笔判别和跨作者迁移在实验指南中列为扩展方向。仓库未提供整页自动生成器。

**隐私**　请把原始照片、清单和训练结果放在仓库外。`model.pt` 包含参考张量。分享前检查文件清单，只使用获得授权的手稿，明确标注合成结果。
