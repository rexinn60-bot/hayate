<div align="center">

# HAYATE · 疾风

**v0.1 — 「下忍 / Genin」阶段**

一个小小神经笔画解码器：用矢量笔画手绘风画一只Q版忍者，并一口气画出 1–3 帧小动画。  
从零训练，全程跑在 GitHub Actions 的 2 核 CPU 上，大约两分钟。

</div>

---

## 效果图 · 三帧初试（v0.1）

同一组风格潜码 `z`，只改变帧时间 `t = 0.00 / 0.50 / 1.00`：

![three frames](docs/hayate_v0.1_frames.png)

- **Frame 1 · t=0.00 · 待机**：抱拳站好，围巾飘动
- **Frame 2 · t=0.50 · 呼吸**：身体微微上浮，围巾换一个波形
- **Frame 3 · t=1.00 · 结印**：右手竖起两指结印，左手甩出苦无，手里剑出现

![growth](docs/hayate_v0.1_growth.png)

> 成长记录：同一个 `z`、同一帧 `t=0.5`，从随机初始化的一团墨点，到第 1 轮像模像样，再到第 150 轮的干净线稿。

![variety](docs/hayate_v0.1_variety.png)

> 潜码采样：同一个模型，换随机的 `z ~ N(0, I)`，发型、围巾、站姿、歪头、护额徽记都会变。

![loss](docs/hayate_v0.1_loss.png)

---

## 这是什么

| 项目 | 内容 |
|---|---|
| 名字 | **Hayate（疾风）** |
| 阶段 | v0.1 · 下忍（Genin）——主要成长期 |
| 模型 | `HayateNet`：MLP（9 → 256 → 256 → 256 → 2608），SiLU，**804,400** 参数 |
| 输入 | 8 维风格潜码 `z` + 1 维帧时间 `t ∈ [0, 1]` |
| 输出 | **2608 维** = 88 个笔画槽（52 条墨线 + 36 个填色块）共 **1304 个矢量点** |
| 损失 | 归一化笔画坐标上的 MSE（最终 ≈ 2.2e-5） |
| 训练数据 | 6144 条程序化「忍者笔画语法」样本（`hayate/gen.py`） |
| 训练 | 150 epochs × 24 batch（batch 256）= 3600 steps，AdamW + 余弦退火，Actions 实测 64 秒 |
| 训练环境 | GitHub Actions `ubuntu-latest`（2 核 CPU，无 GPU）→ 见 `.github/workflows/train.yml` |
| 渲染 | 纯 PIL：每个笔画槽加低频「手抖」噪声 + 纸张颗粒，输出 1024×1024 手绘感线稿 |

## 它是怎么「学会画画」的

1. **笔画语法（数据配方）**：`hayate/gen.py` 把一只Q版忍者拆成 88 个带顺序的笔画槽——
   脸、发、护额（金属牌 + 漩涡徽记 + 飘带）、面罩、围巾、马甲、腰带、胳膊、苦无、手里剑、裤腿、绷带、草鞋……
   每根线都是可采样的矢量折线；`t` 从 0→1 会驱动三组关键帧曲线：呼吸上浮、围巾波形推进、结印抬臂 + 苦无 + 手里剑。
2. **神经笔画解码器**：模型只学一件事——(z, t) → 全部笔画点的坐标（2608 个数）。
   它并不知道「手」「围巾」这些概念，只输出点；颜色和笔宽由槽位模板（`slot_template.json`）固定。
3. **手绘感渲染**：`hayate/render.py` 把点重新画出来时，给每一笔加上低频抖动、圆头笔触和纸纹——
   模型负责「画什么」，渲染器负责「像手画的」。

> 角色为原创设计，只借鉴「忍者动漫」的气质（护额、面罩、围巾、结印、苦无、手里剑），不包含任何既有作品的角色或素材。

## 成长路线（主要成长期）

| 阶段 | 版本 | 目标 | 状态 |
|---|---|---|---|
| 忍者学校 Academy | v0.0 | 笔画语法 + 渲染器跑通 | ✅ |
| **下忍 Genin** | **v0.1** | **单角色 3 帧、z→笔画 端到端训练** | ✅ 当前 |
| 中忍 Chunin | v0.2 | 8–12 帧循环动画 + 更多动作（跑、跳、投掷） | ⏳ |
| 特别上忍 | v0.3 | 多个角色 / 多种造型 + 表情系统 | ⏳ |
| 上忍 Jonin | v0.4 | 自回归笔画序列模型（SketchRNN 式），逐笔生成本身 | ⏳ |

## 仓库结构

```
hayate/
  gen.py      忍者笔画语法（数据配方）：z, t → 88 个笔画槽
  model.py    HayateNet 模型定义（0.8M 参数）
  render.py   手绘感渲染器 / GIF / 成长拼图 / 损失曲线
train.py      一键训练 + 产出全部效果图
sample.py     用训练好的 checkpoint 随机采样新帧
.github/workflows/train.yml   GitHub Actions 训练流水线
docs/         效果图
```

## 复现

```bash
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 pillow==10.4.0
python train.py --out out          # 约 2 分钟（2 核 CPU）
python sample.py --ckpt out/hayate_v0.1.pt --meta out/slot_template.json --seed 7 --out my_sample
```

也可以在 GitHub 的 **Actions → Train Hayate → Run workflow** 手动触发；每次运行会把 `out/`（模型、损失曲线、三帧图、成长记录、采样图）上传为 artifact `hayate-v0.1-results`。