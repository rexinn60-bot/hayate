<div align="center">

# HAYATE · 疾风

**v0.2.1 — 「中忍 / Chunin」阶段 · 难度场景 × 动漫镜头**

v0.1 下忍：3 帧测试 → **v0.2 中忍：6 个动漫镜头 × 8 帧 + 场景/特效库** → **v0.2.1：相机空间增强，把镜头极限再推远 ~50–60%**。  
一个小小神经笔画解码器：用矢量笔画手绘风画一只原创 Q 版忍者，从零训练，全程跑在 GitHub Actions 的 2 核 CPU 上，一次训练约 3–4 分钟。

</div>

---

## 本轮升级一览

| | v0.1 下忍 | v0.2 中忍 | v0.2.1 中忍·改 |
|---|---|---|---|
| 镜头 | 1 个正面 | **6 个动漫相机**（正面/仰拍/大特写/俯拍/动作远景/月夜） | 6 个 + 相机空间增强 |
| 帧数 | 3 帧 | **8 帧 × 6 镜头 = 48 帧** | 8 帧 × 6 镜头 |
| 笔画槽 | 88 | **122**（+7 场景底 + 27 前景特效） | 122 |
| 输入 | 9 维（z8 + t） | **22 维**（z8 + t + 相机7 + 镜头独热6） | 22 |
| 输出 | 2608 维 | **3332 维**（1666 个矢量点） | 3332 |
| 参数量 | 804,400 | **1,282,692** | 1,282,692 |
| 训练数据 | 6144 | **8192** | 8192（60% 样本带相机扰动） |
| 超纲相机探测 | — | ❌ close_up ×1.5 崩坏 | ✅ 三例全站住，新极限 zoom ≈ 3.9 |
| 自动质检 | — | ✅ 4/4 PASS | ✅ 4/4 PASS |

---

## v0.2 — 中忍 / Chunin：难度场景 + 动漫视角

v0.1 只会「正面站桩」画一只忍者；v0.2 开始练**镜头感**：同一只忍者、同一组潜码 `z`，只换相机参数和镜头编号，就要画出 6 种完全不同的动漫分镜，再配上各自场景与特效，每个镜头连续画 8 帧。

![six views](docs/hayate_v0.2_six_views.png)

| 镜头 | 相机语言（8 帧内插值） | 场景 / 特效槽（27 个前景 + 7 个场景底） |
|---|---|---|
| `hero` 标准正面 | zoom 1.00→1.04，pan 上摇 2 px | 落地影子 |
| `low_angle` 低机位仰拍 | zoom 1.02→1.08 · roll −.13→−.16 · yaw .16→.18 · pitch −.32→−.34 · f 1.35 | 3 条速度线 + 3 团扬尘 + 拉长影子 |
| `close_up` 面部大特写 | zoom 2.30→2.46 · yaw .24→.22 · roll .05→.04 · f 3.4 | 12 条漫画集中线 |
| `high_angle` 俯拍 | zoom .95→1.00 · roll .11→.13 · yaw −.18→−.16 · pitch .40→.38 · f 1.55 | 2 朵云 + 2 条速度线 + 压扁影子 |
| `action_wide` 动作远景 | zoom .70→.76 · pan 横移 · yaw .20→.22 · roll .09→.12 · f 1.3 | 月亮 + 4 条速度线 + 2 把飞行苦无（带拖尾）+ 3 团尘 + 2 片叶子 |
| `moon_night` 月夜对峙 | zoom .95→1.00 · yaw −.10→−.08 · f 2.6 | 大月亮 + 2 朵云 + 2 片叶子 |

每个镜头都是同一套 8 帧动作编排（`t = k/7`）：

**ready → crouch → windup → throw → recover → seal → shuriken → pose**

![action wide 8 frames](docs/hayate_v0.2_shot_action_wide.png)

![close up 8 frames](docs/hayate_v0.2_shot_close_up.png)

![low angle 8 frames](docs/hayate_v0.2_shot_low_angle.png)

### v0.2 模型卡

| 项目 | 内容 |
|---|---|
| 模型 | `HayateNet` MLP（22 → 320 → 320 → 320 → 3332），SiLU，**1,282,692** 参数 |
| 输入 | `z`(8) + 帧时间 `t`(1) + 相机 `cam`(7) + 镜头 one-hot(6) = **22 维** |
| 输出 | **3332 维** = 122 个笔画槽（7 场景底 + 88 角色 + 27 前景特效）共 1666 个矢量点 |
| 训练数据 | 8192 条程序化样本（z ~ N(0,1)，6 镜头均匀，55% 落在 8 个关键帧） |
| 训练 | 240 epochs × 32 batch = 7680 steps，AdamW + 余弦退火；Actions 训练 170 秒 |
| 损失 | 归一化坐标 MSE，final ≈ 7.8e-5，best ≈ 5.9e-5 |

![growth v0.2](docs/hayate_v0.2_growth.png)

![loss v0.2](docs/hayate_v0.2_loss.png)

### 它达到「起始动画标准」了吗？—— 自动质检（`stress_v02.py`）

48 帧逐帧与程序化真值对比（模型输出 vs. 生成器真值）：

| 镜头 | 点位 RMSE | 帧间连续性（模型/真值） | 包围盒漂移 | 判定 |
|---|---|---|---|---|
| hero | 0.69 px | 0.98 | 0.9 px | ✅ |
| low_angle | 2.10 px | 0.95 | 7.2 px | ✅ |
| close_up | 1.52 px | 0.98 | 1.2 px | ✅ |
| high_angle | 1.98 px | 1.00 | 1.9 px | ✅ |
| action_wide | 1.80 px | 1.02 | 6.6 px | ✅ |
| moon_night | 0.71 px | 1.05 | 1.7 px | ✅ |

门槛：全部有限值 / 最大点位 RMSE ≤ 8 px / 连续性比值 ∈ [0.75, 1.25] / 包围盒漂移 ≤ 24 px → **4/4 PASS**。  
48 帧无 NaN、无塌缩、动作节奏与真值几乎一致 → **达到起始动画标准**。

### 极限测试：把相机推到训练分布之外（OOD）

![v0.2 ood stress](docs/hayate_v0.2_ood_stress.png)

| 超纲相机（超出预设 1.5–1.7 倍） | v0.2 结果 |
|---|---|
| `close_up` ×1.5：zoom 3.4 · yaw 0.45 · roll 0.35 | ❌ 崩坏：眼睛变形、护额碎裂 |
| `low_angle` ×1.7：pitch −0.60 · roll −0.32 | ⚠️ 大体站住，五官略乱 |
| `action_wide` ×0.75：zoom 0.55 · yaw 0.42 · roll 0.28 | ⚠️ 可读，腿部略有重影 |

**v0.2 的极限边界 ≈ 近景特写 zoom 2.5–3 / yaw 0.35**：预设范围内（最难 close_up zoom 2.46）完全达标，但一出分布就迅速变脆。

---

## v0.2.1 — 后续调整：三角分布相机增强

针对上面的极限边界，只改了一件事：训练时以 60% 概率给相机参数加**三角分布扰动**（`--cam-jitter 0.6`）：
zoom ×(1 ± 0.42)，pan ±16 px，roll ±0.28，yaw ±0.22，pitch ±0.26，f ×(1 ± 0.28)——峰值在 0、越往外越稀，把预置镜头外扩约 1.4–1.6 倍。
数据量、模型、训练轮数全部不变（8192 样本 / 1.28M 参数 / 240 epochs，Actions 训练 198 秒，final loss 1.02e-4）。

### 同分布质检：依然 PASS

| 镜头 | RMSE (v0.2 → v0.2.1) | 连续性 (v0.2 → v0.2.1) | 包围盒漂移 (v0.2 → v0.2.1) |
|---|---|---|---|
| hero | 0.69 → 0.78 px | 0.98 → 0.99 | 0.9 → 3.9 px |
| low_angle | 2.10 → 2.26 px | 0.95 → 0.97 | 7.2 → 6.6 px |
| close_up | 1.52 → 1.85 px | 0.98 → 0.98 | 1.2 → 1.3 px |
| high_angle | 1.98 → 2.02 px | 1.00 → 1.02 | 1.9 → 16.0 px |
| action_wide | 1.80 → 2.05 px | 1.02 → 1.01 | 6.6 → 6.4 px |
| moon_night | 0.71 → 0.76 px | 1.05 → 1.04 | 1.7 → 0.9 px |

4/4 PASS；点位误差只上升 0.05–0.4 px，肉眼几乎不可分辨。

![v0.2.1 six views](docs/hayate_v0.2.1_six_views.png)

![v0.2.1 close up 8 frames](docs/hayate_v0.2.1_shot_close_up.png)

![v0.2.1 action wide 8 frames](docs/hayate_v0.2.1_shot_action_wide.png)

### 超纲相机复测：三例全部站住

![v0.2.1 ood stress](docs/hayate_v0.2.1_ood_stress.png)

| 超纲相机 | v0.2 | v0.2.1 |
|---|---|---|
| close_up ×1.5（zoom 3.4 · yaw .45） | ❌ 崩坏 | ✅ 完整大特写 |
| low_angle ×1.7（pitch −.60 · roll −.32） | ⚠️ 略乱 | ✅ 干净仰拍 |
| action_wide ×0.75（zoom .55 · yaw .42） | ⚠️ 重影 | ✅ 干净远景 |

### 新的极限在哪里？（`probe_extreme.py`）

![v0.2.1 extreme probe](docs/hayate_v0.2.1_extreme_probe.png)

| 更极端的探测相机 | v0.2.1 结果 |
|---|---|
| close_up A：zoom 3.9 · yaw .45 · roll .35 | ✅ 站住 |
| close_up B：zoom 4.6 · yaw .55 · roll .45 | ⚠️ 开始变形（瞳孔走形） |
| low_angle A：zoom 1.35 · pitch −.75 · roll −.42 | ✅ 站住 |
| low_angle B：zoom 1.50 · pitch −.90 · roll −.50 | ✅ 仍可读（头部稍散） |
| action_wide A：zoom .45 · yaw .50 | ✅ 站住 |
| action_wide B：zoom .36 · yaw .60 · roll .40 | ✅ 仍可读（很小、略潦草） |

**调整后的新边界 ≈ close_up zoom 3.9**（4.6 才开始弯）：同样 1.28M 小模型、同样 3 分多钟 CPU 训练，仅加一项数据增强就把可用镜头区间拓宽约 50–60%。

动图（v0.2.1）：`docs/hayate_v0.2.1_close_up.gif`、`docs/hayate_v0.2.1_action_wide.gif`  
完整质检与指标：`docs/hayate_v0.2_eval.json` / `docs/hayate_v0.2_metrics.json` / `docs/hayate_v0.2.1_eval.json` / `docs/hayate_v0.2.1_metrics.json`

---

## v0.1 回顾 — 下忍 / Genin：三帧初试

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

## 它是什么

| 项目 | 内容 |
|---|---|
| 名字 | **Hayate（疾风）** |
| 阶段 | **v0.2.1 · 中忍（Chunin）**——主要成长期；v0.1 下忍（Genin）已完成 |
| 模型 | `HayateNet`：MLP（22 → 320 → 320 → 320 → 3332），SiLU，**1,282,692** 参数 |
| 输入 | 8 维风格潜码 `z` + 1 维帧时间 `t ∈ [0, 1]` + 7 维相机 + 6 维镜头 one-hot |
| 输出 | **3332 维** = 122 个笔画槽（7 场景底 + 88 角色 + 27 前景特效）共 1666 个矢量点 |
| 损失 | 归一化笔画坐标上的 MSE（v0.2.1 final ≈ 1.0e-4） |
| 训练数据 | 8192 条程序化「忍者笔画语法 + 分镜语法」样本（`hayate/gen.py` + `hayate/gen_v2.py`） |
| 训练 | 240 epochs × 32 batch（batch 256）= 7680 steps，AdamW + 余弦退火；Actions 实测 170–200 秒 |
| 训练环境 | GitHub Actions `ubuntu-latest`（2 核 CPU，无 GPU）→ `.github/workflows/train_v02.yml` |
| 渲染 | 纯 PIL：每个笔画槽加低频「手抖」噪声 + 纸张颗粒，输出 1024×1024 手绘感线稿 |

## 它是怎么「学会画画」的

1. **笔画语法（数据配方）**：`hayate/gen.py` 把一只Q版忍者拆成 88 个带顺序的笔画槽——脸、发、护额（金属牌 + 漩涡徽记 + 飘带）、面罩、围巾、马甲、腰带、胳膊、苦无、手里剑、裤腿、绷带、草鞋……每根线都是可采样的矢量折线；`t` 从 0→1 驱动 8 帧动作弧线：下蹲、蓄力、投掷、收势、结印、手里剑出现、定格。
2. **分镜语法（v0.2 新增）**：`hayate/gen_v2.py` 加入相机模型（zoom / pan / roll / yaw / pitch / 透视 f），先用 3D 姿态做透视投影再叠镜头偏移；同一个画面随相机变化，场景/特效槽按镜头填充（月亮、云、速度线、集中线、飞行苦无、扬尘、叶子）。
3. **神经笔画解码器**：模型只学一件事——(z, t, cam, shot) → 全部笔画点的坐标（3332 个数）。它并不知道「手」「围巾」这些概念，只输出点；颜色和笔宽由槽位模板（`slot_template.json`）固定。
4. **手绘感渲染**：`hayate/render.py` 把点重新画出来时，给每一笔加上低频抖动、圆头笔触和纸纹——模型负责「画什么」，渲染器负责「像手画的」。

> 角色为原创设计，只借鉴「忍者动漫」的气质（护额、面罩、围巾、结印、苦无、手里剑），不包含任何既有作品的角色或素材。

## 成长路线（主要成长期）

| 阶段 | 版本 | 目标 | 状态 |
|---|---|---|---|
| 忍者学校 Academy | v0.0 | 笔画语法 + 渲染器跑通 | ✅ |
| 下忍 Genin | v0.1 | 单角色 3 帧、z→笔画 端到端训练 | ✅ |
| **中忍 Chunin** | **v0.2 / v0.2.1** | **6 个动漫镜头 × 8 帧 + 场景特效 + 相机极限探测** | ✅ 当前 |
| 特别上忍 | v0.3 | 多个角色 / 多种造型 + 表情系统 | ⏳ |
| 上忍 Jonin | v0.4 | 自回归笔画序列模型（SketchRNN 式），逐笔生成本身 | ⏳ |

## 仓库结构

```
hayate/
  gen.py      忍者笔画语法（数据配方 v0.1）：z, t → 88 个笔画槽
  gen_v2.py   分镜语法（v0.2）：相机模型 + 场景/特效槽 → 122 个笔画槽
  model.py    HayateNet 模型定义（0.8M–1.28M 参数）
  render.py   手绘感渲染器 / GIF / 成长拼图 / 损失曲线
train.py       v0.1 一键训练 + 产出全部效果图
sample.py      用训练好的 checkpoint 随机采样新帧
train_v02.py   v0.2 / v0.2.1 一键训练（--tag, --cam-jitter）
stress_v02.py  超纲相机压力测试 + 「起始动画标准」自动质检
probe_extreme.py  v0.2.1 新极限探测图
pack_docs.py   打包紧凑文档包（Actions 用）
.github/workflows/train.yml     v0.1 训练流水线
.github/workflows/train_v02.yml v0.2.1 训练 + 质检 + 压力测试流水线
docs/         效果图与质检 JSON
```

## 复现

```bash
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 pillow==10.4.0

# v0.1（下忍，3 帧）
python train.py --out out

# v0.2（中忍，无相机增强）
python train_v02.py --out out --tag v0.2

# v0.2.1（中忍·改，三角分布相机增强 60%）
python train_v02.py --out out --tag v0.2.1 --cam-jitter 0.6
python stress_v02.py --ckpt out/hayate_v0.2.1.pt --meta out/slot_template.json --out out --tag v0.2.1
python probe_extreme.py --ckpt out/hayate_v0.2.1.pt --meta out/slot_template.json --out docs --tag v0.2.1
```

也可以在 GitHub 的 **Actions → Train Hayate → Run workflow** 手动触发；每次运行会上传 `out/`（全量产物）和 `out_docs/`（紧凑文档包）两个 artifact。