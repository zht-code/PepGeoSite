# PepGeoSite

PepGeoSite 是用于蛋白质–肽结合位点预测的肽条件几何神经网络。模型结合受体与肽的 ESM-2 残基表示、非对称交叉注意力及受体残基上的多尺度距离图，为每个受体残基输出结合概率。

本仓库提供最终模型权重、数据预处理、训练和推理代码。数据集、缓存、调参/基准评测脚本、实验日志与结果表不包含在当前版本中。

## 文件结构

```text
pepgeosite/              模型、数据加载、训练损失、验证指标和 PDB 工具
configs/pepgeosite.yaml  与发布权重对应的训练配置
weights/                最终权重的二进制分片与 SHA-256 清单
preprocess.py           从受体/肽 PDB 构建输入缓存
train.py                训练、内部验证、检查点选择与续训
predict.py              逐残基推理，输出 CSV
tests/test_smoke.py      合成输入上的前向/反向检查
requirements.txt        运行依赖
pyproject.toml          Python 包元数据
```

## 安装

建议 Python 3.10；发布验证环境使用 PyTorch 2.1.2。GPU 训练需安装与本机 CUDA 环境兼容的 PyTorch。以下为 Linux shell 示例：

```bash
git clone https://github.com/zht-code/PepGeoSite.git
cd PepGeoSite
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows 可使用 `.venv\Scripts\activate` 激活环境。所有命令从仓库根目录运行。

## 发布权重

最终模型源自服务器 `outputs/geo4_esm150_tuned/best.pt`。导出时保留全部模型张量、配套配置和验证集选定的分类阈值，移除了优化器、调度器、实验指标与选择报告。196 个模型张量与最终 `best_model_weights.pt` 逐一完全相同。

| 参数 | 发布模型 |
| --- | --- |
| 序列编码器 | ESM-2 T30 150M UR50D |
| ESM 表示维度 | 640 |
| 隐藏维度 / 注意力头数 | 192 / 4 |
| 交互层 / 几何图层 | 4 / 4 |
| 图半径 | 6、10、14 Å |
| 默认分类阈值 | 0.9299230668544769 |

为适配上传接口，17,544,706 字节的权重以 25 个 `pepgeosite.pt.partNNN` 文件存储，不需要 Git LFS。推理入口会自动合并并校验，也可以手动执行：

```bash
python -m pepgeosite.checkpoint
```

恢复得到 `weights/pepgeosite.pt`；其 SHA-256 为：

```text
b63b4dc23e71486ce783a03bd6e81b51c3ea6f582c6c8ac93626dc772db6c849
```

该文件包含 `model`、`config`、`threshold`。它可直接用于推理，也可读取 `checkpoint["model"]` 初始化网络；不含优化器状态，不能作为 `train.py --resume` 的完整续训检查点。分片缺失或校验失败时程序会报错；请完整克隆仓库。

### ESM-2 基础模型

ESM-2 是独立的预训练编码器。约 593 MB 的基础模型未重复提交到本仓库；预处理新结构时，先从 [ESM 官方项目](https://github.com/Biohub/esm-archive) 获取对应模型及配套 contact-regression 文件：

```bash
mkdir -p models
curl -fL https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t30_150M_UR50D.pt \
  -o models/esm2_t30_150M_UR50D.pt
curl -fL https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t30_150M_UR50D-contact-regression.pt \
  -o models/esm2_t30_150M_UR50D-contact-regression.pt
```

已有匹配的 ESM-2 缓存时，`predict.py` 无需加载 ESM-2。不要将旧版 T6/320 维缓存用于此发布模型。`preprocess.py` 也支持 Hugging Face 模型标识符，该可选路径需额外安装 `transformers`，并保证编码器与训练输入一致。

## 数据与预处理

输入 CSV 至少包含以下列。受体和肽分别存为 PDB 文件；路径相对于当前工作目录，也可使用绝对路径：

```csv
complex_id,pdb_id,receptor_path,peptide_path
example_A_P,example,data/raw/receptor.pdb,data/raw/peptide.pdb
```

```bash
python preprocess.py \
  --manifest data/raw/complexes.csv \
  --output-dir data/cache/esm2_t30 \
  --output-manifest data/manifests/complexes.csv \
  --esm-model models/esm2_t30_150M_UR50D.pt \
  --contact-cutoff 8.0 --radii 6 10 14 --device cuda
```

没有 GPU 时用 `--device cpu`。输出 manifest 包含 `complex_id,pdb_id,cache_path`；`cache_path` 按命令运行时的工作目录解析。失败记录写入相邻的 `.failed.csv`；程序会继续处理其他记录，训练前应检查失败清单与成功条数。更换编码器或图半径时使用新缓存目录，或加 `--overwrite`，避免复用旧缓存。

受体残基按链、残基编号和插入码排序；图坐标使用 CA，缺失时使用保留原子的质心。解析器按原子名排除以 H 开头的原子。训练标签在受体与肽任意保留原子距离严格小于 8 Å 时为正。肽坐标只用于生成标签，模型输入使用受体几何及受体/肽序列表示。

当前预处理接口需要受体和肽 PDB 文件，尚未提供受体 PDB 加肽 FASTA 的命令。推理复用相同缓存格式，其中的标签字段不会参与模型预测。

## 训练

```bash
python train.py \
  --config configs/pepgeosite.yaml \
  --manifest data/manifests/complexes.csv
```

训练按 `pdb_id` 分组进行 90%/10% 的训练/验证划分，随机种子为 30，避免同一 PDB 同时出现在两侧。模型选择使用内部验证 AUPRC，并以 MCC、AUROC 处理近似并列；分类阈值在内部验证集上确定。训练损失结合位点分类、图平滑和受体–肽配对损失。

配置文件可调整 batch size、学习率、epoch、工作进程数与输出目录。默认输出到 `outputs/default/`：

- `best.pt`：选定模型的完整检查点，包含训练状态、配置和阈值。
- `best_model_weights.pt`：仅模型 state dict，不含配置或阈值。
- `last.pt`：最新 epoch 的完整检查点，用于中断恢复。
- `resolved_config.yaml`、`history.jsonl`、`best_metrics.json`：本地训练配置和记录，Git 默认忽略。

```bash
python train.py \
  --config configs/pepgeosite.yaml \
  --manifest data/manifests/complexes.csv \
  --resume outputs/default/last.pt
```

续训需使用相同数据与兼容配置；它会恢复模型、优化器、调度器和 epoch，但不恢复随机数状态或 AMP scaler 状态，因此不是逐位确定性的恢复。

## 推理

先按上述流程构建 640 维 ESM-2 缓存，然后执行：

```bash
python predict.py \
  --checkpoint weights/pepgeosite.pt \
  --manifest data/manifests/complexes.csv \
  --output predictions/residues.csv \
  --batch-size 8 --num-workers 4
```

可使用 `--device cpu --num-workers 0` 在 CPU 上推理。显存不足时降低 `--batch-size`。默认读取权重中的阈值，可显式传入 `--threshold` 覆盖。重新训练后也可将 `--checkpoint` 指向 `outputs/default/best.pt`；裸 `best_model_weights.pt` 缺少配置与阈值，不能直接传给此入口。

输出字段为 `complex_id,residue_index,probability,prediction,threshold`。`residue_index` 从 1 开始，是解析后残基列表中的顺序编号，并非原 PDB 残基编号；对应关系可通过 `pepgeosite.pdb_utils.parse_pdb` 取得。`prediction` 为 `probability >= threshold` 的判定结果。

## 代码检查

```bash
python -c "import runpy; d=runpy.run_path('tests/test_smoke.py'); d['test_forward_and_backward']()"
```

该检查验证合成输入上的前向、损失计算和反向传播，不代表预测性能。本仓库不提供实验结果或性能声明。

## 发布范围

当前版本保留训练所必需的验证指标代码，但不包含基准评测、参数搜索、结果汇总或数据集审计脚本。数据集、ESM 基础模型、生成的预测、训练产物、缓存与日志均被 `.gitignore` 排除；最终模型的分片与清单纳入版本控制。既有 Git 历史保持不变。

本项目代码未新增授权许可证；第三方 ESM 模型和软件遵循其各自的许可条款。
