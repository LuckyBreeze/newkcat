# M6、M7 与固定权重融合

本目录独立运行，包含两个研究模型、训练所需的共用函数及两个固定权重对照。所有命令在本目录运行。仓库不附带实验数据、预计算特征、训练权重或预测结果。

| 输出列 | 读出 | 实现 |
|---|---|---|
| `M6_Decoupled2D` | 语义预测 S6、反应修正后预测 F6 和 ExtraTrees T6 的样本级融合 | [M6 主干与门控](m6_decoupled_net.py) |
| `M6_static_FT` | F6 + T6 | [固定融合](fixed_fusion.py) |
| `M7_RxnOp2D` | 语义预测 S10、含残差记忆的预测 M 与 ExtraTrees T7 的样本级融合 | [M7 主干、记忆与门控](m7_rxnop_mem_net.py) |
| `M7_static_ST` | S10 + T7 | [固定融合](fixed_fusion.py) |

S10 指联合训练后的十模型语义读出。S+T 推理不使用反应修正、记忆读出和动态权重，训练时仍保留原神经主干。M6 和 M7 的树分支使用不同的特征。两个固定对照分别在各自的训练折外预测上最小化均方误差，权重非负且和为一。

## 环境与测试

建议使用单独的 Python 3.10 或 3.11 环境。安装适配计算平台的 PyTorch 后执行以下命令。

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_readouts
```

测试覆盖两个主干的合成输入前向计算、残差关系、固定融合的内部解与边界解和异常输入。只测试固定融合时，仅需 NumPy 和 `python -m unittest -v test_readouts.ReadoutTests`。

## 输入

[数据读取代码](experiment_data.py) 默认从当前目录下的 `data` 读取。可在启动前设置 `KCAT_DATA_ROOT` 指向已有目录。

```text
data/
  datasets/<scenario>/{train,valid,test}.csv
  shared_features/rows.json
  shared_features/catapro.npy
```

- 每个划分需要三张表。每行使用唯一的 `row_uid`，并含 `sequence`、`substrate`、`reaction_smiles`、`log10kcat_max`。非随机划分还需要 `cluster_id`。随机划分可提供 `sequence_id`。保留原有行序与分组标签。
- `rows.json` 是包含 `row_uid` 和 `label` 的对象列表。标签为以每秒为单位的周转数的常用对数。与该列表逐行对齐的 `catapro.npy` 形状为 N × 1959，依次拼接 ProtT5 1024 维、MolT5 768 维和 MACCS 167 维。
- 需要多个输入目录时，用 `KCAT_SPLITS` 指向蛋白及随机划分的父目录，`KCAT_CHEM_SPLITS` 指向包含 BM、Tanimoto04 的目录，`KCAT_SHARED` 指向包含上述 JSON 和 NPY 的目录。
- M7 还需要额外的表示。优先将 `KCAT_M7_NPZ` 指向与同一份 `rows.json` 对齐的 NPZ。键为 `esm2_mean`、`esm2_std`（各 N × 1280）和 `smiles_trfm`（N × 1024）。必须保留相同的行序，程序只能检查维度。
- 如果需要从预计算表示汇总 M7 特征，参见 [prepare_m7_shared_features.py](prepare_m7_shared_features.py)。默认从 `data/esm` 读取按清洗序列 SHA-256 命名的 `seq_<hash>.pdb.pt` 残基张量，从 `data/smiles/<scenario>/<split>_smiles.npy` 读取五个非化学划分的表示。也可以用 `KCAT_ESM` 和 `KCAT_SMILES` 指定目录。此步骤依赖已有表示，不下载预训练模型。

## 七场景训练与评价

```bash
python run_final_test_m6_decoupled_7scenes.py --scenario cluster40 --seed 1024 --out-root runs
python run_final_test_m7_7scenes.py --scenario cluster40 --seed 1024 --out-root runs
```

支持 `random`、`cluster40`、`cluster60`、`cluster80`、`cluster90`、`BM`、`Tanimoto04`。每次运行一个场景与种子。原实验使用 1024、42、668。可通过 `--device cpu` 或 `--device cuda:0` 指定设备。运行前确认有足够的内存与磁盘空间。

神经分支使用两轮分组五折交叉拟合。固定融合只用训练标签和训练折外预测拟合权重。原版 M7 的记忆系数使用训练折外残差做内部选择，再用全部训练折外残差估计，未对整个记忆与门控链逐层嵌套交叉拟合。

输出位于 `<out-root>/final_test_7scenes/{m6_decoupled,m7_rxnop_mem}/<scenario>_seed<seed>/`。

- `test_predictions.csv` 保存各分支、固定融合和动态融合预测。
- `metrics_test.csv` 保存 RMSE、MAE、R²、Pearson 和 Spearman。
- `summary.json` 记录固定权重、门控参数及指标。`cache/` 保存中间预测。运行器沿用预测缓存机制，不导出全部可部署的神经折权重或树估计器。
- 同一输出目录会复用已有缓存。更换数据、行序、表示或配置时使用新的输出目录。不要将新运行写入历史实验目录。

## 只重算固定融合

若已具备同一划分、同一种子且逐行对齐的折外预测和待评分预测，可跳过主干训练。准备两个 NPZ 文件，每个键对应一维数值数组。

| 文件 | 训练行，顺序一致 | 待评分行，顺序一致 |
|---|---|---|
| `ft.npz` | `y_train`、`F6_oof`、`T6_oof` | `F6`、`T6` |
| `st.npz` | `y_train`、`S10_oof`、`T7_oof` | `S10`、`T7` |

```bash
python fixed_fusion.py M6_static_FT ft.npz runs/ft
python fixed_fusion.py M7_static_ST st.npz runs/st
```

输出目录须为新目录。命令生成预测 NPY 和 `weights.json`，不读取待评分样本的标签。两个训练预测向量完全相同时权重没有唯一解，程序按约定选择神经输出。

## 代码范围

保留原主干前向计算、损失、交叉拟合、树模型和动态融合逻辑。已抽取共用函数，改用可配置路径，去掉无关历史基线与跨版本报告，并把原先单独评测的固定融合纳入两个运行入口。M6 的树缓存与模型保存在同一运行目录。使用者需要自行准备有权使用的数据和对应预计算表示。
