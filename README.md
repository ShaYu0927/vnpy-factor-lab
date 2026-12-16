# Alpha 因子研究、热启动遗传搜索与行情回放

历史批量训练完成后，批次目录保存 `model.pkl`、`predictions.parquet` 和 `predictions.csv`。预测表包含日期、股票代码、预测收益及按信号日期划分的 `train` / `valid` / `test`；训练段预测属于样本内结果，末尾预测可能尚无实际收益标签。预测目标由 `modeling.label` 定义，默认使用信号日后第 1 日收盘入场并持有 5 个交易日。因子筛选使用过的数据边界可通过 `modeling.factors.train_end_exclusive` 显式提供，若晚于模型验证起点会拒绝训练；边界必须由调用方如实提供。预测值不代表已实现收益或交易建议。

基于 vn.py 改造的量化研究项目，围绕本地 Parquet 行情、因子表达式计算、因子自动搜索及事件驱动的行情回放展开。

主入口启用 `genetic_search` 时仅执行训练段 GP 搜索，在应用运行结果的 `genetic_search` 中返回 `EvolutionResult`。下文的候选冻结、留出段回放和相关文件记录对应此前的流程。

本文记录项目现状和每日更新。设计方案与已实现功能分别标明，更新按日期倒序排列。

## 单只股票的时序模型

想了解预测原理，先读 [Kronos 论文学习笔记](docs/kronos_study.md)。笔记通过单股日线示例解释量价编码、因果注意力与下一根 K 线的生成，并给出源码阅读顺序和验证练习。

框架按单只股票的日线构建历史窗口，默认用前 60 根 K 线预测下一根的开盘价、最高价、最低价、收盘价、成交量和成交额。
原有因子回归继续使用 `AlphaModel`。时序模型通过 [create_time_series_model](vnpy/alpha/model/model_factory.py) 创建，支持以下两种用法。

| 模型 | 入口与用途 |
| --- | --- |
| [WindowRidge](vnpy/alpha/model/models/models_time_series.py) | 使用训练集拟合标准化参数和多输出岭回归，验证从窗口构建到保存、加载、推理的完整流程 |
| [KronosAdapter](vnpy/alpha/model/models/models_time_series.py) | 接收已初始化的官方预测器，校验六列量价字段和预测日期，调用预训练模型做推理 |

### 运行单股实验

在项目根目录运行以下任一命令。第一条用 240 根合成日线验证流程，第二条使用
`config/config_runtime.json` 的 Parquet 路径、市场和日期范围，指定一只股票。
两个命令都独立于遗传搜索和因子回归，使用可在 CPU 训练的岭回归基线。

```powershell
.\.venv\Scripts\python.exe -m vnpy.alpha.modeling.modeling_series_experiment --demo
.\.venv\Scripts\python.exe -m vnpy.alpha.modeling.modeling_series_experiment --symbol SHSE.600000 --lookback 60 --horizon 1
```

- [TimeSeriesDataset](vnpy/alpha/dataset/dataset_time_series.py) 按交易日排序，默认将开高低收、成交量、成交额组织为 `[批次, 60, 6]`，目标为 `[批次, 1, 6]`。以实际观测的日线为准，缺失日期不填补。遇到停牌，下一根观测可能跨过多个交易日。
- [TimeSeriesWorkflow](vnpy/alpha/modeling/modeling_time_series.py) 默认按日期分成 70% 训练、15% 验证、15% 测试。每个窗口的全部目标必须在同一段内。测试时逐日向前移动观察窗口，使用截至当日已知的真实行情，模型参数保持固定。
- [TimeSeriesModel](vnpy/alpha/model/model_template.py) 接收历史数值及日期、未来目标日期，输出原始单位的多步预测。`TrainableTimeSeriesModel.fit` 只接收训练和验证窗口。模型负责自己的预处理。旧的 `AlphaModel` 和 `create_model()` 继续提供因子回归。
- 运行结果保存在独立的 `data/time_series/series_*/` 目录。`manifest.json` 包含各段窗口数及各字段的测试平均绝对误差，`predictions.csv` 包含预测起点 `as_of`、目标日期 `datetime` 和预测行情。`close_return`、`volume_change` 是相对预测起点的变化率，分母为零时留空。多步预测按起点和目标日期共同区分。

在 Python 中，`ForecastArtifact.load(path).forecast(history, target_dates)` 可用可信的
`model.pkl` 重新预测。输入为同一只股票的 Polars 行情表和未来交易日期列表，日期类型与时区应与历史数据一致。
接入已有的官方 `KronosPredictor` 时，可使用以下方式。预测器由调用方初始化，框架不下载权重。

```python
from functools import partial
from vnpy.alpha.model.model_factory import create_time_series_model
from vnpy.alpha.modeling import TimeSeriesWorkflow

factory = partial(create_time_series_model, "kronos", predictor=predictor)
result = TimeSeriesWorkflow(factory).run(market)
```

Kronos 适配器调用官方 `predict_batch`，由预测器完成窗口标准化与解码。使用预训练模型做历史评估时，需另行核对权重的训练截止时间。当前未接入 Kronos 训练、微调或自动更新。

### PyTorch 环境与模型测试

本次验证使用 Windows x64、Python 3.14.6 和 PyTorch 2.15.0+cpu。岭回归演示不需要 PyTorch。
在已安装项目依赖的虚拟环境中，可用以下命令安装 CPU 版 PyTorch 并运行模型测试。

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests/test_time_series.py tests/test_model_contracts.py tests/test_modeling_workflow.py tests/test_modeling_events.py tests/test_custom_ridge.py
```

## 模型公共底座：复用已有有效因子

工作流仅执行训练：`train_frames(factors, market)` 和 `run_frames(factors, market)` 返回包含模型产物、数据切分和可选因子筛选结果的 `FittedTrainingResult`，不自动评价、生成信号或回测。

可用 `TrainingConfig` 设置训练参数。如果同时传入分组配置和对应的旧参数，分组配置优先。每次训练都创建独立的预处理器和模型：传入的 `model` 会通过深拷贝复制；不支持深拷贝的自定义模型应通过 `model_factory` 提供每次返回新模型实例的工厂函数。`model` 和 `model_factory` 不能同时传入。

2026-10-27：在已有 `vnpy/alpha/modeling/` 上补齐公共流程，不重新搭建因子挖掘模块：

```text
已有有效因子 / 协同池成员公式
  → 因子矩阵 X + 延后入场的未来收益 y（保留日期、代码及标签端点）
  → 按共同交易日切分 train / valid / test，清除越界标签
  → 只用 train 拟合预处理和模型；valid 可用于早停
  → 保存模型及数据切分信息
```

模型实现继续使用 `vnpy/alpha/model/` 下的 `AlphaModel.fit(dataset)` 和
`AlphaModel.predict(dataset, segment)`。`model_factory.create_model()` 支持
`linear`、`lasso`、`ridge`、`random_forest`、`lightgbm`、`mlp`；后两者分别需要可用的
LightGBM、PyTorch 环境。自定义 `AlphaModel` 可直接传入工作流，无需修改公共数据、评价和回测代码。
线性回归和 Lasso 已改为仅拟合 train，不再合并 valid；拟合阶段不向任何模型提供 test 行。

历史批量计算接模型训练时，通过 `config/config_runtime.json` 的 `modeling.model` 选择模型，
例如 `{"name": "linear", "parameters": {"fit_intercept": true}}`，或改为
`{"name": "lasso", "parameters": {"alpha": 0.0005}}`、
`{"name": "ridge", "parameters": {"alpha": 1.0}}`。切换时须同时替换对应的参数；
`history_batch.enabled` 和 `modeling.enabled` 需要开启，且该模式要求关闭
`genetic_search`、`factor_pool` 和 `parquet_import`。模型训练完成后保存到本次批量输出目录。

在本 README 所在目录先运行合成数据示例：

```powershell
..\.venv\Scripts\python.exe -m vnpy.alpha.modeling.modeling_experiment --demo
```

复用已经生成的协同池时，显式指定实际 `pool.json` 路径：

```powershell
..\.venv\Scripts\python.exe -m vnpy.alpha.modeling.modeling_experiment --pool data/alpha_synergy/实际运行目录/pool.json
```

所有入口默认读取 [config/config_runtime.json](config/config_runtime.json)。建模参数位于 `modeling`，行情和股票范围共用顶层 `parquet`；建模只加载行情，不启动 GA、事件回放或实盘。`--model linear` 等参数可以切换模型（同时清空原模型的专属参数）；需要模型参数时编辑 `modeling.model.parameters`。MLP 自动从因子数量确定 `input_size`，手动指定时必须与输入数量一致。

池输入复用成员公式和共同预热长度，预测模型在 train 上学习自己的系数，不使用原池组合权重。
池的 `sample.train_end_exclusive` 必须不晚于模型 valid 起点，否则拒绝运行，避免先用验证或测试
行情选因子再回测。默认训练比例 0.7 与现有因子池默认设置一致，但仍会检查实际边界。
若已经有因子矩阵和行情表，可在配置中改用 `modeling.factors.file`、`modeling.market.file` 两个 Parquet 路径；
相对路径以配置文件目录为基准，文件必须含 `datetime`、`vt_symbol`，行情另需 `close`。
`modeling.feature_names` 可显式指定有效因子列；`modeling.factors.train_end_exclusive` 可提供因子筛选训练边界。
未提供来源边界的因子文件会在 manifest 中标为未验证，调用者仍须保证因子因果性和训练期筛选。

Python 直接接入已有因子结果：

```python
from vnpy.alpha.model.model_factory import create_model
from vnpy.alpha.modeling import AlphaModelWorkflow

# factors: datetime、vt_symbol、有效因子列；market: 同键行情表，至少含 close。
result = AlphaModelWorkflow(
    feature_names=["momentum_5", "volatility_5"],
    horizon=5,
    model=create_model("ridge", alpha=1.0),
    standardize=True,
).run_frames(factors, market)

# 模型保存后，统一使用 artifact.predict_frame()，无需访问内部 sklearn/Torch 对象。
result.artifact.save("data/model.pkl")
```

每次 CLI 运行创建独立的 `data/model_experiments/model_.../`，保存 `manifest.json`、
`split.json` 和 `model.pkl`；使用因子池时还保存池快照。失败运行记录原因。
`--demo` 使用合成数据，只验证训练流程。

相关验证见 `tests/test_modeling_workflow.py`，维护套件运行命令为
`..\.venv\Scripts\python.exe -m pytest tests -q`。

## 快速启动：main 自动执行热启动 GP

**在 IDE 中直接运行 [vnpy/vnpy_main.py](vnpy/vnpy_main.py)，即可启动热启动遗传搜索、冻结候选、回放留出段并生成评价报告。** 无需先手动运行遗传算法模块。

命令行启动方式相同。在包含本 README、`pyproject.toml` 和 `vnpy/` 的项目目录执行：

```powershell
python vnpy/vnpy_main.py
```

当前工作区有两层同名目录，实际项目目录为 `E:\GitHupCode\vnpy-master\vnpy-master`；已有虚拟环境位于外层 `.venv`。在本机也可直接执行：

```powershell
cd E:\GitHupCode\vnpy-master\vnpy-master
..\.venv\Scripts\python.exe vnpy\vnpy_main.py
```

使用已安装项目依赖及 alpha 可选依赖的 Python 环境。默认配置为 [config/config_runtime.json](config/config_runtime.json)，由 [config_runtime_config.py](vnpy/config/config_runtime_config.py) 中的 `DEFAULT_RUNTIME_CONFIG` 定位；在 IDE 中无需设置命令行参数。切换配置时使用 `--config`。

### 启动前配置行情与种子

编辑默认配置中的以下字段：

| 配置项 | 当前值 | 作用 |
| --- | --- | --- |
| `parquet.root` | `F:/Quantitative/a-share-downloader/daily` | 下载器日线根目录 |
| `parquet.start` / `parquet.end` | `2026-04-30` / `2026-10-30` | 本次研究与回放的行情范围 |
| `parquet.markets` / `parquet.symbols` | `SHSE,SZSE` / 10 只沪市股票 | 按固定代码名单筛选股票 |
| `alphas` | 6 个基础公式 | 同时作为固定回放因子和热启动搜索起点 |
| `time_split.train_fraction` | `0.7` | 按共享交易日将前 70% 分为训练段，其余为留出段 |
| `genetic_search.enabled` | `true` | 启用自动搜索与候选冻结流程 |
| `genetic_search.evolution.strategy` | `warm_start` | 每个准入种子独立进行固定结构搜索 |
| `factor_evaluation.enabled` | `true` | 回放后生成训练段与留出段的因子评价报告 |

当前种子为 `return_1`、`momentum_5`、`ma_bias_5`、`volatility_5`、`volume_ratio_5`、`amplitude_1`。例如，新增种子可以在顶层 `alphas` 数组中追加名称和公式：

```json
{"name": "mean_price_3", "formula": "Mean(close, 3)"}
```

种子使用的字段、算子、窗口和常数必须属于 `expression_iteration.search_space`，并通过结构预算、编译与训练评分检查。默认搜索空间允许 `open/high/low/close/volume`、8 种算子、窗口 `1/3/5`，树深度上限 5、节点上限 20、回看上限 20。

**`expression_iteration.enabled=false` 只关闭独立随机公式生成；热启动 GP 仍读取它的 `search_space`。** 热启动搜索的随机种子来自 `genetic_search.evolution.seed`，省略时为 42；`expression_iteration.seed` 不控制这条进化流程。

### main 启动后的自动流程

```text
vnpy_main.main()
  → 加载 config_runtime.json
  → ApplicationRuntime.run() 选择 genetic_search 分支
  → run_genetic_replay() 加载行情并按共享交易日切分
  → WarmStartEvolutionEngine：对每个准入 alpha 独立搜索
      第 0 代：仅包含该种子，确定固定树形
      第 1 轮：保留精英，只用点变异扩展种群
      后续轮次：锦标赛选亲 → 点变异 / 同路径交叉 / 复制
      每轮：校验、同代去重、训练评分、保留最优结果
  → 汇总候选，仅按训练评分选择最多 5 个新公式
  → 与 6 个固定公式合并，冻结公式和训练确定的方向
  → 预热历史，从留出段开始发布因子事件到策略接口
  → 生成因子评价报告
```

默认每个种子的目标种群为 12 个体、进化 3 轮、保留 1 个精英，每轮最多尝试生成 2,000 次。后续轮次点变异概率为 55%、交叉为 40%、复制为 5%；首轮始终只做点变异。变异可更换字段、窗口、常数或兼容算子，交叉只允许同结构父代在相同路径复制子树，整个搜索保持种子的树形。

多个起点分别搜索后按完整公式去重，实际候选数受重叠公式、无效评分和提前退出影响，不是简单的“种子数 × 种群数 × 代数”。训练段驱动进化；留出段不参与选亲、变异或候选冻结。算法细节见[固定结构热启动 GP](#固定结构热启动-gp)。

### 查看输出与停止原因

默认主入口每次创建独立输出目录，相对 `output_root` 以配置文件目录为基准解析。目录名中的时间戳使用 UTC，后缀用于区分多次运行：

```text
data/
├─ alpha_warm_start/evolution_<UTC时间>_<唯一后缀>/
│  ├─ manifest.json          # 搜索、回放和评价状态，种子准入与各起点结果
│  ├─ generation_001.json    # 候选事件记录；第 0 代种子也会单独记录
│  ├─ generation_002.json
│  └─ alphas.selected.json  # 冻结后的固定公式、新候选及训练方向
└─ alpha_evaluation/evaluation_<UTC时间>_<唯一后缀>/
   ├─ manifest.json
   ├─ summary.csv
   └─ report.html            # 用浏览器打开，查看因子、周期及训练/留出评价
```

`generation_*.json` 的文件编号为跨起点事件序号。文件内 `summary.seed_index` 标识种子，`summary.generation` 为该种子的本地代数；`generation=0` 表示种子准入。`manifest.json` 的 `seed_runs` 包含每个起点的最优候选、随机状态、逐轮统计、实际评分次数、缓存命中和停止原因。

| 状态或报错 | 含义与处理 |
| --- | --- |
| `completed_generations` | 该起点完成配置的进化轮数 |
| `attempt_limit_reached` | 某轮在尝试上限内未补满种群，保留已获得的最优结果并结束该起点；查看重复、无效与拒绝原因统计 |
| `mutation_space_exhausted` | 首代已试完种子的所有单点变异，种群仍未满，保留本轮结果并结束该起点 |
| `warm_start has no valid training seeds` | 全部种子未通过校验或训练评分，按错误原因检查公式、搜索空间、有效股票数和有效日期数 |
| `no new candidates with positive training fitness` | 搜索完成，但没有可冻结的新正分候选；主流程明确失败，不直接沿用固定公式继续回放 |
| `manifest.json` 中 `status=failed` | 读取其中的 `error` 定位搜索、回放或评价失败；未执行到的输出文件可能尚未创建 |

搜索主入口会在日志中记录 `[genetic/generation]` 和 `[genetic/replay]`，评价完成后记录 `[evaluation/complete]` 及报告目录。日志文件位于启动工作目录下的 `logs/`。

GP 搜索复用主入口加载的运行配置。

当前已完成算法约束、主入口接入及留出数据隔离的测试验证；尚未完成真实市场上与随机 GP 的等预算收益效果比较。策略模块目前提供因子事件接口，具体买卖规则、下单和成交闭环仍需接入。

## 协同池接入因子模块

已打通冻结协同组合到因子与策略事件链的加载路径：

```text
GA 候选 → 协同池拟合与筛选 → pool.json
                                  ↓
主入口 factor_pool → RealtimeFactorModule → 原始因子 + synergy_score → FACTOR → 策略接口
```

运行已有研究组合时，编辑统一配置：启用 `factor_pool.enabled`，设置 `factor_pool.path`，指定 `parquet.symbols` 中的固定股票池，并关闭其他互斥分支，然后运行 `python vnpy/vnpy_main.py`。池路径和输出路径相对配置文件目录解析。

```json
"factor_pool": {
  "enabled": true,
  "path": "../data/alpha_synergy/实际运行目录/pool.json",
  "name": "synergy_score",
  "output_root": "../data/alpha_pool_replay"
}
```

`factor_pool` 分支只读取冻结公式和权重，要求关闭 `genetic_search`、`expression_iteration`、`history_batch`、`parquet_import` 和 `factor_evaluation` 的 `enabled`，并显式设置日频 `parquet.symbols`。组合因子名称不能与原始因子或索引列冲突。可在顶层 `alphas` 中追加其他必需因子，池成员会自动注册；同名不同公式明确失败。

研究和事件计算共同调用 [alpha_normalization.py](vnpy/alpha/alpha_normalization.py) 的截面去均值、单位 L2 标准化函数。运行时沿用全部有符号权重，不拟合、不依据回放结果改变因子，也不重新归一化权重。组合值和原始因子同时写入 `AlphaSample.features` 与 `FactorBatchResult`；策略可通过 `factor_names=["synergy_score"]` 订阅。事件附带池文件 SHA-256、版本和组合定义，供消费者追溯。

截面处理约定：

- 即使公式均为时序因子，也必须等显式股票池中所有股票的当日行情到齐后才能合成，只发布一次。
- 缓存至少保留池导出的共同预热长度；预热不足或尚在池训练边界之前时只更新历史，不发布组合因子。
- 缺少当日行情时不使用旧 Bar 顶替，不缩小股票池。回放在每个时间点发送 `BAR` 事件的 `flush_at` 标记，关闭未齐截面并记录原因；其他行情调用方可在快照结束时发送同样标记，或调用服务的 `finish_timestamp(at)`。下一时间点到达时也会关闭上一截面。
- 任一必需因子缺失、非有限或在截面内恒定时，整个截面不发布，并记录 `invalid_cross_section`。含截面算子的公式还要求所需历史时间对齐。
- 已结束时间点的重复行情、时间倒退和周期不匹配明确报错。缓存中的历史组合样本保留原时间，未发布日期不生成新组合事件。

每次运行创建 `data/alpha_pool_replay/pool_replay_.../`，保存原池的完整 `pool.snapshot.json` 和 `manifest.json`。记录包括实际发布数量、预热/训练历史/缺失/无效截面统计、最后截面状态及最新样本；失败运行记录 `status=failed`。若没有发布任何组合样本，明确失败。旧的 `inference_ready=false` 研究池在具有兼容归一化和预热声明时也可显式加载，不改写源文件；新研究结果导出 `inference_ready=true`，仅表示支持冻结组合计算，不表示已经验证样本外收益。旧池未记录 `min_assets` 时采用至少 2 只股票的计算下限，新导出保留训练时的阈值。

2026-10-19 已使用真实行情完成 100 股票、5,600 条日线的端到端回放：19 个预热截面、20 个训练历史截面，2026-03-09 至 2026-03-31 的 17 个截面产生 1,700 份样本并送达策略模块。与离线完整行情逐条比较组合值，最大差异 `2.78e-16`，源池文件保持不变。相关测试覆盖真实 GA 导出、策略按组合名订阅、负权重、固定样本口径、缺失/异常截面、禁止运行时拟合以及多次运行重新加载组合，见 `tests/test_factor_pool_replay.py`。

## 冻结因子池：沪深 A 股排名

已增加独立选股研究入口，读取现有协同池的 `pool.json`，固定公式和有符号权重，计算指定交易日的沪深 A 股排名。该入口不重新挖掘、不拟合权重，也不计算未来收益或发送订单。

```powershell
python -m vnpy.alpha.selection.selection_ranking --pool data/alpha_synergy/synergy_20261018T144940Z__o5cfx7i/pool.json --as-of 2026-09-15 --top 50
```

`--config` 默认读取 `config/config_runtime.json`。行情起点、数据源及市场沿用配置，要求 `parquet.symbols=null`，不截取前若干只股票；`--as-of` 指定精确的信号日期，并覆盖配置行情终点。不指定时使用配置范围内最新的实际行情日期。指定日期缺少 A 股行情时明确失败，不自动回退。行情起点须提供足够预热历史；训练结束边界之前的排名明确拒绝。

排名范围按代码限定为沪市主板、科创板、深市主板和创业板（`SHSE.60/68`、`SZSE.00/30`），不包含北交所、ETF、债券及 B 股。首先计算完整历史中的因子，再在信号日筛掉无当日行情、无正成交量、OHLC 无效、预热不足或任一因子非有限的股票。所有因子使用同一有效股票截面去均值并缩放为单位 L2 范数，沿用池训练的归一化算法，最后求 `score = Σ(normalized_factor × frozen_weight)`。权重允许为负，不取绝对值，也不转换为资金仓位。按分数降序排列，同分按代码升序给出连续序号。若某个因子在当日截面恒定，或整个组合分数退化，明确失败，不静默丢弃因子或修改权重。

每次新建 `data/stock_ranking/ranking_.../`，可用 `--output-root` 修改输出根目录：

| 文件 | 内容 |
| --- | --- |
| `top.csv` | 前 N 只股票；N 由 `--top` 指定，默认 50 |
| `ranking.csv`、`ranking.parquet` | 完整有效排名、分数、收盘价、成交量、原始因子值、标准化值及各因子贡献 |
| `excluded.csv` | 被排除的历史股票代码、最近行情日期及排除原因 |
| `manifest.json` | 实际信号日期、行情口径、有效数量、排除统计、公式权重与训练样本说明 |
| `pool.snapshot.json` | 原池文件的完整副本；不修改原池及其 `inference_ready` 标记 |

`factor_1`、`normalized_1`、`contribution_1` 等短列名与原公式的对应关系记录在 `manifest.json`。只读取信号日期及之前的行情，不把未来上市股票加入历史排名，不前向填充缺失行情。

2026-10-19 使用现有的 5 因子研究池，在本地沪深行情最新日期 **2026-09-15** 完成运行：5,196 只股票获得排名，42 只被排除；另在默认一季度范围的 2026-03-31 验证了 5,174 只股票排名。该池是在 100 只股票上训练的研究组合，扩展到全市场后的效果尚未验证；分数只代表该组合的相对偏好，不是预期收益率。当前不识别 ST 状态，也不保证次日可成交。相关验证见 `tests/test_selection_ranking.py`。

## 协同因子池：第一阶段

已提供独立研究入口，将现有 GA 每代生成的候选送入协同因子池。沿用配置中的行情范围、交易日切分、`genetic_search.evolution` 和 `expression_iteration.search_space`；不启动行情回放或策略。

在项目目录运行（使用已安装项目依赖的 Python 环境）：

```powershell
python -m vnpy.alpha.mining.mining_synergy --config config/config_runtime.json --capacity 10 --ridge 0.001
```

默认每次新建 `data/alpha_synergy/synergy_.../`，输出 `pool.json`、`manifest.json` 和各代候选记录；`--output-root` 可指定相对当前工作目录的输出根目录。`pool.json` 包含原始公式、有符号权重、训练组合 IC/Rank IC、固定样本范围、标签周期及每次候选的接受/拒绝原因。

池使用每日截面去均值、单位 L2 归一化和岭回归拟合权重，按实际训练期平均 Pearson IC 的增量接受候选。达到容量时移除绝对权重最小的因子，重新拟合保留成员再比较。单因子 IC 不作为入池门槛，负权重允许因子间抵消共同成分。只使用信号和标签退出日期都早于留出边界的样本；所有候选统一按搜索空间最大回看长度预热，并使用同一组评价行。缺失、非有限或任一天截面恒定的候选直接拒绝，不通过删减样本提高分数。训练段预热并清理边界后必须至少剩余 `min_days` 个有效截面。

这一研究入口负责 **GA 候选的组合选择**：GA 父代评分仍沿用已有单因子适应度，留出段不参与组合拟合或接受判断。非空组合导出标记 `inference_ready=true`，可由上面的 `factor_pool` 分支冻结加载；研究入口自身不启动事件回放，也未增加 PPO。训练组合 IC 的提高仅用于研究筛选，样本外有效性仍需独立评价。相关验证见 `tests/test_mining_pool.py`。

## 文件命名约定

项目源码、配置和前端源码统一采用 `所在目录名_职责名.扩展名`，已有目录前缀不重复添加。例如 `event/event_engine.py`、`expression/expression_parser.py`、`config/config_runtime.json` 和 `web/src/src_main.js`。

Python 包入口使用 `__init__.py`；测试使用 `test_*.py`，测试配置使用 `conftest.py`。`pyproject.toml`、`package.json`、锁文件、Vite 的 `index.html`、`README.md` 和 `LICENSE` 使用对应工具的标准名称。依赖目录、缓存、日志、行情数据和构建产物采用各自工具生成的名称。

应用入口为 `python vnpy/vnpy_main.py`，默认读取 `config/config_runtime.json`，自动执行固定结构热启动 GP。文件名规则由 `tests/test_project_naming.py` 检查，新增模块也应使用相同约定。

## 项目目标

```text
历史行情 → 数据准备与时间切分 → 自动生成表达式
        → 训练集评价与进化 → 验证集筛选 → 固定因子库
                                                ↓
历史行情逐根回放 → 计算已选因子 → FACTOR 事件 → 策略
```

模型训练是后续可选衔接环节。上述整体流程尚未全部实现。

## 四个核心对象

```mermaid
flowchart LR
    M[MarketFrame：观测行情] --> E[AlphaEngine：计算]
    A[Alpha：名称与公式] --> E
    E --> F[FactorFrame：因子结果]
    M --> S[SessionSplit：交易日切分]
    F --> R[研究评价]
    S --> R
```

| 对象 | 固定约定 |
| --- | --- |
| `MarketFrame` | Polars 表；`datetime` 可为 `Date` 或 `Datetime`，`(datetime, vt_symbol)` 唯一且非空，`close` 为数值列；按股票、时间排序。缺失行情不补齐。 |
| `Alpha` | 不可变的 `name + formula`；解析公式只返回表达树，不修改定义。 |
| `FactorFrame` | Polars 表；使用相同主键，因子列为可空数值列；按时间、股票排序，可检查主键是否属于行情表。 |
| `SessionSplit` | 基于行情表实际出现的交易日排序、去重，再用一个边界分出训练段和留出段。 |

公开契约集中在 [vnpy/alpha/alpha_domain.py](vnpy/alpha/alpha_domain.py)。`AlphaEngine.calculate_factors(MarketFrame)` 返回 `FactorFrame`；旧的 `calculate(DataFrame)` 仍返回 Polars 表。收益标签、评分、策略信号属于后续阶段，不放进这四个对象。

## DuckDB 演化归档

主入口默认将 GP 研究归档到 `data/evolution.duckdb`。路径由 `config/config_runtime.json` 中的 `genetic_search.database_path` 设置，设为 `null` 可关闭归档。运行编号通过 `EvolutionResult.archive_run_id` 返回。

| 表或视图 | 内容 |
| --- | --- |
| `evolution_runs` | 运行状态、行情快照编号和时间切分 |
| `evolution_generations` | 每代候选、统计摘要和已启用的 LLM 评审 |
| `evolution_scores` | 公式、评分区间、Rank IC 和覆盖率 |
| `evolution_factor_values` | 逐股逐日的因子值 |
| `evolution_bars` | 按运行编号关联的 K 线 |

运行结束后可以用下面的 SQL 查询一次已完成运行的因子走势，将结果交给 Plotly 绘图。

```sql
WITH latest AS (
    SELECT run_id FROM evolution_runs
    WHERE status = 'complete'
    ORDER BY finished_at DESC
    LIMIT 1
)
SELECT v.datetime, v.vt_symbol, s.formula, v.factor_value, b.close
FROM evolution_factor_values AS v
JOIN latest USING (run_id)
JOIN evolution_scores AS s USING (run_id, evaluation_id)
JOIN evolution_bars AS b USING (run_id, datetime, vt_symbol)
WHERE s.segment = 'train' AND v.vt_symbol = 'SHSE.600000'
ORDER BY v.datetime
LIMIT 1000;
```

主入口复用进程内的行情快照，同一快照在数据库中只写一份。每次运行通过独立写线程和有界队列批量写入，退出前等待归档完成。同一进程可以并发提交写入，外部可视化进程在写入进程释放文件后打开数据库。

## 当前状态


| 部分 | 状态 |
| --- | --- |
| 本地 Parquet 行情读取 | 已验证沪深 2026 年已有行情，共 8594 个标的、1418741 条日线 |
| 全市场批量因子计算 | 支持 Polars 内部并行及公式分组并发，可计算固定公式和随机候选 |
| 行情模块与快照复用 | 独立 `market` 模块长期持有行情，支持跨轮次复用、刷新、清空和退出释放 |
| Alpha 公式、表达式树、解析与计算 | 已有代码 |
| 未来收益标签与 Rank IC 评价 | 已接入主入口，调用 Alphalens，输出训练/留出分段报告 |
| 行情事件回放 | 已验证 100 只股票真实行情、批量因子计算和策略模块接收事件 |
| 回放因子与策略配置 | 默认加载 6 个基础因子公式；策略模块保留接口，但不预置具体策略 |
| 生成因子转策略 | 固定因子、GA 冻结候选和协同池组合因子可送达策略接口；交易规则和订单闭环尚未自动接入 |
| 表达式随机迭代 | 主入口生成候选、计算及评价；尚不按评价结果自动筛选或进化 |
| 交叉变异和进化搜索 | 主入口默认执行固定结构热启动 GP；支持独立种子搜索、点变异、同路径交叉、精英保留和有限退出，并按训练评分冻结候选后回放留出段 |
| 协同池组合加载 | 主入口 `factor_pool` 分支加载公式与权重，完整截面对齐后发布组合因子，已验证真实行情到策略模块的事件链 |
| 固定因子库导出与加载 | 已完成设计，尚未实现 |
| 因子回归 | 支持历史批量因子训练和预测，默认 GP 搜索不会自动触发训练 |
| [单股时序模型](#单只股票的时序模型) | 独立运行，已验证岭回归训练、保存与多步预测。Kronos 仅完成预测接口适配 |
| [Kronos 论文学习笔记](docs/kronos_study.md) | 对照论文、官方源码和本项目，说明单股日线的预测与评价方法 |

“已有代码”表示仓库中存在相应实现，不代表已完成本机端到端运行验证。

## 代码与设计入口

| 入口 | 内容 |
| --- | --- |
| [vnpy/vnpy_main.py](vnpy/vnpy_main.py) | 应用启动入口：初始化日志、加载配置并调用运行实例 |
| [vnpy/app/app_runtime.py](vnpy/app/app_runtime.py) | `ApplicationRuntime`：选择运行分支，管理模块引擎和退出清理 |
| [vnpy/replay/replay_parquet.py](vnpy/replay/replay_parquet.py) | `ParquetReplay`：注册因子与策略模块、按时间投递行情、等待队列并统计结果 |
| [config/config_runtime.json](config/config_runtime.json) | 当前默认配置：10 只沪市股票日线、6 个种子、固定结构热启动 GP、留出段回放及评价 |
| [vnpy/alpha/mining/ga/ga_warm_start.py](vnpy/alpha/mining/ga/ga_warm_start.py) | 固定结构热启动 GP：独立种子进化、评分缓存、逐代记录及有限退出 |
| [vnpy/alpha/mining/ga/ga_structure.py](vnpy/alpha/mining/ga/ga_structure.py) | 树形签名与兼容点替换，区分模板与完整公式身份 |
| [vnpy/alpha/mining/mining_replay.py](vnpy/alpha/mining/mining_replay.py) | 训练候选冻结、留出段回放及运行记录 |
| [vnpy/alpha/alpha_formula.py](vnpy/alpha/alpha_formula.py) | Alpha 名称与公式定义 |
| [vnpy/alpha/alpha_engine.py](vnpy/alpha/alpha_engine.py) | 统一因子计算引擎 |
| [vnpy/alpha/expression/](vnpy/alpha/expression/) | 表达式树、算子、解析、分析与执行 |
| [vnpy/datafeed/datafeed_data_market_module.py](vnpy/datafeed/datafeed_data_market_module.py) | 行情模块注册、加载请求、刷新、清空和注销 |
| [vnpy/datafeed/datafeed_data_market_store.py](vnpy/datafeed/datafeed_data_market_store.py) | 持有当前行情快照，为不同计算轮次提供共享数据 |
| [vnpy/datafeed/datafeed_data_parquet_feed.py](vnpy/datafeed/datafeed_data_parquet_feed.py) | Parquet 列式读取和逐条回放读取 |
| [vnpy/factor/factor_history_batch.py](vnpy/factor/factor_history_batch.py) | 获取行情快照、批量计算、保存结果及可选评价 |
| [vnpy/factor/factor_realtime_service.py](vnpy/factor/factor_realtime_service.py) | 行情缓存与回放因子计算 |
| [vnpy/quant/workflow.py](vnpy/quant/workflow.py) | 独立模型训练流程 |
| [examples/alpha_formula_pipeline.py](examples/alpha_formula_pipeline.py) | 因子公式示例 |
| [vnpy/alpha/mining/mining_runtime.py](vnpy/alpha/mining/mining_runtime.py) | 主流程生成候选、合并固定公式并传递给因子计算 |
| [vnpy/alpha/modeling/modeling_runtime_evaluation.py](vnpy/alpha/modeling/modeling_runtime_evaluation.py) | 主流程评价、收益对齐、分段边界和报告保存 |
| [vnpy/strategy/strategy_template.py](vnpy/strategy/strategy_template.py) | `on_factor()` 策略接口及信号、目标仓位输出约定 |
| [vnpy/strategy/strategy_context.py](vnpy/strategy/strategy_context.py) | `StrategySignal` 与 `TargetPosition` 数据结构 |
| [整个项目代码框架](docs/code_framework_design.md) | 目标目录、模块职责、核心对象与接口 |
| [Alpha 自动搜索设计](docs/alpha_mining_design.md) | 搜索空间、进化、数据边界、评价与实施阶段 |

## 运行入口与配置

历史批量计算通过主入口运行：在统一配置中启用 `history_batch.enabled`，关闭 `genetic_search.enabled` 和 `parquet_import.enabled`，按需设置 `parquet` 日期范围，然后运行 `python vnpy/vnpy_main.py`。默认配置使用固定股票池和热启动 GP。

### 全市场批量读取和并行计算

`parquet.symbols = null` 表示不按代码筛选；读取范围由 `parquet.markets`、`parquet.start` 和 `parquet.end` 决定，不自动限定为 A 股普通股票。批量计算可按需要开启 `expression_iteration.enabled`，合并固定公式与随机候选。

```json
"history_batch": {
  "enabled": true,
  "workers": 1,
  "output_root": "../data/history_batch"
}
```

`ParquetDataFeed.load_frame()` 直接扫描 Parquet，把日期、标的和数据过滤下推到读取阶段，仅加载行情字段，跳过逐条构造 K 线对象。Polars 并行读取文件，统一检查主键并排序后计算全部公式。`workers = 1` 使用合并执行计划与 Polars 内部线程池，并非单线程计算；大于 1 时，额外用线程池并发执行多组公式。每组共享完整行情表，保留跨年滚动历史和同日完整可用截面，不按股票或日期切断公式依赖。增加组数会失去跨组公共表达式复用、增加中间数据内存，不保证更快。

输出写入 `data/history_batch/batch_.../` 的 `manifest.json`；行情和因子数据在内存中传递，不单独保存 Parquet 文件。每次运行使用独立目录；记录输入配置、实际日期、标的数、公式、读取/计算/总耗时和运行状态。输出路径相对配置文件定位，不依赖 IDE 工作目录。新配置默认关闭因子评价；开启 `factor_evaluation.enabled` 后，评价直接复用本次行情与因子结果。`history_batch` 与 `parquet_import` 不可同时启用。

当前实现需要所选区间的行情、因子输出与计算中间结果能放进内存；不会自动读取起始日期之前的预热行情，窗口不足处保留空值。停牌或缺失行情不填充，横截面按该日经过过滤后实际存在的标的计算。

### 行情模块与数据流

行情表由 `ApplicationRuntime.module_engine` 注册的独立 `market` 模块长期持有：`ModuleEngine → market ModuleContext → MarketDataStore → MarketSnapshot.frame`。模块引擎属于运行实例，入口文件不创建全局引擎。模块实现见 [datafeed_data_market_module.py](vnpy/datafeed/datafeed_data_market_module.py)，快照管理见 [datafeed_data_market_store.py](vnpy/datafeed/datafeed_data_market_store.py)。批量函数通过 `MARKET_LOAD_REQUEST` 请求行情，读盘发生在 `Module-market` 线程；因子引擎使用模块提供的快照进行计算。

```mermaid
flowchart TD
    A[批量入口：读取配置并准备公式] --> B[向 market 模块发送加载请求]
    B --> C{相同行情快照已加载？}
    C -->|否或显式刷新| D[Polars 扫描磁盘行情]
    D --> E[MarketDataStore 持有行情快照]
    C -->|是| E
    E --> F[批量函数取得快照引用]
    F --> G[AlphaEngine 计算因子]
    G --> H[保存行情、因子和运行记录]
    G -. 开启评价后 .-> I[复用行情和结果进行评价]
```

加载请求在模块队列中处理；请求方等待加载或复用完成，再把 `snapshot.frame` 作为参数传入 `AlphaEngine.calculate_parallel()`。一次加载请求对应整段行情，随后在内存中计算；目前没有读取与因子计算重叠执行的流水线。批量分支到保存或评价结束，策略事件回放使用下文的独立入口。

在同一个 `ApplicationRuntime` 实例上多次调用 `application.run(config)`，相同行情范围和过滤条件复用当前快照；更换公式或并发参数不会重新读盘。模块只持有一份当前快照，切换数据范围时成功加载后整体替换；失败会保留旧快照并将异常返回请求方。外部读取获得共享底层列缓冲区的 DataFrame clone，避免调用方原地改列影响模块数据，已取得的旧快照在刷新后仍可用于完成当前计算。

**快照不是一条 K 线，而是一次加载得到的整张行情表。**一条日 K 线对应表中的一行，例如 `600000.SHSE` 在 `2026-03-30` 的开高低收、成交量等。假设加载了 100 只股票各 60 个交易日，快照就包含约 6000 行。下面只列出其中两行的收盘价作为示意：

| 快照 | 日期 | 股票 | 收盘价 |
| --- | --- | --- | ---: |
| 旧版 A | 2026-03-30 | 600000.SHSE | 10.10 |
| 旧版 A | 2026-03-31 | 600000.SHSE | 10.20 |
| 新版 B | 2026-03-30 | 600000.SHSE | 10.10 |
| 新版 B | 2026-03-31 | 600000.SHSE | 10.25 |

任务甲先拿到 A，之后磁盘数据更新并刷新为 B：甲仍用 A 的 `10.20` 算完，新开始的任务乙用 B 的 `10.25`。刷新读盘期间，新任务仍可取得 A；B 加载成功后才替换模块当前持有的版本。旧任务未结束时，A 和 B 可能同时占内存。快照只在内存中保留这一版行情的引用，不等于另存一份磁盘备份。

下面的片段用于同一应用运行期间，`config` 为启用 `history_batch` 的运行配置，`alpha_engine` 为已经创建的因子引擎：

```python
from vnpy.app.app_runtime import ApplicationRuntime
from vnpy.datafeed.datafeed_data_market_module import (
    get_market_store, load_market_snapshot, clear_market_data, print_market_table,
)

with ApplicationRuntime() as application:
    application.run(config)
    module_engine = application.module_engine
    # 同一个运行实例保留行情快照，后续轮次可复用。
    snapshot = get_market_store(module_engine).snapshot()
    factors = alpha_engine.calculate_parallel(snapshot.frame)
    # 磁盘文件更新后显式刷新。
    load_market_snapshot(module_engine, config.parquet, reload=True)
    rows = print_market_table(module_engine, output_path="data/market_table.tsv")
    print(f"已输出 {rows} 行")
    clear_market_data(module_engine)
# 离开 with 时停止模块、清空并注销行情服务。
```

调试时可调用 `print_market_table(module_engine)`，按页打印当前快照的全部行情，显示快照 ID、标的数、日期范围、表内存和每页行号。终端使用对齐边框，所有列均输出，单元格内的换行和制表符会转义显示。`max_rows=20` 仅预览前 20 行，并明确显示省略数量；`page_size=100` 控制每页行数，不暂停等待输入。传入 `output_path` 时始终完整导出 UTF-8 TSV，保留原始字段值，即使同时指定了预览行数也不会截断文件。路径相对当前工作目录解析，返回值为终端实际显示行数或文件导出总行数。该接口只读取已加载的快照，不会隐式加载行情。

### 日志样式与行情表打印

[common_logger.py](vnpy/common/common_logger.py) 统一控制台日志的毫秒时间、级别和模块名称，多行消息及异常堆栈缩进对齐。支持颜色的终端自动区分日志级别，重定向输出及日志文件不含颜色转义符；`NO_COLOR` 环境变量或 `init_global_logger(color=False)` 可关闭颜色。文件仍记录日期、线程、源码位置，保留按日和大小滚动。退出时排空异步日志队列并关闭文件句柄。

加载行情时只自动打印前 5 行预览；回放首批行情复用同一表格样式。可从日志模块直接调用全局行情表打印接口：

```python
from vnpy.app.app_runtime import ApplicationRuntime
from vnpy.common.common_logger import print_market_table
from vnpy.config.config_runtime_config import DEFAULT_RUNTIME_CONFIG, load_runtime_config
from vnpy.datafeed.datafeed_data_market_module import load_market_snapshot

config = load_runtime_config(DEFAULT_RUNTIME_CONFIG)
with ApplicationRuntime() as application:
    load_market_snapshot(application.module_engine, config.parquet)
    print_market_table(application.module_engine, max_rows=20)  # 前 20 行
    print_market_table(application.module_engine, page_size=100)  # 全部行、全部列
    print_market_table(application.module_engine, output_path="data/market_table.tsv")
```

完整终端打印逐页写出，不把整张表构造成一个大字符串或塞入异步日志队列。通用 DataFrame 可用 `log_table(frame, title="行情预览", max_rows=5)` 输出日志预览，或用 `print_table(frame, page_size=100)` 完整打印。以上函数均由 `vnpy.common.common_logger` 提供。

全局行情表没有固定股票数、行数或回看窗口上限，保存配置市场、日期及过滤条件内的完整行情字段表；日志仅显示前 5 行不会裁剪实际存储。`batch_size` 只控制回放计算批次，不限制此表。默认遗传搜索和回放分支分别读盘，不会自动填充该全局表；需要全局快照时可调用 `load_market_snapshot(application.module_engine, config.parquet)`，或使用 `history_batch` 分支。表仅保留 `load_frame()` 选择的行情字段，不是源 Parquet 所有列的原样副本。

每轮批量函数返回后保留行情；`ApplicationRuntime.close()` 在应用退出时停止模块，并通过 `unregister_market_module()` 清空行情、注销模块。回放服务只启停因子和策略模块，不停止同一运行实例的行情服务。进程重启后重新加载。运行记录增加快照 ID、是否复用及原始加载耗时；`read_seconds` 包含请求等待时间，命中缓存时不代表发生了读盘。多轮计算仍各自保存因子和行情文件。

`datafeed` 的实现文件统一使用 `datafeed_` 目录前缀，目录职责如下：

```text
vnpy/datafeed/
├── __init__.py             包入口及公开类型导出
├── datafeed_data_model.py           行情对象和数据来源定义
├── datafeed_data_parquet_feed.py    Parquet 行情读取
├── datafeed_data_daily_store.py     按日持久化行情
├── datafeed_data_bar_cache.py       回放所需的历史 K 线窗口
├── datafeed_data_market_store.py    应用内持有的完整行情快照
└── datafeed_data_market_module.py   行情模块及生命周期管理
```

### 全市场验证结果

2026-09-29 本机已验证的实际日期为 `2026-01-05` 至 `2026-09-15`，共 8594 个标的、171 个交易日、1418741 条行情、21 个因子。连续两轮计算仅在 `Module-market` 线程读取源数据一次，两轮快照 ID 和因子结果一致，且与模块化之前的结果一致。

| 项目 | 本机测量结果 |
| --- | --- |
| 首轮获取行情，含请求和加载校验 | 0.517 秒 |
| 第二轮获取已缓存行情 | 0.001 秒 |
| 第一轮 / 第二轮因子计算 | 1.292 / 1.263 秒 |
| 行情表 / 21 因子结果表估算内存 | 约 91 / 255 MiB |

表内存不包含排序、计算中间结果及其他进程开销；当前没有内存限额或自动分区淘汰机制。耗时来自本机单次连续两轮验证，可能受操作系统缓存影响，不含进程启动，不代表其他机器或数据规模。验证记录保存在本机 `data/validation/market_module.json`，该目录不纳入版本控制。

2026-10-17 移除默认配置的固定股票名单后，再次通过行情模块验证完整存储；本次不执行全市场遗传搜索、因子评价或事件回放：

| 数据范围 | 标的数 | 行数 | 行情表估算内存 |
| --- | ---: | ---: | ---: |
| 默认配置：2026 年第一季度沪深行情 | 8,293 | 460,370 | 29.4 MiB |
| 2026 年沪深全部已有行情（截至 9 月 15 日） | 8,594 | 1,418,741 | 90.7 MiB |

两组快照的全部行情字段值均与所选源文件直接读取结果一致，没有因股票数量或批次大小截断；同条件再次加载复用快照，应用退出后释放引用。完整验证脚本和结果保存在本机 `data/validation/validate_full_market_storage.py` 与 `data/validation/full_market_storage.json`。上述范围不包含其他年份及其他交易所。

### 沪深全市场行情回放

当前默认加载 `config/config_runtime.json`，使用 `mode = "parquet"`，并设置 `parquet_import.enabled = false`，先执行热启动搜索，再进入留出段行情回放。

启动前根据本机情况检查行情目录、实际可用日期和股票范围。依赖准备好后，使用项目 `.venv` 解释器，在 IDE 中直接运行 `vnpy/vnpy_main.py`，无需命令行参数。

当前已配置 6 个基础因子，并启用 `genetic_search`：先在训练段进行遗传搜索，按训练评分选出最多 5 个新候选，与固定公式合并后冻结。随后预热历史，从留出段开始向策略发布因子事件，回放结束后生成因子评估报告。目前不预置具体策略，主入口未连接下单成交。若使用横截面固定公式，回放要求显式股票池及同一时点行情对齐。

## 基础因子验证配置

直接运行 `vnpy/vnpy_main.py`，自动加载 [config/config_runtime.json](config/config_runtime.json)，执行固定结构热启动遗传搜索、候选冻结、留出段回放及评估。将 `genetic_search.enabled` 和 `expression_iteration.enabled` 同时设为 `false`，可只验证下面 6 个固定公式。默认路径在 `vnpy/config/config_runtime_config.py` 的 `DEFAULT_RUNTIME_CONFIG` 中设置，按源码位置定位，不依赖 IDE 的工作目录。

默认配置读取下载器目录中 10 只沪市股票在 2026-04-30 至 2026-10-30 的日线；`parquet.symbols` 指定代码，`parquet.markets = "SHSE,SZSE"` 选择沪深市场。下载器格式按 `raw/来源/代码.SH.parquet` 或 `代码.SZ.parquet` 保存，缺少指定股票文件或同一股票有多个来源文件时会报错。数据更新后需相应调整配置的结束日期；不同来源的复权和成交量口径须自行核实。年度 Parquet 格式仍受支持。`parquet.batch_size = 100` 控制同一时刻每批最多计算的股票数；不足一批和日期切换时也会处理。基础公式如下：

| 名称 | 公式 | 含义 |
| --- | --- | --- |
| `return_1` | `close / Ref(close, 1) - 1` | 相邻两根 K 线的收盘收益率 |
| `momentum_5` | `close / Ref(close, 5) - 1` | 5 根 K 线间的收盘收益率 |
| `ma_bias_5` | `close / Mean(close, 5) - 1` | 收盘价相对 5 根 K 线均价的偏离 |
| `volatility_5` | `Std(close / Ref(close, 1) - 1, 5)` | 最近 5 个单期收益率的总体标准差，未年化 |
| `volume_ratio_5` | `volume / Mean(volume, 5)` | 当前成交量与最近 5 根 K 线平均成交量的比值 |
| `amplitude_1` | `(high - low) / Ref(close, 1)` | 当根高低价差与上一根收盘价的比值 |

滚动均值包含当前 K 线，窗口按各股票的 K 线数量计数。整组固定公式至少需要 6 根 K 线，回放服务会先等待历史窗口满足再输出结果。公式均不需要横截面对齐。当前没有预置策略；日志定期汇总处理进度，结束时报告行情数、样本数、耗时和队列峰值，不逐条打印。启用评价时，回放结束后另外保存完整研究因子表和评价报告。

因子模块中的行情缓存只保留公式最大回看窗口；策略样本缓存独立设置，默认每只股票 1000 条。多个新式公式编译成统一执行计划，相同窗口子表达式复用，按依赖顺序执行，减少逐因子 `collect` 和 `join`；兼容式公式仍走原有计算接口。计算使用 Polars 内部线程池。

## 因子公式如何计算

固定公式在配置文件顶层的 `alphas` 中定义。启用 `genetic_search` 时，启动阶段先搜索并冻结训练评分靠前的新候选；关闭遗传搜索、启用 `expression_iteration` 时，则生成未筛选的随机候选。两类流程均复用表达式解析、编译和计算。例如固定公式：

```json
"alphas": [
  {"name": "momentum_5", "formula": "close / Ref(close, 5) - 1"}
]
```

以上是配置片段，放在完整 JSON 对象中，与 `mode`、`parquet` 同级。数据与公式通过下面的流程结合：

```text
JSON 配置 → Alpha 对象 → 表达式树 → Polars 编译结果
                                            ↓
历史 K 线 → 行情表（datetime、vt_symbol、close 等）→ 执行 → 因子值
```

`ExpressionParser` 使用 `ast.parse()` 读取公式语法，再转换成项目自己的节点；解析过程不会执行公式中的 Python 代码。上面的公式对应：

```text
sub（减法）
├── div（除法）
│   ├── close（字段）
│   └── ts_delay（Ref 的内部名称）
│       ├── close（字段）
│       └── 5（窗口参数）
└── 1（常数）
```

`ExpressionAnalyzer` 推导依赖字段、最少历史长度和横截面要求；`PolarsCompiler` 将字段映射为行情表的列，将算子转换成 Polars 运算。`PolarsExecutor` 在行情表上执行这些运算。

以 `momentum_5` 为例，核心运算相当于以下代码。输入须先按股票和时间排序，实际编译器会将窗口运算拆成中间计算步骤：

```python
previous_close = pl.col("close").shift(5).over("vt_symbol")
factor = pl.col("close") / previous_close - 1
```

`over("vt_symbol")` 保证每只股票使用自己的历史数据。当前收盘价为 15、5 根 K 线前为 10 时，当前因子值为 `15 / 10 - 1 = 0.5`。表达式树决定运算结构，行情提供具体数值；回放中复用编译结果，无需每根 K 线重新解析公式。

### 窗口与输出频率

5 根 K 线是回看跨度，历史足够后每根新 K 线都能产生一个新值：

| 计算时点 | `momentum_5` 的计算 |
| --- | --- |
| 第 6 根 | 第 6 根收盘价 / 第 1 根收盘价 − 1 |
| 第 7 根 | 第 7 根收盘价 / 第 2 根收盘价 − 1 |
| 第 8 根 | 第 8 根收盘价 / 第 3 根收盘价 − 1 |

对 100 根有效日线，该公式通常有 95 个有效值；零分母、缺失数据等会影响有效数量。当前 6 个固定公式作为必需项等待历史窗口满足，再按股票、日期输出 `AlphaSample`，其中 `features` 保存因子名称到因子值的映射。自动生成候选作为可选项，各自预热完成且数值有效时才附加到 `features`，其空值或除零不会阻断固定公式输出。

### 公式与结果存在哪里

| 位置 | 内容 |
| --- | --- |
| `config.raw["alphas"]` | JSON 中的原始因子名称和公式 |
| `AlphaEngine.definitions` | 解析后的因子定义，包括名称、规范化表达式和历史窗口 |
| `AlphaEngine._compiled` | 以因子名称为键的 Polars 编译结果 |
| `RealtimeAlphaService.latest_samples` | 最近一次计算产生的样本 |
| `RealtimeAlphaService.sample_cache` | 按股票缓存的历史样本 |

这些运行时对象保存在内存中。开启 `factor_evaluation` 后，评价流程还会保存独立的完整研究因子表。主入口会创建引擎提前校验公式；回放服务会根据原始配置再创建计算引擎，因此启动时存在两次解析编译，后续可优化为复用。

## 启动、调度和回放的职责

`vnpy_main.py` 只负责日志初始化、配置加载和启动 `ApplicationRuntime`。运行实例选择执行分支并管理 `ModuleEngine` 生命周期；`ParquetReplay` 负责行情分批、事件投递、队列同步、预热边界和结果统计。遗传算法及其搜索结果转换继续放在 `alpha/mining`，各层通过传入的回放方法连接。

```text
vnpy_main.main
    → ApplicationRuntime.run
        ├─ genetic_search → mining_replay → ParquetReplay.run
        ├─ history_batch → factor_history_batch
        ├─ parquet_import → factor_parquet_batch_runner
        └─ 普通回放 → ParquetReplay.run
```

作为库调用时，使用 `with ApplicationRuntime() as application: application.run(config)`；连续多轮计算复用同一个实例。回放可通过 `application.replay.run(...)` 单独调用，模块引擎可通过 `application.module_engine` 显式传给行情服务。入口模块不再提供全局引擎或原 `run_from_config()`、`run_parquet_replay()` 函数。

## 多股票 K 线的回放链路

```text
main() → load_runtime_config() → ApplicationRuntime.run()
    ↓
genetic_search 启用时：训练段进化 → 按训练评分冻结候选 → 与固定公式合并
    ↓
ParquetReplay.run()：启动 factor 和 strategy 模块
    ↓
ParquetDataFeed.iter_history()：读取、筛选并按时间输出 K 线
    ↓
按同一时间点分批 → factor 队列中的 BAR 事件（bars）
    ↓
RealtimeFactorModule.handle()
    ↓
RealtimeAlphaService.on_bars()
    ├── 更新 BarCache，检查历史窗口
    ├── AlphaEngine.from_bars()：整理行情表
    ├── calculate_latest() → 合并后的 Polars 执行计划
    └── 提取当前时点 AlphaSample，写入样本缓存
    ↓
RealtimeFactorModule._publish_sample()：遗传搜索模式只发布留出段样本，训练段仅预热
    ↓
strategy 队列中的 FACTOR 事件
    ↓
StrategyEngineModule.handle() → StrategyEngine.on_event() → on_factor()
```

两个模块通过各自的队列和线程处理事件。每批投递后，回放入口等待因子及策略队列处理完成，再发送下一批，保持时间顺序并限制积压；工作线程异常会传回调用者。每个 FACTOR 事件只携带对应股票的样本和因子结果，避免不同股票的值混入策略。单根行情可使用 `application.replay.post_bar()` 投递，因子服务仍提供 `on_bar()` 接口。

当前已验证到策略引擎接收因子事件。仓库不再预置具体策略；后续注册的策略只有启用且订阅匹配时才会执行 `strategy.on_factor()`。主入口未注册交易和订单模块，因此尚未形成信号、下单、成交的完整闭环。

## 第一阶段：表达式随机迭代

在当前加载的配置中关闭 `genetic_search.enabled`、开启 `expression_iteration.enabled` 后，在 IDE 中运行现有 [vnpy/vnpy_main.py](vnpy/vnpy_main.py)，即可使用原有随机表达式流程。默认加载 `config/config_runtime.json`，顶层 `expression_iteration` 控制生成过程：

```json
"expression_iteration": {
  "enabled": true,
  "seed": 42,
  "batches": 3,
  "batch_size": 5,
  "max_attempts_per_batch": 500,
  "output_root": "../data/alpha_mining",
  "search_space": {
    "fields": ["open", "high", "low", "close", "volume"],
    "operators": ["add", "sub", "mul", "div", "Ref", "Delta", "Mean", "Std"],
    "windows": [1, 3, 5],
    "max_depth": 4,
    "max_nodes": 20,
    "max_lookback": 20
  }
}
```

上面是运行配置中的片段，不是完整配置文件。默认连续生成 3 批、每批 5 个新候选，总计 15 个，与原有 6 个固定公式合并后直接传给因子模块。候选与固定公式结构相同时保留固定公式名称。批次共享随机数状态和结构哈希集合；同代码、环境、配置和种子下，候选顺序与批次统计可复现。

```text
main → load_runtime_config → prepare_runtime_alphas
     → 分批生成表达式 → 校验、去重、记录 → 合并固定公式
     → ParquetReplay.run → BAR → 因子计算 → FACTOR → strategy
```

生成在回放开始前完成，回放期间公式固定。导入模式复用同一组合并后的公式计算 `factors.parquet`。同时关闭遗传搜索和表达式生成，即恢复纯固定公式流程。

配置可调整 `fields`、`operators`、`constants`、`windows`、`max_depth`、`max_nodes` 和 `max_lookback`。支持现有算子别名，例如 `Ref` 和 `Mean`；第一阶段仅允许行情字段与非横截面算子。深度包括字段和窗口叶子，节点数也包括这些叶子。

每批最多尝试 `max_attempts_per_batch` 次。超过预算仍未补足数量时，保存部分候选并标记 `exhausted`，主入口明确报错，不继续启动回放。达到预算不代表数学上穷尽了搜索空间。

输出位于 `data/alpha_mining/expressions_<时间>_<唯一后缀>/`；配置中的相对 `output_root` 按配置文件目录解析，不依赖 IDE 工作目录。

| 文件 | 内容 |
| --- | --- |
| `config.json` | 有效配置、规范化算子与随机种子 |
| `manifest.json` | 运行状态、环境版本、实际候选数量；`evaluated=false` |
| `batches.jsonl` | 每批生成数、尝试数、重复数和拒绝原因统计 |
| `candidates.jsonl` | 表达式树、公式、哈希、批次、深度、节点数、依赖字段与历史窗口 |
| `alphas.generated.json` | 可由现有 `Alpha` 加载的 `name/formula` 列表 |
| `alphas.config_runtime.json` | 本次实际使用的固定公式与候选，以及可选候选名称；不包含行情配置 |

生成候选已参与行情计算，但不代表有效因子。固定公式保留完整性要求；候选只在值有效时加入因子样本，不会因长窗口或除零阻断固定公式。所有候选都无效且没有固定公式时不发送空样本。生成记录本身仍标记为未评价；开启 `factor_evaluation` 后另行保存本次评价记录，不修改生成历史，也不自动选择候选。

表达式生成由 `ApplicationRuntime.run()` 调度，参数使用运行配置中的 `expression_iteration` 段，生成结果交给 `ParquetReplay.run()` 进入因子计算流程。

## 因子预测能力评价

仍直接运行 `vnpy/vnpy_main.py`。默认运行配置已增加：

```json
"time_split": {
  "train_fraction": 0.7
},
"factor_evaluation": {
  "enabled": true,
  "periods": [1, 5, 10],
  "entry_offset": 1,
  "quantiles": 5,
  "min_assets": 10,
  "output_root": "../data/alpha_evaluation"
}
```

回放完成后，使用同一行情过滤配置重新读取研究区间，由同一组公式批量计算完整因子表。评价按因子独立取有效值，不受策略样本的整组完整性要求或最近 1000 条缓存限制。导入分支则读取本次已落盘的日行情快照。此研究步骤会将所配区间的列式行情和因子表载入内存，扩大股票数或年份范围时需控制规模。

T 日收盘后得到因子，默认以 T+1 日收盘价进入，持有 p 个交易周期，标签为 `close[T+1+p] / close[T+1] - 1`。周期按全股票共享的已观测交易日序列计数；不填补缺失价格，不把零成交量或非正价格的端点当成有效买卖价格，不用未来收益的全样本统计量剔除异常收益。原行情是否复权尚未核实。

遗传进化和报告统一读取顶层 `time_split.train_fraction`，并由 `vnpy/alpha/alpha_time_split.py` 生成交易日切分对象。先对配置股票池实际观测到的日期去重、排序，再按前 70% 为训练段、其余为留出段分配同日全部股票；不按股票记录行数切分。缺失个股价格不会改变该股票的标签日期，也不会填充。旧配置中的 `factor_evaluation.train_fraction` 仍可读取；若新旧设置同时存在且不一致，启动时报错。

训练样本必须同时满足 `signal_date < holdout_start` 和 `label_end_date < holdout_start`，跨界样本剔除。每个预测周期独立处理尾部缺失标签，避免 10 周期缺失导致可计算的 1 周期数据一起丢失。另提供全部区间的描述性结果；不自动按这些结果挑选因子、训练模型或交易。当前采用一次固定切分，尚未执行多轮向前检验。

报告显示训练/留出起止日期及行情天数，各持有期理论上最多可用的因子日期数，以及每个因子的可用标签天数、实际 IC 天数、每日参与股票数量范围。样本损失按“未来日期不足 → 收益跨界 → 端点价格无效 → 因子预热 → 因子无效值 → 截面不可评分”顺序统计，每条股票/日期记录只计一次；损失天数指该阶段整天都已没有剩余样本，部分股票缺失不算整天损失。恒定因子、恒定收益和股票不足的截面诊断可能重叠。

Rank IC 使用 Alphalens 的 Spearman 截面相关；先剔除股票不足、因子恒定或收益恒定的截面。IC 使用全部有效配对，分位数分组失败不会让原本可计算的 IC 消失。报告单独显示分组覆盖率；Rank IC IR 未年化，分组收益是扣除同一截面平均收益后的持有期累计收益，尚未扣除交易成本。

日志最后显示 `[evaluation/complete]` 和输出目录。每次创建独立目录，可直接用浏览器打开其中的 `report.html`，切换因子、周期和区间。

| 文件 | 内容 |
| --- | --- |
| `report.html` | 无外部网络依赖的交互汇总和每日 Rank IC 图 |
| `summary.csv` / `summary.json` | 每个因子、周期和区间的覆盖率、Rank IC、IR、分组收益差、跳过原因 |
| `daily_rank_ic.csv` | 每日 Rank IC 和配对股票数量 |
| `quantile_returns.csv` / `turnover.csv` | 分位数组收益、标准误及分组换手率 |
| `prices.parquet` / `factors.parquet` | 研究行情快照和全部因子值 |
| `labels.parquet` | 未来收益及实际对应的进入/退出日期 |
| `manifest.json` | 配置、公式、数据摘要、文件哈希、分段边界、依赖版本及运行状态 |
| `split.json` | 完整交易日列表、训练/留出范围及交易日列表哈希，供复现和核对 |

本次 100 股票、56 个交易日的验证中，18 个公式可评价，3 个候选恒定；产生 162 条有效因子/周期/区间统计和 27 条跳过记录。留出起点为 2026-03-09，10 周期的留出 IC 只有 6 个有效日，不能据此确认稳定预测能力。

## 从生成因子到策略

因子表达式只定义数值如何计算，不能直接决定买卖。随机流程的 `alphas.generated.json` 保存未筛选候选；遗传流程的 `alphas.selected.json` 保存按训练评分选定并冻结的公式及方向。`factor_evaluation` 输出描述性报告，不会反向修改候选或生成交易规则。若依据留出结果继续调参，还需另留独立测试数据。实验固定组合时应同时关闭 `genetic_search.enabled` 和 `expression_iteration.enabled`。

从选定因子到策略，需要明确因子方向、入场和退出条件、调仓时点、持仓数量或权重，以及交易成本。例如对 `momentum_5`，可以研究“超过阈值发出做多信号，低于退出阈值转为空仓”；阈值和持有规则须在训练数据上确定，再用未参与调整的数据检验。日线收盘后才能得到当日因子，回测成交时间应晚于该收盘时点，不能按同一根 K 线的收盘价成交。当前评价标签默认从下一交易日收盘价开始计算收益，这只是评价口径，不是已经实现的订单撮合规则。

回放时，`RealtimeAlphaService` 把每只股票的因子名和值放在 `AlphaSample.features` 中，并通过 `FACTOR` 事件交给策略模块。当前仓库不预置具体策略。将来确定经过验证的交易规则后，可继承 `StrategyTemplate`，在 `on_factor()` 中读取选定因子，返回 `StrategySignal`（方向）或 `TargetPosition`（目标权重），再通过 `ParquetReplay.register_strategy_module()` 注册。每个 `FACTOR` 事件只包含一只股票；若策略要在同一时点做全股票排名，还需先收齐该时点的股票结果再调仓。

当前主入口未注册交易及订单模块。从信号到目标仓位、风控、下单、成交和计入成本的回测闭环仍需接入并验证。因子评价的 Rank IC 或分组收益不能代替策略回测收益。

## 遗传搜索结果与行情回放

应用调度器 `ApplicationRuntime.run()` 调用 `vnpy/alpha/mining/mining_replay.py` 衔接搜索结果，并将 `ParquetReplay.run` 作为回放入口传入：

```text
同一份行情的训练段 → 初始种群 → 选择、交叉、变异 → 训练评分
    → 按训练评分选出新候选 → 冻结公式和方向 → 合并固定公式
    → 新建回放模块并预热历史 → 留出段 FACTOR 事件 → strategy
    → 使用相同冻结公式生成训练段 / 留出段评估报告
```

默认配置的新增部分如下：

```json
"genetic_search": {
  "enabled": true,
  "select_top": 5,
  "output_root": "../data/alpha_evolution",
  "evolution": {
    "population_size": 20,
    "generations": 3,
    "elite_size": 4,
    "tournament_size": 3
  }
}
```

搜索空间复用 `expression_iteration.search_space`，即使随机生成的 `enabled` 为 `false` 也可进行遗传搜索。遗传搜索启用时优先使用这条流程，跳过随机候选合并；`history_batch` 和 `parquet_import` 必须关闭。训练比例统一使用 `time_split.train_fraction`，不在 `evolution` 中重复设置。

候选只按训练评分排序，排除评分失败、样本不足、得分不为正及与固定公式结构重复的候选。负 Rank IC 候选的方向由训练段确定，导出时转换为 `0 - (原公式)`；固定公式保留配置中的定义。无可用新候选时明确失败，不悄悄回退到固定因子回放。最多选出 `select_top` 个新候选，回放期间公式不再变异。

读取训练段行情是为了给新公式准备历史窗口。该区间不向策略发送 `FACTOR` 事件，从留出起点开始才发布；冻结候选与固定公式均要求有效值完整。回放汇总中的 `bars` 包含预热，`warmup_bars` 为训练段行数，`replay_bars` 为留出段行情行数，`factor_samples` 和 `strategy_samples` 只统计留出段发布的样本。每次运行重新创建因子和策略模块，避免复用旧公式或旧缓存。

结果保存到 `data/alpha_evolution/evolution_<时间>_<唯一后缀>/`：`generation_*.json` 记录每代新候选、来源、父代和训练评分；`alphas.selected.json` 保存实际使用的固定及新公式、训练方向和时间边界；`manifest.json` 记录搜索、回放、评估的完成或失败状态。相对输出目录按配置文件目录解析。此链路验证的是候选因子进入回放及策略接收事件，订单撮合仍需连接具体策略和交易模块。

## 固定结构热启动 GP

主入口默认使用 `genetic_search.evolution.strategy="warm_start"`，按 [Warm Start GP 论文](https://arxiv.org/abs/2412.00896) 的单起点、固定树形方法搜索。原有 `random_gp` 策略继续可用；将已有因子混入随机种群只是种子初始化，不等于这里的结构约束搜索。

可直接使用 [config/config_runtime.json](config/config_runtime.json)：读取与基础配置相同的行情和 6 个 `alphas`，对准入的每个种子分别运行 3 轮进化，每个种群目标为 12 个个体、保留 1 个精英。此配置将搜索深度设为 5，以容纳 `volatility_5`，关闭独立随机公式生成。搜索仅在实际调用时执行：

```powershell
# 主入口按配置执行 GP 搜索
python vnpy/vnpy_main.py
```

种群、代数、精英数及策略统一由配置文件的 `genetic_search.evolution` 提供。

```json
{
  "strategy": "warm_start",
  "population_size": 12,
  "generations": 3,
  "elite_size": 1,
  "attempts_per_generation": 2000,
  "point_mutation_probability": 0.55,
  "crossover_probability": 0.40
}
```

`generations` 表示从单个种子开始的扩展轮数，不包含第 0 代种子本身；种群规模和尝试上限均按单个种子计算，多个种子会增加总计算量。第一轮对种子的单点变异无放回抽样；后续轮次以配置概率执行点变异、受限交叉，剩余概率为直接复制。概率必须有限、非负且总和不超过 1。`elite_size=1` 对应论文的单精英保留，大于 1 是工程扩展。

| 模块 | 热启动职责 |
| --- | --- |
| `ga/ga_structure.py` | `structure_signature` 保存有序连接、节点角色和算子参数签名，忽略可替换的名称与数值 |
| `ExpressionGenerator.grow_from_template` / `PointMutator` | 从有替代值的位置选择一个，替换字段、窗口、常数或兼容算子；不生长子树 |
| `RestrictedCrossover` | 从不同父代的相同路径复制子树，跳过只会得到现有父代的路径 |
| `WarmStartEvolutionEngine` | 为每个准入种子创建独立模板、随机状态、种群和搜索记录，组织选择、精英、去重与有限退出 |
| `FitnessEvaluator` | 复用既有训练评分、共享交易日标签和训练边界，不改变评分公式 |

例如 `Mean(volume, 1)`、`Std(volume, 3)` 和 `Mean(high, 5)` 共享模板，增加 `Abs(...)` 包装层则被拒绝。模板保留字段、常数与窗口的不同节点角色；算子必须有兼容的参数个数和参数角色，当前注册表的算子均返回数值。完整公式仍使用 `tree_fingerprint` 去重。仅深度或节点数相同不能证明树形相同；同形也不能替代字段、类型、回看预算和编译校验。AST 为不可变节点，变异与交叉不修改父代。

每个种子先解析、校验、训练评分，拒绝无有效样本、非有限分数等情况并记录原因；全部种子无效时明确报错，不回退到随机起点。每代只对本代去重，历史个体允许重新进入下一代；训练评分缓存仅存在于一次 `run()` 调用内，绑定同一评分器的数据、时间切分、标签和评分配置，不跨实验复用。达到尝试上限时保留已有种群与最优结果，以 `attempt_limit_reached` 提前结束，不用重复个体填满，不放开模板约束。

`EvolutionResult.seed_runs` 返回各起点的模板、独立随机种子与随机状态、逐代最优分、有效/重复/无效数量、实际评分次数、缓存命中和停止原因。搜索候选汇总按完整公式去重，逐起点最优结果仍独立保留。回放的 `manifest.json` 也保存这些记录；热启动的 `generation_*.json` 文件编号是跨起点的唯一事件序号，文件内 `seed_index` 和 `generation` 表示实际起点及本地代数，`generation=0` 为种子准入事件。

进化只读取训练评分；独立搜索入口在进化完成后才评价留出段，回放入口按训练评分冻结候选。固定树形时节点数复杂度惩罚在同一起点内恒定，不能用它区分这些候选。多起点搜索不自动保证低相关性，可另行使用训练因子池进行互补性分析。当前实现验证算法约束与数据隔离；尚未运行等预算的随机 GP/热启动 GP 多随机种子效果比较，也不保证样本外收益改善或全局最优。

## 表达式树与遗传搜索部件

遗传搜索的六个部件分别放在 `vnpy/alpha/mining/ga/` 下，主入口调用 `vnpy/alpha/mining/mining_evolution.py` 中的搜索函数。

| 部件 | 职责 |
| --- | --- |
| `Population` (`ga/ga_population.py`) | 保存一代个体、检查重复、选出精英并汇总分数 |
| `FitnessEvaluator` (`ga/ga_fitness.py`) | 计算每日 Rank IC、覆盖率、稳定性和树复杂度；只用训练集给进化评分 |
| `Selector` (`ga/ga_selector.py`) | 用锦标赛从当前种群挑选父代 |
| `Crossover` (`ga/ga_crossover.py`) | 从两个父代构造子树交叉的后代 |
| `Mutator` (`ga/ga_mutator.py`) | 修改字段、窗口、常数、算子或子树 |
| `EvolutionEngine` (`ga/ga_engine.py`) | 校验新树、去重、评分、保留精英并推进代际 |

当前适应度以 `|平均 Rank IC| × 覆盖率` 为基础，稳定性提供有上限的加分，节点数带来小幅复杂度惩罚；有效 IC 日期不足时得分为零。这是可调整的初始评分规则，并非最终交易收益。每个新树都经过字段、深度、节点数、回看长度及编译校验，并按结构指纹去重。留出段只在进化结束后评价训练排名靠前的候选，不参与选亲。

`random_gp` 策略的第一代先读取运行配置的 `alphas` 作为种子原型：解析表达树，按 `search_space` 的字段、算子、窗口、常数、深度、节点数和回看长度校验并去重，再用训练段评分。仅 `outcome=scored` 的种子按训练分数准入；种子多于种群容量时保留分数最高的个体，同分保持配置顺序。余下名额由同样通过校验与训练评分的随机候选补齐。`run()` 返回的 `EvolutionResult` 包含种子准入明细、候选和留出段评分。当前配置允许深度为 5 的 `volatility_5`；若降低 `max_depth`，它可能无法准入。

如需按 11 代、每代 100 个体、保留 10 个精英的参数运行随机 GP，在配置文件中填写这些参数并将策略设为 `random_gp`，然后运行主入口。

命令行仅打印训练与留出交易日数、准入种子数、候选数和最高训练分数；遗传搜索不会创建结果目录或写入 JSON 文件。遗传进化使用同一个 `time_split.train_fraction`，训练和留出样本统计也与报告共用 `alpha_sample_diagnostics.py`。2026-10-08 框架重构后的本机试运行生成 1000 个不同结构的候选（随机 188、变异 503、交叉 309），910 个达到有效训练评分条件。该次验证样本仅 100 只股票、56 个交易日，留出段较短；结构去重也不等于经济含义去重，不能将训练排名视为可交易因子。

| 操作 | 示例 |
| --- | --- |
| 参数变异 | 把 `Ref(close, 5)` 的窗口改为 `20` |
| 字段变异 | 把某个字段节点 `close` 换成 `volume` |
| 算子变异 | 把 `Mean(close, 5)` 改成 `Std(close, 5)` |
| 子树交叉 | 在两个候选因子之间交换参数类型兼容的子树 |

这些操作修改树的节点、参数或结构。修改后需要校验算子参数类型、树深度、节点数和回看长度，并排除未来标签等不允许的字段。

```text
生成初始候选树
    → 在训练集计算因子值并评价
    → 选择、交叉、变异
    → 生成下一代并重复训练评价
    → 冻结候选集
    → 验证集筛选与去重
    → 冻结最终集合并生成测试报告
    → 保存因子库，供行情回放使用
```

进化循环只使用训练集得分，留出段不反馈给交叉变异。Rank IC 等用于评价因子与未来收益的关系；相关性指标本身不等同于交易收益。独立测试集、候选间相关性去重、价格复权核实、固定因子库及交易闭环仍待实现。

## 每日更新

### 2026-12-16

**主要改动**

- 整理 [Kronos 论文学习笔记](docs/kronos_study.md)，区分论文的多步实验与本项目的单步预测，补充复习题及验证方法。
- 新增 [单股时序数据集](vnpy/alpha/dataset/dataset_time_series.py)、[训练与预测工作流](vnpy/alpha/modeling/modeling_time_series.py) 和 [独立实验入口](vnpy/alpha/modeling/modeling_series_experiment.py)。支持滚动历史窗口、多步目标、分字段误差及模型保存与加载。
- 在 [模型基类](vnpy/alpha/model/model_template.py) 下分别定义时序预测和可训练时序模型接口，保留原有因子回归。两条流程共用 [日期切分边界](vnpy/alpha/modeling/modeling_dataset.py)，Alphalens 改为生成报告时加载。
- 增加岭回归基线和 Kronos 预测适配器。预测表保留观察截止日期、目标日期、量价预测以及相对观察截止日的收盘涨跌幅和成交量变化率。

**验证与限制**

- 240 根合成日线产生 108 个训练窗口、36 个验证窗口、36 个测试窗口。36 条测试预测均通过价格范围、非负量额和日期顺序检查。
- CPU 版 PyTorch 完成合成数据上的 Transformer 前向传播、反向传播和参数更新验证。49 项模型测试全部通过，包含 [7 项新增时序测试](tests/test_time_series.py) 和 MLP 保存、加载、预测一致性测试。MLP 的学习率调度器有一条弃用警告。
- 全量测试通过 221 项，失败 4 项。原版本 `145b629` 可复现相同失败，涉及评价配置、批量因子文件输出和两项命名检查。
- Kronos 仅用模拟预测器验证了接口。尚未加载真实权重、实现模型微调或验证真实行情上的预测效果。


### 2026-12-12

- 接入 DuckDB 归档，保存候选、评分、逐股逐日因子值和 K 线快照。62 项相关测试通过，并验证同一进程内两轮研究并发写入和共享快照去重。全市场规模的吞吐尚未压测。
- 将主入口的遗传搜索分支直接接到 GP 搜索并返回演化结果，移除该分支的候选冻结、留出段回放和文件输出。

### 2026-10-22

- 整理 README 的主入口使用说明：直接运行 `vnpy/vnpy_main.py`，当时默认加载 `config_runtime_warm_start.json`，自动执行热启动 GP、候选冻结、留出段回放及评价。
- 补充本机项目目录、解释器使用方式、行情及种子配置、搜索空间、随机种子来源、默认进化参数，以及输出文件和停止原因的查看方法。
- 同步“当前状态”和代码入口表。本文根据当前配置与实际调用链编写；本次只修改文档，未重新执行业务测试或金融实验。

### 2026-10-11

- 移除未使用的规则策略、调试策略、Alpha 示例策略及旧信号策略适配模块；清空主入口的默认策略配置，保留策略引擎、模板和信号接口，供后续接入经过验证的规则。
- 同步更新 README 中的策略状态与接入说明。25 项相关测试通过，空策略模块可正常启动并接收因子事件。

### 2026-10-08

- 新增独立遗传搜索入口，并把 `Population`、`FitnessEvaluator`、`Selector`、`Crossover`、`Mutator`、`EvolutionEngine` 拆为独立模块。在默认 100 股票数据上生成并评分 1000 个不同结构的候选；训练集决定进化，留出段仅检查前 20 个。新增共享交易日历标签、训练边界、部件职责及后代唯一性测试，全部 32 项测试通过。
- 下一步扩展研究区间与股票池，核实复权口径，并增加候选相关性去重和独立测试集；本次排名不自动进入策略。

### 2026-10-02

- README 补充从生成候选、评价并固定因子，到读取 `AlphaSample.features` 产生策略信号的接入步骤与接口示例；明确当前主入口尚未完成订单和成交闭环。本次仅修改文档。

### 2026-09-30

- 将 `datafeed` 实现文件统一命名为 `datafeed_` 前缀，保留标准 `__init__.py`，同步更新代码、测试、示例及文档中的导入和路径。
- 更新当前状态和运行入口，补充独立行情模块的数据流、跨轮次快照持有与复用、刷新及退出释放规则，并列明各数据文件职责。
- 命名调整后 136 项测试通过。本次 README 整理沿用 2026-09-29 的真实行情验证数据，区分计算耗时、快照复用耗时与表内存估算，不新增性能测试结论。

### 2026-09-29

- 新增独立 `market` 事件模块及 `MarketDataStore`，按应用生命周期持有行情，支持跨计算轮次复用、显式刷新/清空、失败保留旧快照和退出注销。计算函数仅借用行情快照。
- 模块化后共 136 项测试通过，新增验证多轮公式变更只读一次、并发请求合并为一次加载、调用方修改隔离、刷新失败重试、数据范围切换、计算失败仍保留行情以及生命周期清理。
- 真实 2026 年沪深数据连续计算两轮：8594 个标的、171 个交易日、1418741 行、21 个因子；源文件仅在 `Module-market` 线程读取一次，两轮快照 ID 相同且因子结果一致，也与改造前结果一致。首轮获取行情 0.517 秒，第二轮复用 0.001 秒；记录见 `data/validation/market_module.json`。
- 新增全市场历史行情列式读取、完整区间因子计算与可配置公式分组并发；通过 `history_batch` 接入主入口，并提供 `examples/full_market_batch.py` 和全市场示例配置。
- 共 126 项测试通过，新增覆盖跨年读取、源过滤一致、缺失行情、嵌套截面/时序算子、并行结果一致、异常反馈、配置校验和评价结果复用。
- 本机沪深文件 2026 年第一季度包含 8293 个标的、56 个交易日、460370 行；21 个公式与独立逐因子计算一致，列式行情与原逐条读取后转换的行情一致。
- 三次本机测量：列式读取中位数 0.119 秒；全部公式计算使用 1/2/4 个任务组的中位数分别为 0.356/0.442/0.520 秒。原对象读取加行情表转换单次 8.884 秒。默认选择 1 个任务组，保留共享表达式计划，实际由 Polars 1.40.1 内部 16 线程并行执行。
- 上述耗时可能受操作系统缓存影响，不含进程启动、结果写盘或评价，不代表所有区间与机器的表现。完整测量记录在 `data/validation/history_batch.json`，复验脚本在 `data/validation/validation_validate_history_batch.py`。

### 2026-09-27

**已完成**

- 新增 `alpha/mining` 第一阶段表达式随机迭代：搜索空间校验、按算子签名生成合法树、深度/节点预算、历史窗口限制、编译校验和跨批次结构去重。
- 将生成器接入现有 `vnpy_main.py`，由运行配置控制生成与合并，自动进入导入计算或 `BAR → FACTOR → strategy` 回放链；默认 6 个固定公式加 15 个候选。
- 增加可选候选语义，候选无效值不阻断固定公式；修复时序因子多股票重复发布，以及同一进程重复运行保留旧公式和缓存的问题。
- 为生成尝试设置上限，保存部分结果并明确区分完成、预算耗尽和失败状态。
- 将同一时刻的多股票行情合批，合并因子执行计划并复用窗口子表达式；按回看窗口读取和缓存行情，关闭逐条打印。
- 增加批次排空、工作线程异常反馈和队列峰值统计；每个策略事件隔离为单股票结果。
- 将 Alphalens 评价接到主入口，支持明确进入延迟的 1/5/10 周期标签、训练/留出边界剔除、常数截面识别、分组失败独立记录，并保存数据快照、统计明细和 HTML 报告。

**验证与限制**

- 112 项测试通过，覆盖生成复现、约束、导出、真实事件线程、100 股票分批及末批处理、横截面/时序表达式一致性、单股票事件隔离、异常反馈和评价流程。
- 主入口跑通 100 只真实股票，2026-01-05 至 2026-03-31 共 5600 根日线、56 批、21 个因子。复验回放耗时 1.393 秒（不含表达式生成及进程启动/退出）；因子输出与策略接收均为 5097 个样本，因子/策略队列峰值为 1/100。
- 与独立逐因子执行逐项比较，106832 个有效值在相对误差 `1e-7`、绝对误差 `1e-9` 内一致。500 条窗口预热、3 条 `SHSE.600058` 的必需成交量比值无效，均按原有规则不输出样本。
- 同一 100 股票快照的 3 次计算耗时中位数：逐股票/逐因子参考实现 2.431 秒，批量实现 0.017 秒。这是快照计算对比，不代表整段回放加速倍数。本机 Polars 1.40.1、16 个计算线程；详细结果在 `data/validation/replay_100_stocks.json`。
- 新增评价专项验证：次日进入、缺失价格不填补、长短周期独立样本、训练边界不读取留出价格、正负 Rank IC、常数和无效因子、分位数失败、回放及导入接入、不依赖策略缓存、配置相对路径。真实 21 公式评价产出 162 条有效统计和 27 条常数跳过记录。
- 按用户运行方式从 `vnpy/` 目录执行 `python vnpy_main.py`，真实评价约 19.49 秒；14879 个收益标签与实际端点价格核对通过，4770 个每日 Rank IC 与 SciPy 独立计算一致。HTML 脚本语法检查通过，内置浏览器连接不可用，页面交互尚未实测。
- 尚未接入自动筛选及交叉变异；评价与生成记录分开保存。默认策略未激活，未验证下单成交。

**下一步**

- 扩展研究时间范围、核实复权口径、建立固定评价股票与日期集合，并进一步实现独立验证集上的筛选和进化流程。

### 2026-09-24

**已完成**

- 补充固定公式从 JSON 配置、表达式树到 Polars 执行的完整说明，以及 5 根 K 线窗口逐日输出的例子。
- 说明公式、编译结果和因子样本的内存存储位置，并整理 BAR 与 FACTOR 的队列调用链。
- 补充遗传搜索中参数、字段、算子变异和子树交叉的概念，明确训练、验证、测试边界及尚未实现的部分。

**验证与限制**

- 文档已与当前配置、入口、表达式编译执行及事件处理代码核对，并检查本地链接和 Markdown 代码块。
- 本次仅更新 README；真实行情回放与数值核对结果沿用 2026-09-23 的验证记录，未新增运行验证。

**下一步**

- 验证多股票及横截面计算，完善研究数据与评价流程，再实现候选树生成和进化搜索。

### 2026-09-23

**已完成**

- 当时新建 `config/config_runtime_basic_alphas.json`，配置单股票、小时间范围和 6 个基础因子公式。
- 当时默认配置路径指向该文件，直接运行 `vnpy_main.py` 即可加载，无需命令行参数。
- `vnpy_main.py` 直接从定义文件导入 `Alpha` 和 `AlphaEngine`，便于 IDE 静态定位定义。
- 确认 Alpha 加载流程后，移除临时配置及因子加载日志，保留原有加载逻辑。
- 补充 IDE 启动方式、公式含义及历史窗口说明。

**验证与限制**

- 使用项目 `.venv` 完成新配置加载、表达式解析编译及 6 根合成 K 线计算，6 个因子结果均与独立算术计算一致，确认最少历史长度为 6。
- `tests/test_alpha_formula_pipeline.py` 的 49 项测试通过；默认配置入口检查通过，替换回放调用后验证 `main()` 无参数加载 6 个公式。
- 已验证直接导入与原包级动态导入得到相同的类对象；IDE 跳转交互未实际验证。
- 已用默认配置执行真实行情回放：`SHSE.600000` 在 2026-01-05 至 2026-03-31 共 56 根日线，前 5 根用于准备历史窗口，产生 51 个样本、306 个有限因子值。
- 使用临时观测包装执行真实 `main()` 和原有事件处理逻辑，确认样本缓存保留 51 个样本、策略引擎实际处理 51 个 FACTOR 事件；逐项核对样本时间，最后一日的 6 个因子与独立算术计算一致。
- 默认策略未激活，本次验证到策略模块接收事件为止；自动生成表达式和进化搜索尚未实现。

**下一步**

- 继续验证多股票及横截面公式，再衔接因子评价和策略信号。

### 2026-09-22

**已完成**

- 梳理当前启动入口、Parquet 行情读取、因子计算与策略事件路径。
- 将当时的运行配置中 `parquet_import.enabled` 改为 `false`，默认走行情回放（该旧配置现已移除）。
- 明确因子表达式通过顶层 `alphas` 配置，并梳理 `BAR → RealtimeAlphaService → AlphaEngine → FACTOR → 策略` 调用链。
- 新增 [Alpha 自动搜索设计](docs/alpha_mining_design.md)，确定数据切分、未来收益标签、表达式生成、训练评价、交叉变异及验证筛选流程。
- 新增 [整个项目代码框架](docs/code_framework_design.md)，规划 `alpha/research`、`alpha/mining`、`alpha/library.py` 和 `replay` 的职责与接口。
- 新建本 README，作为项目入口和每日更新记录。
- 调整 `.gitignore`，允许 README 和上述两份设计文档纳入版本管理。

**验证与限制**

- 回放配置已通过 JSON 解析及分支值检查。
- 设计文档已检查文件存在、代码块配对和相关 Git 忽略规则。
- 尚未启动完整行情回放，也未执行自动搜索或模型训练。
- 本次完成的是配置调整与架构设计；规划中的新增业务模块尚未实现。

**下一步**

- 建立研究数据对象、标签起止时间和时间切分接口。
- 使用少量行情与固定示例公式，验证“行情 → 因子 → 标签 → 评价”。
- 再实现候选表达式生成、单批评价和进化搜索。

## 更新记录约定

- 后续每次完成项目改动，同步维护“当前状态”和当天的更新记录。
- 日期按北京时间，使用 `YYYY-MM-DD`；新日期放在“每日更新”最上方，同一天的改动补充到同一条目。
- 每条记录说明实际完成的改动、相关文件、验证结果及未完成事项；设计完成不能写成代码已实现。
- 只记录有依据的工作，不推测补写历史日期；没有改动的日期不需要空记录。
- 每日记录随项目开发维护，不表示已配置定时自动执行任务。

后续日期可使用以下模板：

```markdown
### YYYY-MM-DD

**已完成**
- 具体改动与相关文件。

**验证与限制**
- 实际执行的检查、结果，以及尚未验证的部分。

**下一步**
- 待处理事项。
```
# 股票池配置

所有入口共用 `config/config_runtime.json` 的 `parquet.symbols`。当前固定为 10 只沪市股票；设为 `null` 时不按代码筛选，`parquet.markets` 决定读取的市场，数据也可能包含非普通股票。设置固定池时，填写逗号分隔的代码，并确保 `parquet.markets` 包含相应市场，例如 `SHSE.600000,SZSE.000001`。固定池用于截面计算时，缺少股票行情可能导致当日截面被跳过。

原建模配置使用的 100 只沪市股票名单如下，可复制到 `parquet.symbols`；同时设置 `parquet.markets` 为 `SHSE`。这是历史研究名单，不是指数官方成分股。

```text
SHSE.600000,SHSE.600004,SHSE.600006,SHSE.600007,SHSE.600008,SHSE.600009,SHSE.600010,SHSE.600011,SHSE.600012,SHSE.600015,SHSE.600016,SHSE.600017,SHSE.600018,SHSE.600019,SHSE.600020,SHSE.600021,SHSE.600022,SHSE.600023,SHSE.600025,SHSE.600026,SHSE.600027,SHSE.600028,SHSE.600029,SHSE.600030,SHSE.600031,SHSE.600032,SHSE.600033,SHSE.600035,SHSE.600036,SHSE.600037,SHSE.600038,SHSE.600039,SHSE.600048,SHSE.600050,SHSE.600051,SHSE.600052,SHSE.600053,SHSE.600054,SHSE.600055,SHSE.600056,SHSE.600057,SHSE.600058,SHSE.600059,SHSE.600060,SHSE.600061,SHSE.600062,SHSE.600063,SHSE.600064,SHSE.600066,SHSE.600067,SHSE.600071,SHSE.600072,SHSE.600073,SHSE.600075,SHSE.600076,SHSE.600078,SHSE.600079,SHSE.600080,SHSE.600081,SHSE.600082,SHSE.600084,SHSE.600085,SHSE.600088,SHSE.600089,SHSE.600094,SHSE.600095,SHSE.600096,SHSE.600097,SHSE.600098,SHSE.600099,SHSE.600100,SHSE.600101,SHSE.600103,SHSE.600104,SHSE.600105,SHSE.600106,SHSE.600107,SHSE.600108,SHSE.600109,SHSE.600110,SHSE.600111,SHSE.600113,SHSE.600114,SHSE.600115,SHSE.600116,SHSE.600117,SHSE.600118,SHSE.600119,SHSE.600120,SHSE.600121,SHSE.600123,SHSE.600125,SHSE.600126,SHSE.600127,SHSE.600128,SHSE.600129,SHSE.600130,SHSE.600131,SHSE.600132,SHSE.600133
```
