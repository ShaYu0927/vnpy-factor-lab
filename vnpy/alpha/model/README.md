# 模型训练接口

`create_model` 支持 `linear`、`ridge`、`random_forest` 和 `lightgbm` 等模型。四种模型使用相同的 `fit(dataset, reweighter=None)` 和 `predict(dataset, segment)` 接口。

使用 `FrameDataset(..., feature_names=[...])` 显式指定特征。模型在训练时记录特征顺序，预测时按名称选列；训练表可以包含 `_label_` 元数据或权重列。没有声明特征时，为兼容旧数据集，会从训练表推断特征并排除保留字段和权重列；其他元数据应使用显式特征列表。

可通过 `ColumnReweighter("importance")` 对训练行提供非负有限权重，必须至少有一个正权重。LightGBM 的权重只应用于训练集，验证集早停指标不加权。权重列需要在调用模型时的训练表中存在；现有 `AlphaModelWorkflow.run_frames` 的因子输入路径不会自动保留额外权重列，因此该路径不能直接使用列权重。

LightGBM 默认使用验证集早停；`early_stopping_rounds=0` 时使用固定的 `num_boost_round`，不读取验证集。选参后的重新拟合应由调用方新建模型，明确将允许使用的训练集和验证集合并，并根据验证阶段的最佳轮数设置固定训练轮数。此接口本身不执行滚动训练或重新拟合。

模型的 `training_info()` 返回类型、参数、特征及拟合状态；LightGBM 额外记录最佳迭代轮数和实际迭代轮数。工作流将信息写入模型产物 metadata，命令行实验也写入 manifest。每个窗口或参数组合应创建新模型实例。
