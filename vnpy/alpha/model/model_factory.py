"""Construct model algorithms without coupling them to the common workflow."""

from .model_template import AlphaModel


def create_model(name: str = "linear", **parameters) -> AlphaModel:
    """
    根据模型名称创建模型对象，不在这里执行训练。

    参数：
        name: 模型名称, 默认使用普通线性回归。
        parameters: 传给模型构造函数的关键字参数。 例如 fit_intercept=True、alpha=0.1。

    返回：
        供公共训练、预测流程使用的模型对象。
    """

    # 普通线性回归：学习各因子的系数，通过线性组合预测标签。
    if name == "linear":
        # 在选中该模型时才导入对应模块。
        from .models.linear.linear_regression import LinearRegressionModel

        # **parameters 将参数字典展开为构造函数的关键字参数。
        return LinearRegressionModel(**parameters)

    # Lasso 回归：使用 L1 正则化，可将部分因子的系数压到 0。
    if name == "lasso":
        from .models.linear.lasso import LassoModel

        return LassoModel(**parameters)

    # LightGBM：通过逐步增加决策树，学习特征与标签之间的非线性关系。
    if name == "lightgbm":
        from .models.models_lgb_model import LgbModel

        return LgbModel(**parameters)

    # 多层感知机：使用多层神经网络学习特征与标签之间的关系。
    if name == "mlp":
        from .models.models_mlp_model import MlpModel

        return MlpModel(**parameters)

    # 岭回归和随机森林复用 SklearnModel，
    # 将 sklearn 算法包装成项目统一使用的模型接口。
    if name == "ridge":
        from .models.linear.ridge import create_ridge_model

        return create_ridge_model(**parameters)

    if name == "ridge_custom":
        from .models.ridge_custom.ridge import CustomRidgeModel

        return CustomRidgeModel(**parameters)

    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        from .models.models_sklearn_model import SklearnModel

        # 为随机森林补充默认参数。
        if name == "random_forest":
            parameters = {
                "n_estimators": 100,  # 默认训练 100 棵决策树。
                "random_state": 42,   # 固定随机种子，便于复现实验。
                "n_jobs": 1,          # 使用单个任务执行，不启用并行。
                **parameters,        # 调用方传入的同名参数覆盖以上默认值。
            }

        # 根据名称选择算法类，展开参数创建实例，
        # 再用 SklearnModel 衔接项目的数据读取、训练和预测接口。
        return SklearnModel(
            RandomForestRegressor(**parameters)
        )

    # 名称不属于以上六种模型时，给出明确的错误提示。
    raise ValueError(
        f"unknown model {name!r}; use linear, lasso, ridge, ridge_custom, random_forest, lightgbm or mlp"
    )
