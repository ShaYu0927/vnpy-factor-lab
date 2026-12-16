"""Construct model algorithms without coupling them to the common workflow."""

from vnpy.alpha.dataset.dataset_time_series import WindowSpec
from .model_template import AlphaModel, TimeSeriesModel


def create_time_series_model(name: str, spec: WindowSpec = WindowSpec(), **parameters) -> TimeSeriesModel:
    """Keep multi-step forecasts separate from single-score AlphaModel callers."""
    from .models.models_time_series import KronosAdapter, WindowRidge

    if name == "kronos":
        return KronosAdapter(spec, **parameters)
    if name == "ridge":
        return WindowRidge(spec, **parameters)
    raise ValueError(f"unknown time series model {name!r}, use kronos or ridge")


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

        defaults = {"n_estimators": 100, "random_state": 42, "n_jobs": 1}
        return SklearnModel(RandomForestRegressor(**{**defaults, **parameters}))

    raise ValueError(
        f"unknown model {name!r}; use linear, lasso, ridge, ridge_custom, random_forest, lightgbm or mlp"
    )
