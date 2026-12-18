"""Construct the factor Transformer without importing PyTorch during factor mining."""

from .model_template import AlphaModel


def resolve_model_class(name: str = "transformer") -> type[AlphaModel]:
    """
    @brief Validate model dependencies before starting an expensive search for training.

    @param name (str)
    """
    if name != "transformer":
        raise ValueError(f"unknown model {name!r}; only 'transformer' is supported")
    from .models.models_transformer import FactorTransformer

    return FactorTransformer


def create_model(name: str = "transformer", **parameters) -> AlphaModel:
    """
    @brief 按模型名称和参数创建 Alpha 模型。

    @param name (str)
    @param parameters (Any)
    """
    return resolve_model_class(name)(**parameters)
