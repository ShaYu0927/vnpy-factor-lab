"""Construct the factor Transformer without importing PyTorch during factor mining."""

from .model_template import AlphaModel


def resolve_model_class(name: str = "transformer") -> type[AlphaModel]:
    """Validate model dependencies before starting an expensive search for training."""
    if name != "transformer":
        raise ValueError(f"unknown model {name!r}; only 'transformer' is supported")
    from .models.models_transformer import FactorTransformer

    return FactorTransformer


def create_model(name: str = "transformer", **parameters) -> AlphaModel:
    return resolve_model_class(name)(**parameters)
