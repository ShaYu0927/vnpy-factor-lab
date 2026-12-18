from typing import Any

from .alpha_logger import logger


__all__ = [
    "logger",
    "Alpha",
    "MarketFrame",
    "FactorFrame",
    "SessionSplit",
    "TimeSplitConfig",
    "AlphaDefinition",
    "AlphaEngine",
    "AlphaSample",
    "AlphaSampleCache",
    "AlphaDataset",
    "Segment",
    "to_datetime",
    "AlphaModel",
    "BaseModel",
    "FineTunableAlphaModel",
    "Reweighter",
    "ColumnReweighter",
    "AlphaStrategy",
    "BacktestingEngine",
    "AlphaLab",
]


def __getattr__(name: str) -> Any:
    """
    @brief Lazily import optional alpha components on first access.

    @param name (str)
    """
    if name == "Alpha":
        from .alpha_formula import Alpha

        values = {"Alpha": Alpha}
    elif name in {"MarketFrame", "FactorFrame", "SessionSplit", "TimeSplitConfig"}:
        from .alpha_domain import FactorFrame, MarketFrame, SessionSplit, TimeSplitConfig

        values = {
            "MarketFrame": MarketFrame,
            "FactorFrame": FactorFrame,
            "SessionSplit": SessionSplit,
            "TimeSplitConfig": TimeSplitConfig,
        }
    elif name in {"AlphaDefinition", "AlphaEngine", "AlphaSample", "AlphaSampleCache"}:
        from .alpha_definition import AlphaDefinition
        from .alpha_engine import AlphaEngine, AlphaSample, AlphaSampleCache

        values = {
            "AlphaDefinition": AlphaDefinition,
            "AlphaEngine": AlphaEngine,
            "AlphaSample": AlphaSample,
            "AlphaSampleCache": AlphaSampleCache,
        }
    elif name in {"AlphaDataset", "Segment", "to_datetime"}:
        from vnpy.alpha.dataset.dataset_template import AlphaDataset
        from vnpy.alpha.dataset.dataset_utility import Segment, to_datetime

        values = {
            "AlphaDataset": AlphaDataset,
            "Segment": Segment,
            "to_datetime": to_datetime,
        }
    elif name in {
        "AlphaModel",
        "BaseModel",
        "FineTunableAlphaModel",
        "Reweighter",
        "ColumnReweighter",
    }:
        from vnpy.alpha.model.model_template import AlphaModel, BaseModel, FineTunableAlphaModel
        from vnpy.alpha.model.model_reweighter import ColumnReweighter, Reweighter

        values = {
            "AlphaModel": AlphaModel,
            "BaseModel": BaseModel,
            "FineTunableAlphaModel": FineTunableAlphaModel,
            "Reweighter": Reweighter,
            "ColumnReweighter": ColumnReweighter,
        }
    elif name in {"AlphaStrategy", "BacktestingEngine"}:
        from vnpy.alpha.strategy.strategy_template import AlphaStrategy
        from vnpy.alpha.strategy.strategy_backtesting import BacktestingEngine

        values = {
            "AlphaStrategy": AlphaStrategy,
            "BacktestingEngine": BacktestingEngine,
        }
    elif name == "AlphaLab":
        from .alpha_lab import AlphaLab

        values = {"AlphaLab": AlphaLab}
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals().update(values)
    return values[name]
