from __future__ import annotations

from abc import ABC
from typing import Any, Sequence, Union
from vnpy.strategy.strategy_context import StrategyContext, TargetPosition, StrategySignal


StrategyOutput = Union[StrategySignal, TargetPosition]
class StrategyTemplate(ABC):
    """
    Base class for strategies managed by StrategyEngine.

    Responsibilities:
        1. Manage strategy lifecycle.
        2. Receive events.
        3. Make trading decisions.
        4. Return signals or target positions.

    Strategy should not send orders directly.
    Order generation, risk check and execution should be handled by
    PortfolioEngine, RiskEngine and ExecutionEngine.
    """

    author = ""

    def __init__(
        self,
        strategy_engine: Any,
        strategy_name: str,
        symbols: Sequence[str],
        factor_names: Sequence[str] | None = None,
        setting: dict[str, Any] | None = None,
    ) -> None:
        """
        @brief 保存策略名称、运行上下文以及启停状态。

        @param strategy_engine (Any)
        @param strategy_name (str)
        @param symbols (Sequence[str])
        @param factor_names (Sequence[str] | None)
        @param setting (dict[str, Any] | None)
        """
        self.strategy_engine = strategy_engine
        self.strategy_name = strategy_name
        self.symbols = list(symbols)
        self.factor_names = list(factor_names or [])
        self.setting = setting or {}

        self.inited = False
        self.trading = False

    def on_init(self, context: StrategyContext) -> None:
        """
        @brief Called once before the strategy starts.

        @param context (StrategyContext)
        """

    def on_start(self, context: StrategyContext) -> None:
        """
        @brief Called when the strategy is started.

        @param context (StrategyContext)
        """

    def on_stop(self, context: StrategyContext) -> None:
        """
        @brief Called when the strategy is stopped.

        @param context (StrategyContext)
        """

    def on_bar(
        self,
        context: StrategyContext,
        bar: Any,
    ) -> list[StrategyOutput]:
        """
        @brief Handle bar event.

        Return strategy signals or target positions.

        @param context (StrategyContext)
        @param bar (Any)
        """
        return []

    def on_factor(
        self,
        context: StrategyContext,
        sample: Any,
        factor_result: Any = None,
    ) -> list[StrategyOutput]:
        """
        @brief Handle factor event.

        Return strategy signals or target positions.

        @param context (StrategyContext)
        @param sample (Any)
        @param factor_result (Any)
        """
        return []

    def on_signal(
        self,
        context: StrategyContext,
        signal: StrategySignal,
    ) -> list[StrategyOutput]:
        """
        @brief Handle upstream strategy signal event.

        @param context (StrategyContext)
        @param signal (StrategySignal)
        """
        return []

    def on_timer(
        self,
        context: StrategyContext,
    ) -> list[StrategyOutput]:
        """
        @brief Handle timer event.

        This is useful for daily rebalancing, tail-close strategy,
        scheduled factor calculation, etc.

        @param context (StrategyContext)
        """
        return []

    def on_order(
        self,
        context: StrategyContext,
        order: Any,
    ) -> list[StrategyOutput]:
        """
        @brief Handle order update event.

        Usually used to update internal state.

        @param context (StrategyContext)
        @param order (Any)
        """
        return []

    def on_trade(
        self,
        context: StrategyContext,
        trade: Any,
    ) -> list[StrategyOutput]:
        """
        @brief Handle trade update event.

        Usually used to update internal state.

        @param context (StrategyContext)
        @param trade (Any)
        """
        return []

    def write_log(self, context: StrategyContext, msg: str) -> None:
        """
        @brief Write strategy log.

        Logger can be injected through context.params or handled by StrategyEngine.

        @param context (StrategyContext)
        @param msg (str)
        """
        logger = context.params.get("logger")

        if logger:
            logger.info("[%s] %s", self.strategy_name, msg)
