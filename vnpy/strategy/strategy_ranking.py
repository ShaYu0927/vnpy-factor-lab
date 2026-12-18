"""仅在历史数据上按模型预测排序和回测，不连接委托模块。"""

from threading import Lock

import polars as pl

from vnpy.alpha.modeling.modeling_backtesting import RankingBacktestConfig, backtest_ranking
from vnpy.event.event_base_module import BaseModule, make_module_entry
from vnpy.event.event_event import EngineEvent, EventType

RANKING_MODULE = "ranking_backtest"
_REGISTRATION_LOCK = Lock()


class RankingBacktestModule(BaseModule):
    def handle(self, event: EngineEvent) -> None:
        """
        @brief 处理模型预测就绪事件并回传排名回测结果。

        @param event (EngineEvent)
        """
        if event.event_type != EventType.MODEL_PREDICTIONS_READY:
            return
        reply = event.get("reply")
        if not reply.set_running_or_notify_cancel():
            return
        try:
            summary = self._backtest(event)
        except Exception as exc:
            self.set_state("latest_error", exc)
            reply.set_exception(exc)
            return
        self.set_state("latest_error", None)
        self.set_state("latest_result", summary)
        reply.set_result(summary)

    def _backtest(self, event: EngineEvent) -> dict:
        """
        @brief 对测试段预测排序并写出历史回测产物。

        @param event (EngineEvent)
        """
        predictions = event.get("predictions")
        if predictions.is_empty() or not (predictions["segment"] == "test").fill_null(False).all():
            raise ValueError("ranking requires test predictions only")
        ranked = predictions.sort(
            ["datetime", "prediction", "vt_symbol"], descending=[False, True, False]
        ).with_columns(pl.col("vt_symbol").cum_count().over("datetime").alias("rank"))
        settings = {k: v for k, v in event.get("backtest").items() if k != "enabled"}
        result = backtest_ranking(event.get("market"), ranked, RankingBacktestConfig(**settings))
        output = event.get("output")
        ranked.write_parquet(output / "ranking.parquet")
        result.daily.write_csv(output / "portfolio_daily.csv")
        result.trades.write_csv(output / "trades.csv")
        return {"segment": "test", "metrics": result.metrics, "ranking": str(output / "ranking.parquet")}


def register_ranking_module(engine) -> str:
    """
    @brief 在事件引擎中注册并启动历史排名模块。

    @param engine (ModuleEngine)
    """
    with _REGISTRATION_LOCK:
        if not engine.module_exists(RANKING_MODULE):
            if not engine.register_module(RANKING_MODULE, make_module_entry(RankingBacktestModule), queue_size=8):
                raise RuntimeError("could not register ranking module")
        if not engine.is_module_started(RANKING_MODULE) and not engine.start_module(RANKING_MODULE):
            raise RuntimeError("could not start ranking module")
    return RANKING_MODULE
