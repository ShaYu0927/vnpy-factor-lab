from __future__ import annotations

from concurrent.futures import Future

import polars as pl

from vnpy.event.event_base_module import BaseModule, make_module_entry
from vnpy.event.event_event import EngineEvent, EventType
from .modeling_output import export_batch

from .modeling_service import (
    DefaultModelTrainingService,
    ModelTrainingService,
    training_request_from_event,
    frame_training_request_from_event,
)

class ModelModule(BaseModule):
    """
    模型训练的事件适配模块。

    接收训练请求或因子批次就绪事件，将事件数据转换为训练请求，
    交给训练服务同步执行，并保存状态、回传成功或失败事件。
    具体的数据准备和模型训练逻辑由训练服务负责。
    """

    def handle(self, event: EngineEvent) -> None:
        """
        @brief 接收模型或因子批次事件并调度相应的训练。

        @param event (EngineEvent)
        """
        if event.event_type not in (EventType.MODEL_TRAIN_REQUEST, EventType.FACTOR_BATCH_READY):
            return

        response_target = event.get("response_target") or event.source
        try:
            if event.event_type == EventType.FACTOR_BATCH_READY:
                config = event.get("config", self.get_config("modeling", {}))
                request = frame_training_request_from_event({**event.data, "config": config})
            else:
                request = (frame_training_request_from_event(event.data)
                           if "factors" in event.data or "market" in event.data
                           else training_request_from_event(event.data))
            result = self.training_service.train(request)
            summary = None
            if event.event_type == EventType.FACTOR_BATCH_READY and event.get("output") is not None:
                summary = self._finish_batch(result, request, event.get("output"))
        except Exception as exc:
            self.set_state("latest_error", exc)
            if response_target:
                self.post(
                    target=response_target,
                    event_type=EventType.MODEL_FAILED,
                    symbol=event.symbol,
                    data={"error": exc, "request_id": event.event_id},
                )
            return

        self.set_state("latest_result", result)
        self.set_state("latest_error", None)
        if response_target:
            self.post(
                target=response_target,
                event_type=EventType.MODEL_TRAINED,
                symbol=event.symbol,
                data={"result": result, "summary": summary, "request_id": event.event_id},
            )

    def _finish_batch(self, result, request, output):
        """
        @brief 保存批次训练结果并发送可选的排名回测请求。

        @param result (FittedTrainingResult)
        @param request (FrameTrainingRequest)
        @param output (Path)
        """
        model, predictions = export_batch(result, request, output)
        summary = {"model": model}
        target = request.config.get("prediction_target")
        if target:
            # 策略模块只能收到测试期的预测和行情，不能访问训练标签或模型对象。
            test = predictions.filter(pl.col("segment") == "test")
            market = request.market.filter(pl.col("datetime") >= test["datetime"].min())
            reply = Future()
            if not self.post(target, EventType.MODEL_PREDICTIONS_READY, {
                "predictions": test, "market": market, "output": output, "reply": reply,
                "backtest": request.config["backtest"],
            }):
                raise RuntimeError("strategy rejected model predictions")
            summary["backtest"] = reply.result(timeout=request.config.get("timeout_seconds", 300))
        return summary

    @property
    def training_service(self) -> ModelTrainingService:
        """
        @brief Return the injected implementation through the abstract interface.
        """
        service = self.get_object("training_service")
        if service is None:
            service = DefaultModelTrainingService()
            self.set_object("training_service", service)
        if not isinstance(service, ModelTrainingService):
            raise TypeError("training_service must implement ModelTrainingService")
        return service


model_module_entry = make_module_entry(ModelModule)
