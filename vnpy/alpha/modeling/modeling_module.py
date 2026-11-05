from __future__ import annotations

from vnpy.event.event_base_module import BaseModule, make_module_entry
from vnpy.event.event_event import EngineEvent, EventType

from .modeling_service import (
    DefaultModelTrainingService,
    ModelTrainingService,
    training_request_from_event,
    frame_training_request_from_event,
    FrameTrainingRequest,
)

class ModelModule(BaseModule):
    """Event adapter around the synchronous alpha-modeling workflow."""

    def handle(self, event: EngineEvent) -> None:
        if event.event_type not in (EventType.MODEL_TRAIN_REQUEST, EventType.FACTOR_BATCH_READY):
            return

        response_target = event.get("response_target") or event.source
        try:
            if event.event_type == EventType.FACTOR_BATCH_READY:
                config = self.get_config("modeling", {})
                factors = event.get("factors")
                features = config.get("feature_names")
                if features is None and hasattr(factors, "columns"):
                    features = [name for name in factors.columns if name not in {"datetime", "vt_symbol"}]
                request = frame_training_request_from_event({**event.data, "feature_names": features, "config": config})
            else:
                request = (frame_training_request_from_event(event.data)
                           if "factors" in event.data or "market" in event.data
                           else training_request_from_event(event.data))
            result = self.training_service.train(request)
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
                data={"result": result, "request_id": event.event_id},
            )

        signal_target = event.get("signal_target")
        if signal_target and result.predictions:
            self.post(
                target=signal_target,
                event_type=EventType.ALPHA_SIGNAL,
                symbol=event.symbol,
                data={
                    "predictions": result.predictions,
                    "selected_features": (result.artifact.feature_names
                                          if isinstance(request, FrameTrainingRequest)
                                          else result.selected_features),
                    "request_id": event.event_id,
                },
            )

    @property
    def training_service(self) -> ModelTrainingService:
        """Return the injected implementation through the abstract interface."""
        service = self.get_object("training_service")
        if service is None:
            service = DefaultModelTrainingService()
            self.set_object("training_service", service)
        if not isinstance(service, ModelTrainingService):
            raise TypeError("training_service must implement ModelTrainingService")
        return service


model_module_entry = make_module_entry(ModelModule)
