"""Shared feature contract for model training and inference."""

from vnpy.alpha.model.model_reweighter import ColumnReweighter, Reweighter


def training_features(dataset, frame, reweighter: Reweighter | None = None) -> list[str]:
    """Use declared features when available; reject reserved metadata as inputs."""
    declared = getattr(dataset, "feature_names", None)
    excluded = {"datetime", "vt_symbol", "label", "prediction", "weight"}
    if isinstance(reweighter, ColumnReweighter):
        excluded.add(reweighter.column)
    names = list(declared) if declared is not None else [
        name for name in frame.columns
        if name not in excluded and not name.startswith("_label_")
    ]
    if not names or len(names) != len(set(names)):
        raise ValueError("training requires unique, nonempty feature names")
    if any(name in excluded or name.startswith("_label_") for name in names):
        raise ValueError("feature names must not contain reserved or weight columns")
    missing = set(names) - set(frame.columns)
    if missing:
        raise ValueError(f"training features missing: {sorted(missing)}")
    if "label" not in frame.columns:
        raise ValueError("learning data must contain a 'label' column")
    return names
