from __future__ import annotations

from dataclasses import dataclass

from vnpy.alpha.expression.expression_parser import ExpressionParser
from vnpy.alpha.expression.expression_node import Node


def enabled_alpha_records(raw: object) -> list[dict]:
    """
    @brief Return active definitions, allowing drafts to remain in the config.

    @param raw (object)
    """
    if not isinstance(raw, list) or any(not isinstance(item, dict) for item in raw):
        raise ValueError("alphas must be a list of name/formula objects")
    active = []
    for item in raw:
        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("alpha enabled must be a boolean")
        if enabled:
            active.append({key: value for key, value in item.items() if key != "enabled"})
    return active


@dataclass(frozen=True, slots=True)
class Alpha:
    """Immutable name and formula for one observable Alpha feature."""

    name: str
    formula: str

    def __post_init__(self) -> None:
        """
        @brief 解析因子公式并保存后续计算所需的表达式。
        """
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError("alpha name must be a valid identifier")
        if self.name in {"datetime", "vt_symbol"}:
            raise ValueError("alpha name must not shadow an index column")
        if not isinstance(self.formula, str) or not self.formula.strip():
            raise ValueError("alpha formula must be a non-empty string")

    def parse(self) -> Node:
        """
        @brief Parse the formula without changing the definition.
        """
        return ExpressionParser().parse(self.formula)
