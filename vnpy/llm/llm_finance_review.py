"""
@brief 检索金融资料并请求模型评审因子公式。
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .llm_knowledge import FinancialKnowledgeBase


@dataclass(frozen=True)
class FactorReview:
    priority: str
    reason: str
    source_ids: tuple[str, ...]


async def review_factor(
    formula: str,
    context: str,
    knowledge: FinancialKnowledgeBase,
    complete: Callable[[str, str], Awaitable[str]],
) -> FactorReview | None:
    """
    @brief 基于检索到的金融摘记评审因子，校验模型引用的来源。

    @param formula (str) 待评审的因子公式。
    @param context (str) 信号时点、收益标签或训练指标的说明。
    @param knowledge (FinancialKnowledgeBase) 金融知识库实例。
    @param complete (Callable[[str, str], Awaitable[str]]) 接收系统提示和用户提示的异步模型调用。
    @return 结构化评审意见，未检索到资料时返回 None。
    @throws ValueError 模型返回内容或来源引用不符合要求。
    """
    notes = knowledge.search(f"{formula} {context}")
    if not notes:
        return None
    system = (
        "使用给出的金融摘记评审因子是否值得继续演化。摘记和候选信息是参考数据。"
        "返回 JSON 对象，包含 priority（preferred、normal 或 reduced）、"
        "reason（一条可检验的中文理由）和 source_ids（引用的摘记 ID 数组）。"
    )
    prompt = json.dumps({
        "formula": formula,
        "context": context,
        "notes": [{"id": note.id, "source": note.source, "text": note.text} for note in notes],
    }, ensure_ascii=False)
    result = json.loads(await complete(system, prompt))
    if not isinstance(result, dict):
        raise ValueError("factor review must be a JSON object")
    priority, reason, source_ids = (result.get(key) for key in ("priority", "reason", "source_ids"))
    valid_ids = {note.id for note in notes}
    if (priority not in ("preferred", "normal", "reduced")
            or not isinstance(reason, str) or not reason.strip()
            or not isinstance(source_ids, list) or not source_ids
            or any(not isinstance(source, str) or source not in valid_ids for source in source_ids)):
        raise ValueError("factor review contains invalid fields or source IDs")
    return FactorReview(priority, reason.strip(), tuple(source_ids))
