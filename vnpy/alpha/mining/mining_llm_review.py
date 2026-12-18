"""
@brief 将 GP 训练结果传给独立的金融因子评审模块。
"""

import asyncio
from dataclasses import asdict
from pathlib import Path

from vnpy.common.common_logger import get_logger
from vnpy.llm.llm_client import ChatClient
from vnpy.llm.llm_config import load_llm_config
from vnpy.llm.llm_finance_review import review_factor
from vnpy.llm.llm_knowledge import FinancialKnowledgeBase

from .ga.ga_config import EvolutionConfig
from .ga.ga_population import Individual, Population


def build_population_reviewer(config_path: Path, options: EvolutionConfig):
    """
    @brief 创建本轮搜索使用的种群评审回调。

    @param config_path (Path) 独立的 LLM 配置文件。
    @param options (EvolutionConfig) 提供训练收益标签的入场延迟和持有期。
    @return 接收种群并返回评审记录的回调。
    """
    config = load_llm_config(config_path)
    knowledge = FinancialKnowledgeBase(config.knowledge_path)
    client = ChatClient.from_config(config)
    logger = get_logger("genetic.llm_review")
    cache = {}

    async def review_candidate(item: Individual):
        """
        @brief 异步评审单个候选，并按公式指纹缓存结果。

        @param item (Individual) 已计算训练适应度的候选。
        @return 因子指纹和评审结果，无法评审时结果为 None。
        """
        candidate, fitness = item.candidate, item.fitness
        key = candidate.fingerprint
        if key not in cache:
            context = (
                f"A-share daily signal. Entry delay: {options.entry_offset} trading days. "
                f"Holding period: {options.period} trading days. Train Rank IC: "
                f"{fitness.rank_ic}; coverage: {fitness.coverage}; valid IC days: {fitness.ic_days}. "
                "Use only training evidence to assess the next search step."
            )
            try:
                cache[key] = await review_factor(candidate.formula, context, knowledge, client.complete)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                logger.warning("LLM review unavailable (%s)", type(exc).__name__)
                return key, None
        return key, cache[key]

    async def review_batch(population: Population) -> dict:
        """
        @brief 并发评审当代训练分最高的三个候选。

        @param population (Population) 已评分的当代种群。
        @return 以因子指纹为键的评审记录。
        """
        results = await asyncio.gather(
            *(review_candidate(item) for item in population.ranked()[:3]),
        )
        return {key: asdict(review) for key, review in results if review is not None}

    def review_population(population: Population) -> dict:
        """
        @brief 让同步演化循环在代际边界等待异步评审批次。

        @param population (Population) 已评分的当代种群。
        @return 以因子指纹为键的评审记录。
        """
        return asyncio.run(review_batch(population))

    return review_population
