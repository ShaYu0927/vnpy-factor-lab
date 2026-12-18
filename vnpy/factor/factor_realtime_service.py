"""将实时行情 Bar 接入统一的 Alpha 引擎，使用缓存历史计算最新因子。"""

from __future__ import annotations

from datetime import datetime
from collections.abc import Sequence

from vnpy.alpha.alpha_definition import AlphaDefinition
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_engine import AlphaEngine, AlphaSample, AlphaSampleCache
from vnpy.alpha.alpha_pool import FrozenAlphaPool
from vnpy.datafeed.datafeed_data_bar_cache import BarCache
from vnpy.factor.core.core_factor_engine import FactorBatchResult, FactorValue


class RealtimeAlphaService:
    """管理实时行情缓存、因子批量计算和计算结果缓存。"""

    def __init__(
        self,
        bar_cache: BarCache,
        sample_cache: AlphaSampleCache,
        definitions: Sequence[AlphaDefinition | Alpha] = (),
        frequency: str = "60s",
        universe: Sequence[str] | None = None,
        alpha_engine: AlphaEngine | None = None,
        optional_names: Sequence[str] = (),
        factor_pool: FrozenAlphaPool | None = None,
        pool_factor_name: str = "synergy_score",
        **_legacy_options,
    ) -> None:
        """
        @brief 初始化实时因子计算服务。

        参数:
            bar_cache: 保存各股票历史 Bar 的行情缓存。
            sample_cache: 保存计算结果的 Alpha 样本缓存。
            definitions: 因子定义，用于创建默认 Alpha 引擎。
            frequency: 服务读取缓存时使用的行情周期。
            universe: 固定股票池；截面计算要求股票池完整且时间同步。
            alpha_engine: 可选的外部 Alpha 引擎。
            optional_names: 可选因子名称，不参与必需历史长度的计算。
            factor_pool: 冻结的日频协同组合，要求显式股票池及完整同步截面。
            pool_factor_name: 组合值在 AlphaSample 和 FACTOR 事件中的因子名称。
            _legacy_options: 接收旧接口参数，当前实现不使用。

        @param bar_cache (BarCache)
        @param sample_cache (AlphaSampleCache)
        @param definitions (Sequence[AlphaDefinition | Alpha])
        @param frequency (str)
        @param universe (Sequence[str] | None)
        @param alpha_engine (AlphaEngine | None)
        @param optional_names (Sequence[str])
        @param factor_pool (FrozenAlphaPool | None)
        @param pool_factor_name (str)
        @param _legacy_options (Any)
        """
        self.bar_cache = bar_cache
        self.sample_cache = sample_cache
        self.frequency = frequency
        self.factor_pool = factor_pool
        self.pool_factor_name = pool_factor_name
        if factor_pool is not None:
            if frequency != "1d":
                raise ValueError("factor pools currently require frequency='1d'")
            if alpha_engine is not None:
                raise ValueError("pool service builds its own engine from frozen definitions")
            definitions = factor_pool.merge_definitions(definitions)
            if not isinstance(pool_factor_name, str) or not pool_factor_name.isidentifier():
                raise ValueError("pool_factor_name must be an identifier")
            if pool_factor_name in {item.name for item in definitions} | {"datetime", "vt_symbol"}:
                raise ValueError("pool_factor_name conflicts with a registered factor")
            if set(optional_names) & {item.name for item in factor_pool.alphas}:
                raise ValueError("pool member factors cannot be optional")
        self.definitions = tuple(definitions)

        # 优先使用外部引擎，否则根据传入的因子定义创建引擎。
        self.alpha_engine = alpha_engine or AlphaEngine(self.definitions)
        self.optional_names = tuple(optional_names)

        # 可选因子必须已经注册到实际使用的引擎中。
        if set(self.optional_names) - {item.name for item in self.alpha_engine.definitions}:
            raise ValueError("optional alpha names must be registered definitions")

        # 取所有非可选因子的最大回看长度，作为最低历史数量要求。
        # 没有非可选因子时，默认至少需要一根 Bar。
        self.required_min_bars = max(
            (
                item.lookback
                for item in self.alpha_engine.definitions
                if item.name not in self.optional_names
            ),
            default=1,
        )

        # 股票池去重并保留原始顺序，集合用于快速判断股票是否属于池内。
        self.universe = tuple(dict.fromkeys(universe or ()))
        self._universe_set = frozenset(self.universe)
        if factor_pool is not None:
            if len(self.universe) < factor_pool.min_assets:
                raise ValueError("factor pool requires an explicit universe with enough stocks")
            self.required_min_bars = max(self.required_min_bars, factor_pool.warmup_bars)
            if bar_cache.maxlen < self.required_min_bars:
                raise ValueError("bar cache is smaller than the pool warmup requirement")
        self.requires_cross_section = self.alpha_engine.requires_cross_section or factor_pool is not None
        self._pool_at: datetime | None = None
        self._pool_done = False
        self.pool_counts: dict[str, int] = {}
        self.pool_status: dict = {}

        # 保存最近一次 on_bars 调用生成的两种结果表示。
        self.latest_batch_result = FactorBatchResult()
        self.latest_samples: list[AlphaSample] = []

    def on_bar(self, bar) -> AlphaSample | None:
        """
        @brief 接收单根 Bar 通过批量入口更新行情并计算因子。

        返回:
            当前股票的 Alpha 样本；没有生成对应结果时返回 None。

        @param bar (MarketBar) 支持行情字段的记录，可以是 MarketBar 或兼容记录。
        """
        samples = self.on_bars([bar] if bar is not None else [])

        # 从批量结果中查找当前股票的样本。
        return next(
            (sample for sample in samples if sample.symbol == bar.symbol),
            None,
        )

    def on_bars(self, bars: Sequence) -> list[AlphaSample]:
        """
        @brief 接收同一时间戳的一批 Bar 使用各股票缓存历史计算最新因子。

        流程:
            校验输入 → 更新行情缓存 → 收集历史 → 计算 → 保存样本。

        返回:
            本次生成的 Alpha 样本；无可计算数据时返回空列表。

        异常:
            ValueError: 批次时间戳不一致、股票重复或行情发生时间倒退。

        @param bars (Sequence)
        """
        # 每次调用先清空上一次结果，避免提前返回时残留旧结果。
        self.latest_samples = []
        self.latest_batch_result = FactorBatchResult()

        # 排除空 Bar；配置股票池时，只接收池内股票。
        bars = [
            bar
            for bar in bars
            if bar is not None
            and (
                not self._universe_set
                or bar.symbol in self._universe_set
            )
        ]

        # 没有有效行情或服务没有配置因子时，不更新缓存、不计算。
        if not bars or not self.definitions:
            return []

        # 一个批次只能对应同一时间点。
        at = _bar_datetime(bars[0])
        if any(_bar_datetime(bar) != at for bar in bars):
            raise ValueError("a bar batch must contain a single timestamp")

        # 同一批次内，每只股票只能出现一次。
        symbols = tuple(bar.symbol for bar in bars)
        if len(set(symbols)) != len(symbols):
            raise ValueError("a bar batch must contain unique symbols")
        if self.factor_pool is not None:
            if self._pool_at is not None:
                if at < self._pool_at:
                    raise ValueError("out-of-order pool timestamp")
                if at == self._pool_at and self._pool_done:
                    raise ValueError("pool timestamp has already been completed")
                if at > self._pool_at:
                    self.finish_timestamp(self._pool_at)
            self._pool_at, self._pool_done = at, False

        # 先校验全部 Bar，再统一更新缓存。
        for bar in bars:
            # 输入未提供周期时，补上服务配置的默认周期。
            if not getattr(bar, "frequency", None):
                bar.frequency = self.frequency
            if self.factor_pool is not None and bar.frequency != self.frequency:
                raise ValueError("pool bar frequency does not match the configured frequency")

            # 拒绝早于缓存最新时间的行情；同时间戳行情不在此处拒绝。
            previous = self.bar_cache.get_last_bar(
                bar.symbol,
                self.frequency,
            )
            if previous is not None and _bar_datetime(previous) > at:
                raise ValueError(f"out-of-order bar for {bar.symbol}")

        for bar in bars:
            self.bar_cache.update(bar)

        # 时序因子只收集本批次股票。
        # 截面因子则收集完整股票池，供排名等跨股票运算使用。
        if self.requires_cross_section:
            symbols = self.universe or tuple(self.bar_cache.symbols())

        # 为每只股票读取引擎要求的最近若干根历史 Bar。
        bars_by_symbol = {
            symbol: self.bar_cache.get_bars(
                symbol=symbol,
                frequency=self.frequency,
                count=max(self.alpha_engine.min_bars, self.required_min_bars),
            )
            for symbol in symbols
        }

        if self.factor_pool is not None:
            # No standardization or publication until every configured stock is
            # current. Stale cached bars never stand in for a missing member.
            if any(not history or _bar_datetime(history[-1]) != at for history in bars_by_symbol.values()):
                return []
            self._pool_done = True
            if any(len(history) < self.required_min_bars for history in bars_by_symbol.values()):
                self._record_pool_status("warmup", at)
                return []
            if at.date() < self.factor_pool.train_end:
                self._record_pool_status("training_history", at)
                return []
            if self.alpha_engine.requires_cross_section:
                calendars = {tuple(_bar_datetime(bar) for bar in history[-self.alpha_engine.min_bars:])
                             for history in bars_by_symbol.values()}
                if len(calendars) != 1:
                    self._record_pool_status("invalid_cross_section", at, "cross-sectional formula histories are not aligned")
                    return []

        # 剔除历史不足以计算必需因子的股票。
        bars_by_symbol = {
            symbol: bars
            for symbol, bars in bars_by_symbol.items()
            if len(bars) >= self.required_min_bars
        }
        if not bars_by_symbol:
            return []

        if self.requires_cross_section:
            # 截面计算必须显式配置股票池，且所有股票历史数量达标。
            if not self.universe or len(bars_by_symbol) != len(self.universe):
                return []

            # 所有股票最新一根 Bar 必须到达当前时间点。
            # 尚未同步时先保留已更新的缓存，等待后续行情到达。
            if any(
                _bar_datetime(bars[-1]) != at
                for bars in bars_by_symbol.values()
            ):
                return []

        # 将各股票历史转换为引擎使用的表格数据。
        frame = self.alpha_engine.from_bars(bars_by_symbol)

        # 计算指定时间点的最新因子样本，并传入可选因子名单。
        samples = self.alpha_engine.calculate_latest(
            frame,
            at=at,
            optional_names=self.optional_names,
        )
        if self.factor_pool is not None:
            if {sample.symbol for sample in samples} != self._universe_set:
                self._record_pool_status("invalid_cross_section", at, "missing or nonfinite required factor values")
                return []
            try:
                samples = self.factor_pool.combine(samples, self.pool_factor_name)
            except ValueError as exc:
                self._record_pool_status("invalid_cross_section", at, str(exc))
                return []
            self._record_pool_status("published", at)

        # 同时保留 Alpha 样本和旧 Factor 接口需要的结果格式。
        self.latest_batch_result = _to_factor_result(samples)
        self.latest_samples = samples

        # 将本次样本加入结果缓存，供后续策略或其他模块读取。
        for sample in samples:
            self.sample_cache.add(sample)

        return samples

    def _record_pool_status(self, status: str, at: datetime, reason: str = "") -> None:
        """
        @brief 记录当前截面的因子池状态及诊断信息。

        @param status (str)
        @param at (datetime)
        @param reason (str)
        """
        self.pool_counts[status] = self.pool_counts.get(status, 0) + 1
        self.pool_status = {"status": status, "at": at.isoformat(), "reason": reason}

    def finish_timestamp(self, at: datetime) -> None:
        """
        @brief Close a replay/live snapshot and record any missing current bars.

        @param at (datetime)
        """
        if self.factor_pool is None or self._pool_at != at or self._pool_done:
            return
        missing = [symbol for symbol in self.universe if (
            (bar := self.bar_cache.get_last_bar(symbol, self.frequency)) is None or _bar_datetime(bar) != at
        )]
        self._pool_done = True
        self._record_pool_status("incomplete_cross_section", at, f"missing current bars: {', '.join(missing)}")

    def calculate_latest_cross_section(
        self,
        symbols: Sequence[str],
        at: datetime | None = None,
        count: int | None = None,
        **_legacy_options,
    ) -> list[AlphaSample]:
        """
        @brief 从缓存读取指定股票的历史，直接计算最新因子样本。

        参数:
            symbols: 参与计算的股票列表。
            at: 目标时间，具体处理方式由 Alpha 引擎决定。
            count: 每只股票读取的历史数量，默认使用引擎最低要求。
            _legacy_options: 接收旧接口参数，当前实现不使用。

        说明:
            此入口不执行 on_bars 中的股票池完整性和时间同步检查，
            也不更新 latest_samples、latest_batch_result 或样本缓存。
            启用协同池时禁止此入口，须通过 on_bars 计算完整同步截面。

        @param symbols (Sequence[str])
        @param at (datetime | None)
        @param count (int | None)
        @param _legacy_options (Any)
        """
        # count 为 None 或 0 时，使用引擎默认历史数量。
        if self.factor_pool is not None:
            raise ValueError("pool calculation requires synchronized on_bars, not an unchecked cache query")
        required = count or self.alpha_engine.min_bars

        # 读取指定股票、指定周期的缓存历史。
        bars = {
            symbol: self.bar_cache.get_bars(
                symbol=symbol,
                frequency=self.frequency,
                count=required,
            )
            for symbol in symbols
        }

        # 排除没有历史数据的股票，再转换为引擎输入表。
        frame = self.alpha_engine.from_bars(
            {key: value for key, value in bars.items() if value}
        )

        return self.alpha_engine.calculate_latest(
            frame,
            at=at,
            optional_names=self.optional_names,
        )

    def calculate(self, frame) -> object:
        """
        @brief 使用同一个 Alpha 引擎计算外部传入的数据表。

        供离线调用方使用，不读取或更新实时缓存。

        @param frame (pl.DataFrame)
        """
        if self.factor_pool is not None:
            raise ValueError("pool calculation requires synchronized on_bars")
        return self.alpha_engine.calculate(frame)


def _bar_datetime(bar) -> datetime:
    """
    @brief 提取 Bar 的时间戳。

    按 datetime、bob、eob 的顺序取第一个真值字段，
    并要求最终取出的值是 datetime 对象。

    @param bar (MarketBar) 可通过 datetime、bob 或 eob 取得时间的行情记录。
    """
    value = (
        getattr(bar, "datetime", None)
        or getattr(bar, "bob", None)
        or getattr(bar, "eob", None)
    )
    if not isinstance(value, datetime):
        raise ValueError("bar must contain a datetime/bob/eob datetime")
    return value


def _to_factor_result(samples: Sequence[AlphaSample],) -> FactorBatchResult:
    """
    @brief 将 Alpha 样本转换为旧 Factor 接口的批量结果。

    每个样本中的每个因子生成一个 FactorValue
    保存股票、因子名称、因子值及样本时间。

    @param samples (Sequence[AlphaSample])
    """
    values = [
        FactorValue(
            symbol=sample.symbol,
            factor_name=name,
            value=value,
            trade_date=sample.datetime.isoformat(),
            primary_field="value",
        )
        for sample in samples
        for name, value in sample.features.items()
    ]
    return FactorBatchResult(values=values)


# 保留旧类名，使原有导入和调用继续使用新的 Alpha 服务。
RealtimeFactorService = RealtimeAlphaService

__all__ = ["RealtimeAlphaService", "RealtimeFactorService"]
