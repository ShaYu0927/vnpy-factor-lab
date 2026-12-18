from __future__ import annotations

import math
import os
import time
import traceback
from abc import ABC, abstractmethod
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from numbers import Real
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from vnpy.common.common_logger import get_logger


logger = get_logger("factor.engine")


class ExecutionMode(str, Enum):
    """
    Factor execution mode.

    SYNC:
        Best for debugging and small datasets.

    THREAD:
        Best for I/O-heavy tasks, pandas/numpy/polars operations that may release GIL,
        or real-time pipelines where calculation should not block the callback thread.

    PROCESS:
        Best for pure Python CPU-heavy factor calculation. Factor objects and input data
        must be picklable.
    """

    SYNC = "sync"
    THREAD = "thread"
    PROCESS = "process"
    
@dataclass(slots=True)
class FactorContext:
    """
    Runtime context passed to every factor.
    trade_date:
        Current calculation date or timestamp.

    params:
        Extra runtime parameters. Keep it read-only by convention.
    """

    trade_date: Optional[str] = None
    params: Mapping[str, Any] = field(default_factory=dict)


class FactorStatus(str, Enum):
    """Calculation status of one normalized factor value."""

    READY = "ready"
    INSUFFICIENT = "insufficient"
    INVALID = "invalid"


FactorFieldValue = int | float | str | bool | None


@dataclass(frozen=True, slots=True)
class FactorOutput:
    """Canonical output returned directly by new factor implementations."""

    value: float | None
    fields: Mapping[str, FactorFieldValue] = field(default_factory=dict)
    status: FactorStatus = FactorStatus.READY
    reason: str = ""


@dataclass(slots=True)
class FactorValue:
    """
    Single factor output.
    """
    symbol: str
    factor_name: str
    value: float | None
    trade_date: Optional[str] = None
    primary_field: Optional[str] = None
    status: FactorStatus = FactorStatus.READY
    fields: Dict[str, FactorFieldValue] = field(default_factory=dict)
    reason: str = ""
    version: str = "1"
    raw_value: Any = field(default=None, repr=False, compare=False)
    extra: Dict[str, FactorFieldValue] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """
        @brief Merge the deprecated ``extra`` input into canonical ``fields``.
        """
        if self.extra:
            self.fields = {**self.extra, **self.fields}
        self.extra = self.fields

    @property
    def is_ready(self) -> bool:
        """
        @brief 判断因子计算结果是否包含可用数值。
        """
        return self.status == FactorStatus.READY and self.value is not None

    def to_dict(self) -> Dict[str, Any]:
        """
        @brief Return a stable, serialization-safe representation.
        """
        return {
            "symbol": self.symbol,
            "factor_name": self.factor_name,
            "trade_date": self.trade_date,
            "value": self.value,
            "primary_field": self.primary_field,
            "status": self.status.value,
            "fields": dict(self.fields),
            "reason": self.reason,
            "version": self.version,
        }


@dataclass(slots=True)
class FactorError:
    """
    Calculation error record.
    """

    symbol: str
    factor_name: str
    error: str
    traceback_text: str
    
@dataclass(slots=True)
class FactorBatchResult:
    """
    Batch result returned by FactorEngine.
    """
    values: List[FactorValue] = field(default_factory=list)
    errors: List[FactorError] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        """
        @brief 判断批次结果中是否存在阻止成功的错误。
        """
        return not self.errors

    def get(self, symbol: str, factor_name: str) -> Optional[FactorValue]:
        """
        @brief Return one factor value by its stable composite key.

        @param symbol (str)
        @param factor_name (str)
        """
        for value in self.values:
            if value.symbol == symbol and value.factor_name == factor_name:
                return value
        return None

    def for_symbol(self, symbol: str) -> Dict[str, FactorValue]:
        """
        @brief Return all factor values for one symbol, keyed by factor name.

        @param symbol (str)
        """
        return {
            value.factor_name: value
            for value in self.values
            if value.symbol == symbol
        }

    def scalar_map(self, symbol: str) -> Dict[str, float | None]:
        """
        @brief Return the normalized scalar feature vector for one symbol.

        @param symbol (str)
        """
        return {
            factor_name: value.value
            for factor_name, value in self.for_symbol(symbol).items()
        }

    def to_records(self) -> List[Dict[str, Any]]:
        """
        @brief Return values as serialization-safe row records.
        """
        return [value.to_dict() for value in self.values]
    
class Factor(ABC):
    """
    Base class of all factors.

    Important rule:
        Factor should be stateless or read-only after construction.
        Do not create threads inside a Factor.
        Do not mutate shared global state inside calculate().
    """

    name: str = "base_factor"
    min_bars: int = 1
    primary_field: Optional[str] = None

    @abstractmethod
    def calculate(self, symbol: str, data: Any, context: FactorContext) -> Any:
        """
        @brief Calculate factor value for one symbol.

        Args:
            symbol: Security symbol, for example "sh.600000".
            data: Historical bars or feature table of this symbol.
            context: Runtime context.

        Returns:
            A scalar, FactorOutput, or legacy result object. The engine
            normalizes every supported return type into FactorValue.

        @param symbol (str)
        @param data (Any)
        @param context (FactorContext)
        """

        raise NotImplementedError

    def validate(self, symbol: str, data: Any, context: FactorContext) -> bool:
        """
        @brief Optional validation hook.

        Override this method if the factor needs to check data length,
        columns, frequency, suspension status, etc.

        @param symbol (str)
        @param data (Any)
        @param context (FactorContext)
        """
        return data is not None
    

@dataclass(frozen=True, slots=True)
class FactorTask:
    """
    Internal calculation task.
    """
    symbol: str
    factor: Factor
    data: Any
    context: FactorContext
    
@dataclass(slots=True)
class FactorEngineConfig:
    """
    Engine configuration.
    """
    mode: ExecutionMode = ExecutionMode.SYNC
    max_workers: Optional[int] = None
    fail_fast: bool = False
    skip_invalid_data: bool = True
    chunk_size: int = 256

    def resolved_workers(self) -> int:
        """
        @brief 计算配置允许使用的工作线程数量。
        """
        if self.max_workers and self.max_workers > 0:
            return self.max_workers

        cpu_count = os.cpu_count() or 1

        if self.mode == ExecutionMode.PROCESS:
            return max(1, cpu_count - 1)

        if self.mode == ExecutionMode.THREAD:
            return min(32, cpu_count * 4)

        return 1
    
class FactorEngine:
    """
    Factor calculation scheduler.

    Responsibilities:
        1. Build factor calculation tasks.
        2. Choose sync/thread/process execution mode.
        3. Collect values and errors.
        4. Keep factor implementation clean and independent from concurrency logic.
    """

    def __init__(self, factors: Sequence[Factor], mode: ExecutionMode = ExecutionMode.SYNC, max_workers: Optional[int] = None, fail_fast: bool = False, skip_invalid_data: bool = True, chunk_size: int = 256,) -> None:
        """
        @brief 初始化因子注册表和计算执行配置。

        @param factors (Sequence[Factor])
        @param mode (ExecutionMode)
        @param max_workers (Optional[int])
        @param fail_fast (bool)
        @param skip_invalid_data (bool)
        @param chunk_size (int)
        """
        if not factors:
            raise ValueError("factors must not be empty")

        self._factors: Tuple[Factor, ...] = tuple(factors)
        self._config = FactorEngineConfig(
            mode=mode,
            max_workers=max_workers,
            fail_fast=fail_fast,
            skip_invalid_data=skip_invalid_data,
            chunk_size=chunk_size,
        )

        self._check_factor_names()
        self._executor: Optional[Executor] = None
        if self._config.mode == ExecutionMode.THREAD:
            self._executor = self._create_executor()


    @property
    def factors(self) -> Tuple[Factor, ...]:
        """
        @brief 返回已配置的因子集合。
        """
        return self._factors

    @property
    def config(self) -> FactorEngineConfig:
        """
        @brief 返回当前因子引擎配置。
        """
        return self._config

    def calculate_one(self, symbol: str, data: Any, context: Optional[FactorContext] = None,) -> FactorBatchResult:
        """
        @brief Calculate all factors for one symbol.

        @param symbol (str)
        @param data (Any)
        @param context (Optional[FactorContext])
        """
        return self.calculate_many({symbol: data}, context=context)

    def calculate_many(self, symbol_data_map: Mapping[str, Any], context: Optional[FactorContext] = None, ) -> FactorBatchResult:
        """
        @brief Calculate all configured factors for many symbols.

        Args:
            symbol_data_map:
                Mapping from symbol to bars/table/features.

            context:
                Runtime context, for example trade_date.

        @param symbol_data_map (Mapping[str, Any])
        @param context (Optional[FactorContext])
        """
        if not symbol_data_map:
            return FactorBatchResult()

        start = time.perf_counter()
        ctx = context or FactorContext()
        tasks = self._build_tasks(symbol_data_map, ctx)


        if self._config.mode == ExecutionMode.SYNC:
            result = self._run_sync(tasks)
        else:
            result = self._run_parallel(tasks)

        result.elapsed_ms = (time.perf_counter() - start) * 1000.0
        return result

    def calculate_factor_cross_section(self, factor_name: str, symbol_data_map: Mapping[str, Any], context: Optional[FactorContext] = None,) -> FactorBatchResult:
        """
        @brief Calculate one specific factor across many symbols.
        Useful for cross-sectional factor ranking.

        @param factor_name (str)
        @param symbol_data_map (Mapping[str, Any])
        @param context (Optional[FactorContext])
        """

        factor = self._get_factor(factor_name)
        engine = FactorEngine(
            factors=[factor],
            mode=self._config.mode,
            max_workers=self._config.max_workers,
            fail_fast=self._config.fail_fast,
            skip_invalid_data=self._config.skip_invalid_data,
            chunk_size=self._config.chunk_size,
        )
        return engine.calculate_many(symbol_data_map, context=context)

    def _check_factor_names(self) -> None:
        """
        @brief 检查请求的因子名称是否合法。
        """
        seen = set()
        for factor in self._factors:
            if not factor.name:
                raise ValueError("factor.name must not be empty")
            if factor.name in seen:
                raise ValueError(f"duplicate factor name: {factor.name}")
            seen.add(factor.name)

    def _get_factor(self, factor_name: str) -> Factor:
        """
        @brief 按名称取得注册的因子实例。

        @param factor_name (str)
        """
        for factor in self._factors:
            if factor.name == factor_name:
                return factor
        raise KeyError(f"factor not found: {factor_name}")

    def _build_tasks(self, symbol_data_map: Mapping[str, Any], context: FactorContext,) -> List[FactorTask]:
        """
        @brief 为请求的股票和因子构造待执行任务。

        @param symbol_data_map (Mapping[str, Any])
        @param context (FactorContext)
        """
        tasks: List[FactorTask] = []

        for symbol, data in symbol_data_map.items():
            for factor in self._factors:
                if self._config.skip_invalid_data and not factor.validate(symbol, data, context):
                    continue

                tasks.append(
                    FactorTask(
                        symbol=symbol,
                        factor=factor,
                        data=data,
                        context=context,
                    )
                )

        return tasks

    def _run_sync(self, tasks: Sequence[FactorTask]) -> FactorBatchResult:
        """
        @brief 在当前线程逐个运行因子计算任务。

        @param tasks (Sequence[FactorTask])
        """
        values: List[FactorValue] = []
        errors: List[FactorError] = []

        for task in tasks:
            value, error = _execute_factor_task(task)
            if error is not None:
                errors.append(error)
                if self._config.fail_fast:
                    break
            elif value is not None:
                values.append(value)

        return FactorBatchResult(values=values, errors=errors)

    def _run_parallel(self, tasks: Sequence[FactorTask]) -> FactorBatchResult:
        """
        @brief 并发运行因子任务并汇总结果。

        @param tasks (Sequence[FactorTask])
        """
        values: List[FactorValue] = []
        errors: List[FactorError] = []

        if not tasks:
            return FactorBatchResult()

        futures = self._submit_tasks_with_recovery(tasks)

        for future in as_completed(futures):
            value, error = future.result()

            if error is not None:
                errors.append(error)
                if self._config.fail_fast:
                    self._cancel_remaining(futures)
                    break
            elif value is not None:
                values.append(value)

        return FactorBatchResult(values=values, errors=errors)

    def _submit_tasks_with_recovery(self, tasks: Sequence[FactorTask]) -> List[Future]:
        """
        @brief 提交因子任务并在执行器失效时恢复。

        @param tasks (Sequence[FactorTask])
        """
        executor = self._ensure_executor()

        try:
            return self._submit_tasks(executor, tasks)
        except RuntimeError as exc:
            message = str(exc)
            if "interpreter shutdown" in message:
                logger.warning("skip factor tasks because interpreter is shutting down")
                return []

            if "shutdown" not in message:
                raise

            logger.warning("factor executor was shutdown unexpectedly, recreating it")
            self._executor = None
            executor = self._ensure_executor()
            return self._submit_tasks(executor, tasks)

    def _ensure_executor(self) -> Executor:
        """
        @brief 按候选执行模式获取或创建执行器。
        """
        if self._executor is None:
            self._executor = self._create_executor()

        return self._executor

    def _submit_tasks(self, executor: Executor, tasks: Sequence[FactorTask],) -> List[Future]:
        """
        @brief 将一批因子任务提交到指定执行器。

        @param executor (Executor)
        @param tasks (Sequence[FactorTask])
        """
        return [executor.submit(_execute_factor_task, task) for task in tasks]

    def _cancel_remaining(self, futures: Iterable[Future]) -> None:
        """
        @brief 取消尚未开始的因子任务。

        @param futures (Iterable[Future])
        """
        for future in futures:
            if not future.done():
                future.cancel()

    def _select_executor(self):
        """
        @brief 按任务和配置选择执行器类型。
        """
        if self._config.mode == ExecutionMode.THREAD:
            return ThreadPoolExecutor

        if self._config.mode == ExecutionMode.PROCESS:
            return ProcessPoolExecutor

        raise ValueError(f"unsupported execution mode: {self._config.mode}")

    def _create_executor(self) -> Executor:
        """
        @brief 根据执行模式创建进程或线程执行器。
        """
        if self._config.mode == ExecutionMode.THREAD:
            return ThreadPoolExecutor(
                max_workers=self._config.resolved_workers(),
                thread_name_prefix="factor-worker",
            )

        executor_cls = self._select_executor()
        return executor_cls(max_workers=self._config.resolved_workers())

def _execute_factor_task(task: FactorTask) -> Tuple[Optional[FactorValue], Optional[FactorError]]:
    """
    @brief Top-level worker function.

    It must stay at module top level so ProcessPoolExecutor can pickle it.

    @param task (FactorTask)
    """

    factor = task.factor
    symbol = task.symbol

    try:
        raw_value = factor.calculate(symbol=symbol, data=task.data, context=task.context)
        return (
            _normalize_factor_value(
                symbol=symbol,
                factor=factor,
                raw_value=raw_value,
                trade_date=task.context.trade_date,
            ),
            None,
        )
    except Exception as exc:
        return (
            None,
            FactorError(
                symbol=symbol,
                factor_name=factor.name,
                error=str(exc),
                traceback_text=traceback.format_exc(),
            ),
        )


def _normalize_factor_value(
    symbol: str,
    factor: Factor,
    raw_value: Any,
    trade_date: Optional[str],
) -> FactorValue:
    """
    @brief Normalize scalar, canonical, and legacy factor outputs.

    @param symbol (str)
    @param factor (Factor)
    @param raw_value (Any)
    @param trade_date (Optional[str])
    """
    if isinstance(raw_value, FactorOutput):
        value = _normalize_number(raw_value.value)
        status = raw_value.status
        reason = raw_value.reason
        fields = _normalize_fields(raw_value.fields)

        if status == FactorStatus.READY and value is None:
            status = FactorStatus.INVALID
            reason = reason or "ready factor output must contain a finite value"

        return FactorValue(
            symbol=symbol,
            factor_name=factor.name,
            value=value,
            trade_date=trade_date,
            primary_field=factor.primary_field,
            status=status,
            fields=fields,
            reason=reason,
            raw_value=raw_value,
        )

    if raw_value is None:
        return FactorValue(
            symbol=symbol,
            factor_name=factor.name,
            value=None,
            trade_date=trade_date,
            primary_field=factor.primary_field,
            status=FactorStatus.INSUFFICIENT,
            reason="factor returned no value",
        )

    if isinstance(raw_value, Real):
        value = _normalize_number(raw_value)
        status = FactorStatus.READY if value is not None else FactorStatus.INVALID
        return FactorValue(
            symbol=symbol,
            factor_name=factor.name,
            value=value,
            trade_date=trade_date,
            primary_field=factor.primary_field,
            status=status,
            reason="" if value is not None else "factor returned a non-finite value",
            raw_value=raw_value,
        )

    primary_field = factor.primary_field
    if not primary_field:
        raise TypeError(
            f"factor {factor.name!r} returned {type(raw_value).__name__}; "
            "set factor.primary_field or return FactorOutput"
        )

    if is_dataclass(raw_value) and not isinstance(raw_value, type):
        raw_fields = asdict(raw_value)
    elif isinstance(raw_value, Mapping):
        raw_fields = dict(raw_value)
    else:
        raw_fields = vars(raw_value)

    value = _normalize_number(raw_fields.get(primary_field))
    reason = str(raw_fields.get("reason") or "")
    status = FactorStatus.READY
    if value is None:
        status = FactorStatus.INVALID
        reason = reason or f"primary field {primary_field!r} is missing or non-finite"

    excluded_fields = {"symbol", "reason", primary_field}
    fields = _normalize_fields({
        key: item
        for key, item in raw_fields.items()
        if key not in excluded_fields
    })

    return FactorValue(
        symbol=symbol,
        factor_name=factor.name,
        value=value,
        trade_date=trade_date,
        primary_field=primary_field,
        status=status,
        fields=fields,
        reason=reason,
        raw_value=raw_value,
    )


def _normalize_number(value: Any) -> Optional[float]:
    """
    @brief 将因子值规范化为可用的数值。

    @param value (Any)
    """
    if not isinstance(value, Real):
        return None

    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _normalize_fields(values: Mapping[str, Any]) -> Dict[str, FactorFieldValue]:
    """
    @brief 清洗和规范化因子输出字段。

    @param values (Mapping[str, Any])
    """
    fields: Dict[str, FactorFieldValue] = {}

    for key, value in values.items():
        if not isinstance(key, str):
            continue
        if isinstance(value, Enum):
            fields[key] = str(value.value)
        elif value is None or isinstance(value, (str, bool, int)):
            fields[key] = value
        elif isinstance(value, Real):
            number = float(value)
            fields[key] = number if math.isfinite(number) else None

    return fields
