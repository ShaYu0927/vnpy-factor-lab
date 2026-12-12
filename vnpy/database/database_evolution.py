"""
@brief 通过有界写入队列将 GP 研究数据归档到 DuckDB。
"""

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4


_SCHEMA_LOCK = Lock()
_SCHEMA = """
CREATE TABLE IF NOT EXISTS evolution_runs (
    run_id VARCHAR PRIMARY KEY, snapshot_id VARCHAR, started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ, status VARCHAR, time_split JSON, error VARCHAR
);
CREATE TABLE IF NOT EXISTS evolution_generations (
    run_id VARCHAR, event_index INTEGER, generation INTEGER, summary JSON, candidates JSON
);
CREATE TABLE IF NOT EXISTS evolution_scores (
    run_id VARCHAR, evaluation_id VARCHAR, fingerprint VARCHAR, formula VARCHAR, segment VARCHAR,
    score DOUBLE, rank_ic DOUBLE, coverage DOUBLE, ic_days INTEGER, outcome VARCHAR, diagnostics JSON
);
CREATE TABLE IF NOT EXISTS evolution_factor_values (
    run_id VARCHAR, evaluation_id VARCHAR, datetime TIMESTAMPTZ, vt_symbol VARCHAR, factor_value DOUBLE
);
CREATE TABLE IF NOT EXISTS evolution_market_snapshots (snapshot_id VARCHAR PRIMARY KEY);
CREATE TABLE IF NOT EXISTS evolution_snapshot_bars (
    snapshot_id VARCHAR, datetime TIMESTAMPTZ, vt_symbol VARCHAR,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, amount DOUBLE
);
CREATE VIEW IF NOT EXISTS evolution_bars AS
    SELECT runs.run_id, bars.* FROM evolution_runs AS runs
    JOIN evolution_snapshot_bars AS bars USING (snapshot_id);
"""


class EvolutionArchive:
    """
    @brief 按运行编号记录行情、演化历史、评分和因子值。

    每次运行使用一个持有独立连接的写线程。队列积压达到上限时等待旧批次完成。
    """

    def __init__(self, path: Path, snapshot_id: str | None, time_split: dict, bars) -> None:
        """
        @brief 初始化归档并记录这次运行使用的行情和时间切分。

        @param path DuckDB 数据库路径。
        @param snapshot_id 行情缓存快照编号。
        @param time_split 训练和留出日期范围。
        @param bars 计算使用的 Polars 行情表。
        @return None。
        """
        self.run_id = uuid4().hex
        self.path = path
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evolution-db")
        self._pending = deque()
        self._submit_lock = Lock()
        self._closed = False
        self._connection = None
        try:
            self._executor.submit(self._start, snapshot_id, time_split, bars).result()
        except BaseException:
            self._executor.submit(self._close_connection).result()
            self._executor.shutdown()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            with self._submit_lock:
                self._closed = True
                finished = self._executor.submit(self._finish, exc)
            finished.result()
        finally:
            self._executor.shutdown()

    def _start(self, snapshot_id, time_split, bars) -> None:
        import duckdb

        self.path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_id = snapshot_id or self.run_id
        with _SCHEMA_LOCK:
            self._connection = duckdb.connect(str(self.path))
            self._connection.execute(_SCHEMA)
            self._register_run(snapshot_id, time_split, bars)

    def _register_run(self, snapshot_id, time_split, bars) -> None:
        with self._transaction():
            self._connection.execute(
                "INSERT INTO evolution_runs VALUES (?, ?, current_timestamp, NULL, 'running', ?, NULL)",
                [self.run_id, snapshot_id, json.dumps(time_split, default=str)],
            )
            stored = self._connection.execute(
                "SELECT 1 FROM evolution_market_snapshots WHERE snapshot_id = ?", [snapshot_id],
            ).fetchone()
            if stored:
                return
            columns = ["datetime", "vt_symbol", "open", "high", "low", "close", "volume"]
            if "amount" in bars.columns:
                columns.append("amount")
            amount = "amount" if "amount" in columns else "NULL"
            self._insert_frame(
                bars.select(columns),
                f"INSERT INTO evolution_snapshot_bars SELECT ?, datetime, vt_symbol, open, high, low, close, volume, {amount} FROM batch",
                [snapshot_id],
            )
            self._connection.execute("INSERT INTO evolution_market_snapshots VALUES (?)", [snapshot_id])

    @contextmanager
    def _transaction(self):
        self._connection.execute("BEGIN")
        try:
            yield
        except BaseException:
            self._connection.execute("ROLLBACK")
            raise
        else:
            self._connection.execute("COMMIT")

    def _insert_frame(self, frame, sql, parameters) -> None:
        self._connection.register("batch", frame.to_arrow())
        try:
            self._connection.execute(sql, parameters)
        finally:
            self._connection.unregister("batch")

    def _submit(self, operation, *args) -> None:
        with self._submit_lock:
            if self._closed:
                raise RuntimeError("evolution archive is closed")
            if len(self._pending) >= 2:
                self._pending[0].result()
                self._pending.popleft()
            self._pending.append(self._executor.submit(operation, *args))

    def record_score(self, fingerprint: str, formula: str, segment: str, fitness: dict, values) -> None:
        """
        @brief 排队保存一次评分及本次计算产生的因子值。
        """
        self._submit(self._write_score, fingerprint, formula, segment, fitness, values)

    def _write_score(self, fingerprint, formula, segment, fitness, values) -> None:
        evaluation_id = uuid4().hex
        with self._transaction():
            self._connection.execute(
                "INSERT INTO evolution_scores VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [self.run_id, evaluation_id, fingerprint, formula, segment,
                 fitness["score"], fitness["rank_ic"], fitness["coverage"], fitness["ic_days"],
                 fitness["outcome"], json.dumps(fitness, default=str)],
            )
            if values is not None:
                self._insert_frame(
                    values,
                    "INSERT INTO evolution_factor_values SELECT ?, ?, datetime, vt_symbol, fitness FROM batch",
                    [self.run_id, evaluation_id],
                )

    def record_generation(self, event_index: int, summary: dict, candidates: list[dict]) -> None:
        """
        @brief 排队保存一代的摘要、LLM 意见和新出现的候选。
        """
        self._submit(
            self._write_generation, event_index, summary.get("generation", event_index),
            json.dumps(summary, default=str), json.dumps(candidates, default=str),
        )

    def _write_generation(self, event_index, generation, summary, candidates) -> None:
        self._connection.execute(
            "INSERT INTO evolution_generations VALUES (?, ?, ?, ?, ?)",
            [self.run_id, event_index, generation, summary, candidates],
        )

    def _finish(self, error) -> None:
        write_error = next((future.exception() for future in self._pending if future.exception() is not None), None)
        failure = error if error is not None else write_error
        try:
            self._connection.execute(
                "UPDATE evolution_runs SET status = ?, error = ?, finished_at = current_timestamp WHERE run_id = ?",
                ["failed" if failure is not None else "complete", str(failure) if failure is not None else None, self.run_id],
            )
        finally:
            self._close_connection()
        if write_error is not None and error is None:
            raise write_error

    def _close_connection(self) -> None:
        if self._connection is not None:
            self._connection.close()
