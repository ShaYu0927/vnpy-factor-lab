from __future__ import annotations

import atexit
import logging
import os
import queue
import sys
import threading
import unicodedata
from datetime import datetime
from itertools import islice
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path


class ConsoleFormatter(logging.Formatter):
    """Aligned console records; ANSI colours are enabled only when requested."""

    COLORS = {logging.DEBUG: "36", logging.INFO: "32", logging.WARNING: "33",
              logging.ERROR: "31", logging.CRITICAL: "35"}

    def __init__(self, *, color: bool = False) -> None:
        """
        @brief 初始化终端日志的颜色和前缀选项。

        @param color (bool)
        """
        super().__init__(datefmt="%H:%M:%S")
        self.color = color

    def format(self, record: logging.LogRecord) -> str:
        """
        @brief 格式化日志级别、正文和异常信息。

        @param record (logging.LogRecord)
        """
        component = record.name.removeprefix(f"{_APP_LOGGER_NAME}.")
        component += " " * max(0, 22 - _display_width(component))
        prefix = (f"{self.formatTime(record, self.datefmt)}.{int(record.msecs):03d} | "
                  f"{record.levelname:<8} | {component} | ")
        # The base formatter retains exception and stack details without altering
        # the record shared with the file handler.
        message = super().format(record)
        continuation = " " * _display_width(prefix)
        message = message.replace("\n", "\n" + continuation)
        if self.color and record.levelno in self.COLORS:
            return f"\x1b[{self.COLORS[record.levelno]}m{prefix}\x1b[0m{message}"
        return prefix + message


def _cell(value) -> str:
    """
    @brief 将值格式化为适合日志表格的单元格文本。

    @param value (object)
    """
    if value is None:
        return "null"
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    text = str(value)
    if text.isprintable():
        return text
    # Keep cells on one physical line, including embedded ANSI/control codes.
    return "".join(
        {"\n": r"\n", "\r": r"\r", "\t": r"\t"}.get(char, f"\\x{ord(char):02x}")
        if unicodedata.category(char) == "Cc" else char
        for char in text
    )


def _display_width(value: str) -> int:
    """
    @brief 计算字符串在终端中的显示宽度。

    @param value (str)
    """
    return sum(0 if unicodedata.combining(char) else
               2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1
               for char in value)


def _table_pages(frame, *, title: str, max_rows: int | None, page_size: int):
    """
    @brief Render bounded pages without changing global Polars display settings.

    @param frame (pl.DataFrame)
    @param title (str)
    @param max_rows (int | None)
    @param page_size (int)
    """
    if max_rows is not None and (isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 0):
        raise ValueError("max_rows must be a nonnegative integer or None")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    shown = frame.height if max_rows is None else min(frame.height, max_rows)
    yield f"{title}\nrows={frame.height:,} | columns={frame.width} | showing={shown:,}"
    if not shown:
        yield "(no rows to display)"
        return
    headers = [_cell(name) for name in frame.columns]
    rows = iter(frame.iter_rows())
    offset = 0
    while offset < shown:
        values = list(islice(rows, min(page_size, shown - offset)))
        cells = [[_cell(value) for value in row] for row in values]
        widths = [max(_display_width(header), *(_display_width(row[index]) for row in cells))
                  for index, header in enumerate(headers)]

        def line(row, widths=widths):
            """
            @brief 按对齐后的列宽拼出一行表格文本。

            @param row (Sequence[str])
            @param widths (Sequence[int])
            """
            return "| " + " | ".join(
                value + " " * (width - _display_width(value))
                for value, width in zip(row, widths, strict=True)
            ) + " |"

        border = "+-" + "-+-".join("-" * width for width in widths) + "-+"
        yield "\n".join([
            f"rows {offset + 1:,}-{offset + len(cells):,} / {frame.height:,}",
            border, line(headers), border, *(line(row) for row in cells), border,
        ])
        offset += len(cells)
    if shown < frame.height:
        yield f"... {frame.height - shown:,} rows omitted; use max_rows=None to print all rows."


def log_table(frame, *, title: str = "Table", logger: logging.Logger | None = None,
              max_rows: int | None = 5, page_size: int = 100, level: int = logging.INFO) -> None:
    """
    @brief Log a DataFrame preview, or all rows when max_rows=None.

    @param frame (pl.DataFrame)
    @param title (str)
    @param logger (logging.Logger | None)
    @param max_rows (int | None)
    @param page_size (int)
    @param level (int)
    """
    target = logger if logger is not None else get_logger()
    if target.isEnabledFor(level):
        for page in _table_pages(frame, title=title, max_rows=max_rows, page_size=page_size):
            target.log(level, "%s", page)


def print_table(frame, *, title: str = "Table", max_rows: int | None = None,
                page_size: int = 100, stream=None) -> int:
    """
    @brief Write readable pages directly; full tables do not fill the log queue.

    @param frame (pl.DataFrame)
    @param title (str)
    @param max_rows (int | None)
    @param page_size (int)
    @param stream (TextIO | None)
    """
    destination = stream if stream is not None else sys.stdout
    for page in _table_pages(frame, title=title, max_rows=max_rows, page_size=page_size):
        destination.write(page + "\n")
    destination.flush()
    return frame.height if max_rows is None else min(frame.height, max_rows)


def print_market_table(engine, *, output_path: str | Path | None = None,
                       max_rows: int | None = None, page_size: int = 100) -> int:
    """
    @brief Print the global market snapshot, or export every row as TSV.

    @param engine (ModuleEngine)
    @param output_path (str | Path | None)
    @param max_rows (int | None)
    @param page_size (int)
    """
    # Local import keeps general logging independent of market module startup.
    from vnpy.datafeed.datafeed_data_market_module import print_market_table as print_snapshot
    return print_snapshot(engine, output_path=output_path, max_rows=max_rows, page_size=page_size)


class DateSizeRotatingFileHandler(RotatingFileHandler):
    """
    File handler that supports:
    1. Daily log filename, for example: quant_20260516.log
    2. File size rotation, for example: quant_20260516.log.1
    """

    def __init__(self, log_dir: str, app_name: str, max_bytes: int = 10 * 1024 * 1024, backup_count: int = 10, encoding: str = "utf-8",):
        """
        @brief 配置日志目录、轮转限制和归档保留数量。

        @param log_dir (str)
        @param app_name (str)
        @param max_bytes (int)
        @param backup_count (int)
        @param encoding (str)
        """
        self.log_dir = Path(log_dir)
        self.app_name = app_name
        self.current_date = self._today()

        filename = self._build_filename()

        super().__init__(
            filename=filename,
            mode="a",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding=encoding,
        )

    def _today(self) -> str:
        """
        @brief 返回当前日志文件使用的日期。
        """
        return datetime.now().strftime("%Y%m%d")

    def _build_filename(self) -> str:
        """
        @brief 按日期和轮转序号生成日志路径。
        """
        self.log_dir.mkdir(parents=True, exist_ok=True)
        return str(self.log_dir / f"{self.app_name}_{self.current_date}.log")

    def shouldRollover(self, record: logging.LogRecord) -> int:
        """
        @brief Rollover when date changes or file size exceeds maxBytes.

        @param record (logging.LogRecord)
        """

        if self._today() != self.current_date:
            return 1

        return super().shouldRollover(record)

    def doRollover(self) -> None:
        """
        @brief If date changes, switch to a new dated log file.
        Otherwise, use normal size-based rollover.
        """

        new_date = self._today()

        if new_date != self.current_date:
            if self.stream:
                self.stream.close()
                self.stream = None

            self.current_date = new_date
            self.baseFilename = os.path.abspath(self._build_filename())

            if not self.delay:
                self.stream = self._open()

            return

        super().doRollover()

_APP_LOGGER_NAME = "quant"
_LOGGER_INITIALIZED = False
_LOGGER_LOCK = threading.RLock()
_QUEUE_LISTENER: QueueListener | None = None
_OUTPUT_HANDLERS: list[logging.Handler] = []


def init_global_logger(app_name: str = "quant", log_dir: str = "logs", level: int = logging.INFO, max_bytes: int = 10 * 1024 * 1024, backup_count: int = 10, enable_console: bool = True, enable_file: bool = True, color: bool | None = None,) -> logging.Logger:
    """
    @brief Initialize global logger.

    This function should be called once in vnpy_main.py.
    Other modules should only call get_logger().

    @param app_name (str)
    @param log_dir (str)
    @param level (int)
    @param max_bytes (int)
    @param backup_count (int)
    @param enable_console (bool)
    @param enable_file (bool)
    @param color (bool | None)
    """

    global _APP_LOGGER_NAME
    global _LOGGER_INITIALIZED
    global _QUEUE_LISTENER
    global _OUTPUT_HANDLERS

    with _LOGGER_LOCK:
        if _LOGGER_INITIALIZED:
            return logging.getLogger(_APP_LOGGER_NAME)

        _APP_LOGGER_NAME = app_name

        logger = logging.getLogger(app_name)
        logger.setLevel(level)
        logger.propagate = False
        logger.handlers.clear()

        log_queue: queue.Queue = queue.Queue(-1)

        queue_handler = QueueHandler(log_queue)
        queue_handler.setLevel(level)
        logger.addHandler(queue_handler)

        file_formatter = logging.Formatter(
            fmt=(
                "%(asctime)s.%(msecs)03d | "
                "%(levelname)-8s | "
                "%(threadName)s | "
                "%(name)s | "
                "%(filename)s:%(lineno)d | "
                "%(message)s"
            ),
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_formatter = ConsoleFormatter(color=(
            bool(getattr(sys.stdout, "isatty", lambda: False)())
            and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        ) if color is None else color)

        handlers: list[logging.Handler] = []

        if enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(level)
            console_handler.setFormatter(console_formatter)
            handlers.append(console_handler)

        if enable_file:
            file_handler = DateSizeRotatingFileHandler(
                log_dir=log_dir,
                app_name=app_name,
                max_bytes=max_bytes,
                backup_count=backup_count,
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(file_formatter)
            handlers.append(file_handler)

        _QUEUE_LISTENER = QueueListener(log_queue, *handlers, respect_handler_level=True,)
        _QUEUE_LISTENER.start()
        _OUTPUT_HANDLERS = handlers

        _LOGGER_INITIALIZED = True

        atexit.register(shutdown_global_logger)

        return logger

def get_logger(name: str | None = None) -> logging.Logger:
    """
    @brief Get logger by module name.

    Example:
        logger = get_logger("risk.engine")
        logger.info("risk engine started")

    @param name (str | None)
    """

    if not _LOGGER_INITIALIZED:
        init_global_logger()

    if not name:
        return logging.getLogger(_APP_LOGGER_NAME)

    if name == _APP_LOGGER_NAME or name.startswith(f"{_APP_LOGGER_NAME}."):
        return logging.getLogger(name)

    return logging.getLogger(f"{_APP_LOGGER_NAME}.{name}")

def shutdown_global_logger() -> None:
    """
    @brief Stop queue listener and flush remaining logs.
    """

    global _QUEUE_LISTENER
    global _LOGGER_INITIALIZED
    global _OUTPUT_HANDLERS

    with _LOGGER_LOCK:
        if _QUEUE_LISTENER:
            _QUEUE_LISTENER.stop()
            _QUEUE_LISTENER = None
        logger = logging.getLogger(_APP_LOGGER_NAME)
        for handler in logger.handlers[:]:
            if isinstance(handler, QueueHandler):
                logger.removeHandler(handler)
                handler.close()
        handlers = _OUTPUT_HANDLERS
        _OUTPUT_HANDLERS = []
        _LOGGER_INITIALIZED = False
        for handler in handlers:
            try:
                # IDEs and test runners may close captured stdout before atexit.
                stream = getattr(handler, "stream", None)
                if stream is not None and not getattr(stream, "closed", False):
                    handler.flush()
            finally:
                handler.close()

def debug(message: str, *args, **kwargs) -> None:
    """
    @brief 以 DEBUG 级别记录日志。

    @param message (str)
    @param args (Any) 可变位置参数。
    @param kwargs (Any) 可变关键字参数。
    """
    get_logger().debug(message, *args, **kwargs)

def info(message: str, *args, **kwargs) -> None:
    """
    @brief 以 INFO 级别记录日志。

    @param message (str)
    @param args (Any) 可变位置参数。
    @param kwargs (Any) 可变关键字参数。
    """
    get_logger().info(message, *args, **kwargs)

def warning(message: str, *args, **kwargs) -> None:
    """
    @brief 以 WARNING 级别记录日志。

    @param message (str)
    @param args (Any) 可变位置参数。
    @param kwargs (Any) 可变关键字参数。
    """
    get_logger().warning(message, *args, **kwargs)

def error(message: str, *args, **kwargs) -> None:
    """
    @brief 以 ERROR 级别记录日志。

    @param message (str)
    @param args (Any) 可变位置参数。
    @param kwargs (Any) 可变关键字参数。
    """
    get_logger().error(message, *args, **kwargs)

def exception(message: str, *args, **kwargs) -> None:
    """
    @brief 记录错误日志及当前异常栈。

    @param message (str)
    @param args (Any) 可变位置参数。
    @param kwargs (Any) 可变关键字参数。
    """
    get_logger().exception(message, *args, **kwargs)
