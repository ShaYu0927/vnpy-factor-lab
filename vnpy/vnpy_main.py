"""Start the configured application and initialize its logging."""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vnpy.app.app_env import env
from vnpy.app.app_runtime import ApplicationRuntime
from vnpy.common.common_logger import init_global_logger, shutdown_global_logger
from vnpy.config.config_runtime_config import DEFAULT_RUNTIME_CONFIG, load_runtime_config


def main(config_path: str | Path = DEFAULT_RUNTIME_CONFIG) -> None:
    """
    @brief 解析命令行参数、加载配置并启动应用运行时。

    @param config_path (str | Path)
    """
    init_global_logger(
        app_name="quant",
        log_dir="logs",
        level=20,
        max_bytes=20 * 1024 * 1024,
        backup_count=20,
        enable_console=True,
        enable_file=True,
    )
    try:
        config = load_runtime_config(config_path)
        with env.activate(config), ApplicationRuntime() as application:
            application.run(env.config)
    finally:
        shutdown_global_logger()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_RUNTIME_CONFIG))
    main(parser.parse_args().config)
