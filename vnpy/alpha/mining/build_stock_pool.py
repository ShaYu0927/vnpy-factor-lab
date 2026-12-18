"""Build a current snapshot stock pool from the downloader's daily files."""

import argparse
from datetime import date
import json
from pathlib import Path
import re

import polars as pl


def main() -> None:
    """
    @brief 解析股票池生成参数并扫描本地日线文件。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config_runtime.json")
    parser.add_argument("--names", required=True, help="Downloader symbols.parquet")
    parser.add_argument("--min-bars", type=int, default=60)
    parser.add_argument("--max-price", type=float, default=80)
    parser.add_argument("--apply", action="store_true", help="Update configured symbols")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    raw = Path(config["parquet"]["root"]) / "raw"
    as_of = date.fromisoformat(config["parquet"]["end"][:10])
    names = dict(pl.read_parquet(args.names).select("symbol", "name").iter_rows())
    counts = {key: 0 for key in ("files", "unknown_name", "unsupported_market", "st", "no_latest_bar", "price_above_limit", "insufficient_history", "selected")}
    selected = []
    for path in sorted(raw.glob("*.parquet")):
        counts["files"] += 1
        symbol = path.stem.upper()
        name = names.get(symbol)
        if not name:
            counts["unknown_name"] += 1
            continue
        if not re.fullmatch(r"(?:600|601|603|605)\d{3}\.SH|(?:000|001|002|003|300|301|302)\d{3}\.SZ", symbol):
            counts["unsupported_market"] += 1
            continue
        if "ST" in name.upper():
            counts["st"] += 1
            continue
        frame = pl.read_parquet(path, columns=["date", "close"]).filter(pl.col("date") <= as_of).sort("date")
        if frame.is_empty() or frame[-1, "date"] != as_of or frame[-1, "close"] is None:
            counts["no_latest_bar"] += 1
            continue
        if frame[-1, "close"] > args.max_price:
            counts["price_above_limit"] += 1
            continue
        if frame.height < args.min_bars:
            counts["insufficient_history"] += 1
            continue
        market = "SHSE" if symbol.endswith(".SH") else "SZSE"
        selected.append(f"{market}.{symbol[:6]}")
    counts["selected"] = len(selected)
    if not selected:
        raise ValueError("No stocks selected; refusing to update config")
    if args.apply:
        text = config_path.read_text(encoding="utf-8")
        replacement = json.dumps(",".join(selected), ensure_ascii=False)
        text, count = re.subn(r'("symbols"\s*:\s*)(?:"[^"]*"|null)', lambda m: m.group(1) + replacement, text, count=1)
        if count != 1:
            raise ValueError("Could not locate parquet symbols in config")
        config_path.write_text(text, encoding="utf-8")
    print(json.dumps({"as_of": str(as_of), "counts": counts, "applied": args.apply}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
