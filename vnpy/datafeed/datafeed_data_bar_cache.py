"""Recent bars indexed by symbol and frequency for factor calculations."""
from collections import defaultdict, deque
from itertools import islice

from vnpy.datafeed.datafeed_data_model import BarData


class BarCache:
    def __init__(self, maxlen: int = 1000):
        """
        @brief 创建按股票及频率索引的行情缓存。

        @param maxlen (int)
        """
        self.maxlen = maxlen
        self._bars: dict[tuple[str, str], deque[BarData]] = defaultdict(lambda: deque(maxlen=self.maxlen))

    def update(self, bar: BarData) -> None:
        """
        @brief 更新指定股票和频率的最新行情。

        @param bar (BarData)
        """
        if bar is None or not bar.symbol:
            return
        if not bar.frequency:
            bar.frequency = "60s"
        bars = self._bars[(bar.symbol, bar.frequency)]
        if bars and bars[-1].bob == bar.bob:
            bars[-1] = bar
        else:
            bars.append(bar)

    def get_bars(self, symbol: str, count: int | None = None, frequency: str = "60s") -> list[BarData]:
        """
        @brief 返回指定股票和频率的历史行情。

        @param symbol (str)
        @param count (int | None)
        @param frequency (str)
        """
        bars = self._bars.get((symbol, frequency), ())
        if count is None:
            return list(bars)
        if count <= 0:
            return []
        return list(reversed(list(islice(reversed(bars), count))))

    def get_last_bar(self, symbol: str, frequency: str = "60s") -> BarData | None:
        """
        @brief 返回对应缓存中的最后一条行情。

        @param symbol (str)
        @param frequency (str)
        """
        bars = self._bars.get((symbol, frequency))
        return bars[-1] if bars else None

    def size(self, symbol: str, frequency: str = "60s") -> int:
        """
        @brief 返回指定股票和频率的缓存条数。

        @param symbol (str)
        @param frequency (str)
        """
        return len(self._bars.get((symbol, frequency), ()))

    def keys(self) -> list[tuple[str, str]]:
        """
        @brief 返回当前缓存覆盖的股票与频率键。
        """
        return list(self._bars)

    def symbols(self) -> list[str]:
        """
        @brief 返回当前缓存涉及的股票代码。
        """
        return list({symbol for symbol, _ in self._bars})

    def clear_symbol(self, symbol: str, frequency: str | None = None) -> None:
        """
        @brief 清空指定股票在各频率下的缓存。

        @param symbol (str)
        @param frequency (str | None)
        """
        if frequency is not None:
            self._bars.pop((symbol, frequency), None)
        else:
            for key in [key for key in self._bars if key[0] == symbol]:
                del self._bars[key]

    def clear_all(self) -> None:
        """
        @brief 清空全部行情缓存。
        """
        self._bars.clear()
