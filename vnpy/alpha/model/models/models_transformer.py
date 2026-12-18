"""
@brief 使用多因子时序 Transformer 预测每只股票在每个信号日对应的未来收益率。
"""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_template import AlphaModel


class FactorEncoder(nn.Module):
    """
    @brief 将单只股票截至信号日的因子窗口映射为一个收益率预测值。
    """

    def __init__(self, features: int, window_size: int, width: int, heads: int, layers: int) -> None:
        """
        @brief 创建因子投影、可训练的位置参数、Transformer 编码器和输出层。

        @param features (int) 每个交易日的因子数。
        @param window_size (int) 每个样本包含的交易日数。
        @param width (int) 投影后每个交易日的表示维度。
        @param heads (int) 每层的注意力头数，必须能整除 width。
        @param layers (int) Transformer 编码器的层数。
        """
        super().__init__()
        self.embedding = nn.Linear(features, width)
        self.position = nn.Parameter(torch.randn(1, window_size, width) * 0.02)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, 2 * width, batch_first=True), layers
        )
        self.readout = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        @brief 对窗口中的交易日进行编码，用最后一天的表示预测收益率。

        @param x (torch.Tensor) 因子窗口，形状为 [样本数, 交易日数, 因子数]，时间从旧到新排列。
        @return 每个样本的预测收益率，形状为 [样本数]。
        """
        # 窗口中的因子在信号日都已可见，注意力可以使用整段历史。
        states = self.encoder(self.embedding(x) + self.position)
        # 取每个样本的最后一天，并去掉输出末尾长度为 1 的维度。
        return self.readout(states[:, -1]).squeeze(-1)


class FactorTransformer(AlphaModel):
    """
    @brief 将 PyTorch 网络接入项目的因子模型接口，统一处理训练、验证和预测。
    """

    def __init__(
        self, window_size: int = 20, width: int = 32, heads: int = 4, layers: int = 1,
        epochs: int = 10, batch_size: int = 256, lr: float = 0.001, seed: int = 42,
    ) -> None:
        """
        @brief 保存并检查网络结构和训练参数，网络在拟合时按实际因子数创建。

        @param window_size (int) 每个样本包含的交易日数。
        @param width (int) 每天的因子投影后的维度。
        @param heads (int) 每层的注意力头数。
        @param layers (int) Transformer 编码器的层数。
        @param epochs (int) 完整遍历训练集的次数。
        @param batch_size (int) 每批最多包含的样本数。
        @param lr (float) AdamW 的学习率。
        @param seed (int) 用于网络初始化和训练随机操作的种子。
        """
        sizes = (window_size, width, heads, layers, epochs, batch_size)
        if any(type(n) is not int or n < 1 for n in sizes) or width % heads:
            raise ValueError("positive dimensions required and width must be divisible by heads")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be positive and finite")
        self.window_size, self.width, self.heads, self.layers = window_size, width, heads, layers
        self.epochs, self.batch_size, self.lr, self.seed = epochs, batch_size, lr, seed
        self.network: FactorEncoder | None = None

    def _inputs(self, frame) -> torch.Tensor:
        """
        @brief 将每行平铺的因子值按拟合时的列顺序还原为时序窗口。

        @param frame (pl.DataFrame) 每行包含一个样本的全部滞后因子列。
        @return float32 张量，形状为 [样本数, 交易日数, 因子数]。
        """
        x = frame.select(self.columns).to_numpy().astype(np.float32)
        return torch.from_numpy(x.reshape(len(x), self.window_size, self.input_size))

    def fit(self, dataset, reweighter=None) -> None:
        """
        @brief 用训练集更新权重，保留验证集均方误差最低的网络副本。

        @param dataset (FrameDataset) 提供训练集和验证集的因子窗口及实际收益率标签。
        @param reweighter (None) 样本权重参数，此模型要求为 None。
        """
        if reweighter is not None:
            raise ValueError("factor transformer does not support sample reweighting")
        train = dataset.fetch_learn(Segment.TRAIN)
        valid = dataset.fetch_learn(Segment.VALID)
        self.columns = tuple(dataset.feature_names)
        self.input_size = len(self.columns) // self.window_size
        # 确保各天的因子顺序一致，并且列按最早一天到信号日排列。
        names = [name.removeprefix("lag0_") for name in self.columns if name.startswith("lag0_")]
        expected = tuple(f"lag{i}_{name}" for i in reversed(range(self.window_size)) for name in names)
        if not names or self.columns != expected:
            raise ValueError("use factor_windows with matching window_size and ordered features")
        if train.is_empty() or valid.is_empty():
            raise ValueError("training and validation windows are required")
        x, vx = self._inputs(train), self._inputs(valid)
        y = torch.tensor(train["label"].to_numpy(), dtype=torch.float32)
        vy = torch.tensor(valid["label"].to_numpy(), dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            net = FactorEncoder(self.input_size, self.window_size, self.width, self.heads, self.layers)
            optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr)
            loss = nn.MSELoss()
            self.valid_mse = float("inf")
            for epoch in range(1, self.epochs + 1):
                net.train()
                # 打乱整行样本的顺序，窗口内的交易日仍按时间排列。
                for batch in torch.randperm(len(x)).split(self.batch_size):
                    optimizer.zero_grad()
                    loss(net(x[batch]), y[batch]).backward()
                    optimizer.step()
                net.eval()
                with torch.no_grad():
                    mse = loss(torch.cat([net(b) for b in vx.split(self.batch_size)]), vy).item()
                if not np.isfinite(mse):
                    raise ValueError("non-finite validation loss")
                if mse < self.valid_mse:
                    # 保留本轮权重的副本，后续训练可以继续更新 net。
                    self.network = deepcopy(net)
                    self.best_epoch, self.valid_mse = epoch, mse

    @torch.no_grad()
    def predict(self, dataset, segment: Segment) -> np.ndarray:
        """
        @brief 用验证误差最低的网络对指定数据段分批预测。

        @param dataset (FrameDataset) 提供推理所需的因子窗口。
        @param segment (Segment) 要预测的数据段。
        @return 按样本原始行序排列的一维收益率预测数组。
        """
        if self.network is None:
            raise ValueError("fit the transformer before predicting")
        x = self._inputs(dataset.fetch_infer(segment))
        if not len(x):
            return np.empty(0)
        return torch.cat([self.network(batch) for batch in x.split(self.batch_size)]).numpy()

    def training_info(self) -> dict:
        """
        @brief 汇总模型配置和训练过程中选出的最佳轮次。

        @return 模型类名和窗口长度，拟合后还包含因子数、最佳轮次及验证均方误差。
        """
        info = dict(super().training_info(), window_size=self.window_size)
        if self.network is not None:
            info.update(input_size=self.input_size, best_epoch=self.best_epoch, valid_mse=self.valid_mse)
        return info
