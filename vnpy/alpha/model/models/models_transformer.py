"""Temporal Transformer for one forward-return estimate per stock and signal date."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_template import AlphaModel


class FactorEncoder(nn.Module):
    def __init__(self, features: int, window_size: int, width: int, heads: int, layers: int) -> None:
        super().__init__()
        self.embedding = nn.Linear(features, width)
        self.position = nn.Parameter(torch.randn(1, window_size, width) * 0.02)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, 2 * width, batch_first=True), layers
        )
        self.readout = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Every token is observed by the signal date. Only the last token is scored.
        states = self.encoder(self.embedding(x) + self.position)
        return self.readout(states[:, -1]).squeeze(-1)


class FactorTransformer(AlphaModel):
    def __init__(
        self, window_size: int = 20, width: int = 32, heads: int = 4, layers: int = 1,
        epochs: int = 10, batch_size: int = 256, lr: float = 0.001, seed: int = 42,
    ) -> None:
        sizes = (window_size, width, heads, layers, epochs, batch_size)
        if any(type(n) is not int or n < 1 for n in sizes) or width % heads:
            raise ValueError("positive dimensions required and width must be divisible by heads")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be positive and finite")
        self.window_size, self.width, self.heads, self.layers = window_size, width, heads, layers
        self.epochs, self.batch_size, self.lr, self.seed = epochs, batch_size, lr, seed
        self.network: FactorEncoder | None = None

    def _inputs(self, frame) -> torch.Tensor:
        x = frame.select(self.columns).to_numpy().astype(np.float32)
        return torch.from_numpy(x.reshape(len(x), self.window_size, self.input_size))

    def fit(self, dataset, reweighter=None) -> None:
        if reweighter is not None:
            raise ValueError("factor transformer does not support sample reweighting")
        train = dataset.fetch_learn(Segment.TRAIN)
        valid = dataset.fetch_learn(Segment.VALID)
        self.columns = tuple(dataset.feature_names)
        self.input_size = len(self.columns) // self.window_size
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
                    self.network = deepcopy(net)
                    self.best_epoch, self.valid_mse = epoch, mse

    @torch.no_grad()
    def predict(self, dataset, segment: Segment) -> np.ndarray:
        if self.network is None:
            raise ValueError("fit the transformer before predicting")
        x = self._inputs(dataset.fetch_infer(segment))
        if not len(x):
            return np.empty(0)
        return torch.cat([self.network(batch) for batch in x.split(self.batch_size)]).numpy()

    def training_info(self) -> dict:
        info = dict(super().training_info(), window_size=self.window_size)
        if self.network is not None:
            info.update(input_size=self.input_size, best_epoch=self.best_epoch, valid_mse=self.valid_mse)
        return info
