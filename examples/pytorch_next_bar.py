"""Train a small Transformer on synthetic daily return and volume changes."""

import torch
from torch import Tensor, nn


def make_windows(lookback: int) -> tuple[Tensor, Tensor]:
    """
    @brief 生成合成量价序列并整理成输入窗口与次日收益标签。

    @param lookback (int) 每个输入窗口包含的交易日数。
    """
    generator = torch.Generator().manual_seed(42)
    volume_change = torch.randn(320, generator=generator)
    close_return = 0.15 * torch.randn(320, generator=generator)
    # Changes are in percentage points. Today's return uses earlier volume changes.
    close_return[3:] += 0.8 * volume_change[2:-1] - 0.45 * volume_change[:-3]

    series = torch.stack((close_return, volume_change), dim=1)
    # unfold appends the window dimension, so move it before the feature dimension.
    history = series[:-1].unfold(0, lookback, 1).transpose(1, 2)
    targets = close_return[lookback:]
    return history, targets


class NextBarTransformer(nn.Module):
    def __init__(self, lookback: int) -> None:
        """
        @brief 创建练习用的因子投影、位置参数、编码器和预测层。

        @param lookback (int) 每个输入窗口包含的交易日数。
        """
        super().__init__()
        hidden_size = 16
        self.projection = nn.Linear(2, hidden_size)
        self.position = nn.Parameter(0.02 * torch.randn(1, lookback, hidden_size))
        self.encoder = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=2, dim_feedforward=32, dropout=0.0, batch_first=True
        )
        self.readout = nn.Linear(hidden_size, 1)

    def forward(self, history: Tensor) -> Tensor:
        """
        @brief 读取编码后最后一天的表示并输出次日收益预测。

        @param history (Tensor) 形状为 [样本数, 历史天数, 量价特征数] 的历史窗口。
        """
        embedded = self.projection(history) + self.position
        # Every position in this window is known before the single target date.
        encoded = self.encoder(embedded)
        return self.readout(encoded[:, -1]).squeeze(-1)


def main() -> None:
    """
    @brief 运行合成数据上的 PyTorch 训练及留出段评价。
    """
    torch.manual_seed(42)
    torch.set_num_threads(1)
    lookback = 12
    history, targets = make_windows(lookback)
    split = int(len(targets) * 0.8)
    train_x, test_x = history[:split], history[split:]
    train_y, test_y = targets[:split], targets[split:]

    model = NextBarTransformer(lookback)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    print(f"Training input: {tuple(train_x.shape)}, target: {tuple(train_y.shape)}")

    model.train()
    for step in range(1, 61):
        optimizer.zero_grad()
        prediction = model(train_x)
        loss = criterion(prediction, train_y)
        loss.backward()
        optimizer.step()
        if step in (1, 20, 40, 60):
            print(f"Step {step:2d} | train MSE: {loss.item():.4f}")

    model.eval()
    with torch.inference_mode():
        prediction = model(test_x)
        mae = (prediction - test_y).abs().mean()
        zero_return_mae = test_y.abs().mean()
    print(f"Test MAE: {mae.item():.4f} percentage points")
    print(f"Unchanged-price baseline MAE: {zero_return_mae.item():.4f} percentage points")
    print(f"First test return: predicted {prediction[0].item():+.2f}%, actual {test_y[0].item():+.2f}%")


if __name__ == "__main__":
    main()
