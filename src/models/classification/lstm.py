from .base import BaseClassificationModelTorch
import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMModel(BaseClassificationModelTorch):
    def __init__(
        self,
        lstm_units: int,
        embedding_dim: int,
        num_layers: int,
        num_classes: int,
        num_features: int,
        activation: str,
        lr: float,
        dropout_rate: float = 0.1,
        **kwargs
    ):
        """
        Initializes the LSTM model.

        Args:
            lstm_units (int): Number of units for each LSTM layer.
            embedding_dim (int): Dimensionality of the embedding layer.
            num_layers (int): Number of LSTM layers.
            num_classes (int): Number of classes.
            num_features (int): Number of input features.
            activation (str): Activation function for the feed-forward layer.
            lr (float): Learning rate.
            dropout_rate (float): Dropout rate for dropout layers. Default is 0.1.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(num_classes=num_classes, lr=lr, **kwargs)
        self.num_layers = num_layers
        self.lstm_units = lstm_units
        self.embedding_dim = embedding_dim
        self.num_features = num_features
        self.activation = activation
        self.dropout_rate = dropout_rate
        self.num_classes = num_classes

        # Layers
        self.embedding = nn.Sequential(
            nn.Conv1d(
                in_channels=num_features, out_channels=embedding_dim, kernel_size=1
            ),
            self.activation_fun(),
            nn.AvgPool1d(kernel_size=16, stride=2),
            nn.Conv1d(
                in_channels=embedding_dim, out_channels=embedding_dim, kernel_size=16
            ),
            self.activation_fun(),
            nn.AvgPool1d(kernel_size=16, stride=2),
            nn.Conv1d(
                in_channels=embedding_dim, out_channels=embedding_dim, kernel_size=16
            ),
            self.activation_fun(),
            nn.AvgPool1d(kernel_size=16, stride=2),
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=lstm_units,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout_rate,
            bidirectional=False,
        )
        self.final_layer = nn.Linear(lstm_units, num_classes)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = x.permute(
            0, 2, 1
        )  # Change the shape to (batch_size, seq_len, num_features)
        x, _ = self.lstm(x)
        # x = self.final_layer(x[:, -1, :])  # Use the last output of the LSTM
        x = self.final_layer(x)
        x = x.permute(
            0, 2, 1
        )  # Change the shape to (batch_size, num_features, seq_len)
        x = self.global_avg_pool(x)
        x = torch.flatten(x, start_dim=1)
        x = F.softmax(x, dim=1)  # Softmax activation for classification
        return x

    def info(self):
        base_info = super().info()
        base_info.update(
            {
                "Model": "LSTM",
                "Num LSTM units": self.lstm_units,
                "Embedding dimension": self.embedding_dim,
                "Num layers": self.num_layers,
                "Num features": self.num_features,
                "Dropout rate": self.dropout_rate,
            }
        )
        return base_info


if __name__ == "__main__":
    pass
