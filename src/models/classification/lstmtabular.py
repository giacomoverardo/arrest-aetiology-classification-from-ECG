import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any

from .lstm import LSTMModel

class LSTMWithTabularInput(LSTMModel):
    """
    LSTM model that processes both sequential (ECG) and tabular data for classification tasks.
    """
    def __init__(
        self,
        lstm_units: int,
        embedding_dim: int,
        num_layers: int,
        num_classes: int,
        num_features: int,
        activation: str,
        lr: float,
        tabular_columns: List[str],
        tabular_layer_sizes: List[int],
        tabular_activation: str = "relu",
        tabular_dropout_rate: float = 0.1,
        dropout_rate: float = 0.1,
        **kwargs: Any,
    ):
        super().__init__(
            lstm_units=lstm_units,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            num_classes=num_classes,
            num_features=num_features,
            activation=activation,
            lr=lr,
            dropout_rate=dropout_rate,
            **kwargs
        )
        self.tabular_columns = tabular_columns
        self.tabular_columns_processed = [f"{col}_processed" for col in tabular_columns]
        self.tabular_activation = tabular_activation
        self.tabular_dropout_rate = tabular_dropout_rate
        self.tabular_layer_sizes = tabular_layer_sizes

        if self.tabular_columns and len(self.tabular_columns) > 0:
            self.tabular_network = self._build_tabular_network(
                input_size=len(tabular_columns),
                layer_sizes=tabular_layer_sizes,
                tabular_dropout_rate=tabular_dropout_rate
            )
            final_input_size = self.lstm_units + tabular_layer_sizes[-1]
        else:
            self.tabular_network = None
            final_input_size = self.lstm_units

        self.final_classification_net = self._build_tabular_network(
            input_size=final_input_size,
            layer_sizes=[200, 100, num_classes],
            tabular_dropout_rate=0.0,
            add_last_activation=False
        )

    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: Dictionary with keys 'ecg' (ECG tensor) and tabular column names.
        Returns:
            torch.Tensor: Softmax probabilities for each class.
        """
        ecg_data: torch.Tensor = x['ecg']
        # Process ECG data through embedding and LSTM
        ecg_emb = self.embedding(ecg_data)
        ecg_emb = ecg_emb.permute(0, 2, 1)
        lstm_out, _ = self.lstm(ecg_emb)
        # Use last output of LSTM for each batch
        ecg_feat = lstm_out[:, -1, :]  # shape: (batch, lstm_units)

        if self.tabular_network is not None:
            tabular_data: torch.Tensor = torch.cat([x[col] for col in self.tabular_columns_processed], dim=1)
            tabular_feat = self.tabular_network(tabular_data)
            combined = torch.cat((ecg_feat, tabular_feat), dim=1)
        else:
            combined = ecg_feat

        logits = self.final_classification_net(combined)
        return F.softmax(logits, dim=1)

    def info(self):
        base_info = super().info()
        base_info.update(
            {
                "Model": "LSTMWithTabularInput",
                "Tabular columns": self.tabular_columns,
                "Tabular layer sizes": self.tabular_layer_sizes,
                "Tabular activation": self.tabular_activation,
                "Tabular dropout rate": self.tabular_dropout_rate,
            }
        )
        return base_info

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Example usage
    model = LSTMWithTabularInput(
        lstm_units=64,
        embedding_dim=128,
        num_layers=2,
        num_classes=10,
        num_features=12,
        activation='relu',
        lr=0.001,
        tabular_columns=['age', 'gender', 'bmi'],
        tabular_layer_sizes=[32, 16],
    )