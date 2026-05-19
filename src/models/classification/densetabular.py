import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any

from .base import BaseClassificationModelTorch

class DenseTabular(BaseClassificationModelTorch):
    """
    Fully connected (MLP) model for tabular data classification.
    """
    def __init__(
        self,
        num_features: int,
        num_classes: int,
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
            num_features=num_features,
            num_classes=num_classes,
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

        self.tabular_network = self._build_tabular_network(
            input_size=len(tabular_columns),
            layer_sizes=tabular_layer_sizes,
            tabular_dropout_rate=tabular_dropout_rate
        )
        self.final_classification_layer = nn.Linear(
            in_features=tabular_layer_sizes[-1],
            out_features=num_classes
        )

    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        tabular_data: torch.Tensor = torch.cat([x[col] for col in self.tabular_columns_processed], dim=1)
        tabular_feat = self.tabular_network(tabular_data)
        logits = self.final_classification_layer(tabular_feat)
        return F.softmax(logits, dim=1)

    def info(self):
        base_info = super().info()
        base_info.update(
            {
                "Model": "DenseTabular",
                "Tabular columns": self.tabular_columns,
                "Tabular layer sizes": self.tabular_layer_sizes,
                "Tabular activation": self.tabular_activation,
                "Tabular dropout rate": self.tabular_dropout_rate,
            }
        )
        return base_info
