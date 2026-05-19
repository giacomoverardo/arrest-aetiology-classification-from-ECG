import torch
import torch.nn.functional as F
from torch import nn
from typing import List, Dict, Any
import logging

from src.models.classification.base import BaseClassificationModelTorch
from src.models.classification.rese2ECG import RESE2ECG

logger = logging.getLogger(__name__)

class RESE2ECGTabular(RESE2ECG):
    """
    RESE2ECG model that processes both ECG (convolutional) and tabular data for classification tasks.
    """
    def __init__(
        self,
        num_features: int,
        num_classes: int,
        lr: float,
        tabular_columns: List[str],
        tabular_layer_sizes: List[int],
        tabular_activation: str = "relu",
        tabular_dropout_rate: float = 0.1,
        **kwargs: Any,
    ):
        super().__init__(
            num_features=num_features,
            num_classes=num_classes,
            lr=lr,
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
            final_input_size = 768 + tabular_layer_sizes[-1]
        else:
            self.tabular_network = None
            final_input_size = 768

        self.final_classification_net = self._build_tabular_network(
            input_size=final_input_size,
            layer_sizes=[200, 100, num_classes],
            tabular_dropout_rate=0.0
        )

    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        ecg_data: torch.Tensor = x['ecg']
        ecg_output: torch.Tensor = self.compute_embeddings(ecg_data)

        if self.tabular_network is not None:
            tabular_data: torch.Tensor = torch.cat([x[col] for col in self.tabular_columns_processed], dim=1)
            tabular_output: torch.Tensor = self.tabular_network(tabular_data)
            combined_output: torch.Tensor = torch.cat((ecg_output, tabular_output), dim=1)
        else:
            combined_output = ecg_output

        logits: torch.Tensor = self.final_classification_net(combined_output)
        return F.softmax(logits, dim=1)
