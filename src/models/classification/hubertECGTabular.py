from .hubertECG import HubertECG
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any
from ...utils.lora import replace_linear_with_lora

class HubertECGTabular(HubertECG):
    """
    HuBERT ECG Classification Model with additional feedforward network for tabular data.
    """
    def __init__(
        self,
        size: str,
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
            size=size,
            num_features=num_features,
            num_classes=num_classes,
            lr=lr,
            **kwargs
        )
        self.tabular_columns = tabular_columns
        self.tabular_columns_processed = [f"{col}_processed" for col in tabular_columns]
        self.tabular_layer_sizes = tabular_layer_sizes
        self.tabular_activation = tabular_activation
        self.tabular_dropout_rate = tabular_dropout_rate

        if self.tabular_columns and len(self.tabular_columns) > 0:
            self.tabular_network = self._build_tabular_network(
                input_size=len(tabular_columns),
                layer_sizes=tabular_layer_sizes,
                tabular_dropout_rate=tabular_dropout_rate
            )
            input_shape_final_layers = self.core_model.config.hidden_size + tabular_layer_sizes[-1]
        else:
            self.tabular_network = None
            input_shape_final_layers = self.core_model.config.hidden_size

        self.final_classification_net = self._build_tabular_network(
            input_size=input_shape_final_layers,
            layer_sizes=[200, 100, num_classes],
            tabular_dropout_rate=0.0,
            add_last_activation=False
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

class HubertECGLoraTabular(HubertECGTabular):
    """
    HuBERT ECG LoRA Classification Model with additional feedforward network for tabular data.
    """
    def __init__(
        self,
        size: str,
        num_features: int,
        num_classes: int,
        lr: float,
        tabular_columns: List[str],
        tabular_layer_sizes: List[int],
        tabular_activation: str = "relu",
        tabular_dropout_rate: float = 0.1,
        # LoRA parameters
        r: int = 4,
        alpha: int = 1,
        dropout: float = 0.1,
        **kwargs: Any,
    ):
        super().__init__(
            size=size,
            num_features=num_features,
            num_classes=num_classes,
            lr=lr,
            tabular_columns=tabular_columns,
            tabular_layer_sizes=tabular_layer_sizes,
            tabular_activation=tabular_activation,
            tabular_dropout_rate=tabular_dropout_rate,
            r=r,
            alpha=alpha,
            dropout=dropout,
            **kwargs
        )
        self.core_model = replace_linear_with_lora(
            self.core_model, r=r, alpha=alpha, dropout=dropout
        )
