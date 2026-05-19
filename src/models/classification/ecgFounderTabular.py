from .ecgFounder import ECGFounderModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any

class ECGFounderTabular(ECGFounderModel):
    """
    ECGFounder Classification Model with additional feedforward network for tabular data.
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
        pretrained: bool = True,
        model_path: str = None,
        **kwargs: Any,
    ):
        super().__init__(
            num_features=num_features,
            num_classes=num_classes,
            lr=lr,
            pretrained=pretrained,
            model_path=model_path,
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
            input_shape_final_layers = self.core_model.dense.in_features + tabular_layer_sizes[-1]

        else:
            self.tabular_network = None
            input_shape_final_layers = self.core_model.dense.in_features
        # self.final_classification_layer = nn.Linear(
        #     in_features=input_shape_final_layers,
        #     out_features=num_classes
        # )
        self.final_classification_net = self._build_tabular_network(
            input_size=input_shape_final_layers,
            layer_sizes=[200,100,num_classes], # use 1 instead of num_classes for binary classification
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

        # logits: torch.Tensor = self.final_classification_layer(combined_output)
        logits: torch.Tensor = self.final_classification_net(combined_output)
        # Return sigmoid between 0 and 1 for binary classification
        # return torch.sigmoid(logits).squeeze(-1)
        # Return log_softmax for multi-class classification
        return F.log_softmax(logits, dim=1)