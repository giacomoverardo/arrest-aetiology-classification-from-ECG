import torch
import torch.nn.functional as F
from torch import nn
from typing import List, Dict, Any
import logging

from src.models.classification.base import BaseClassificationModelTorch
from src.models.classification.resnet import ResNet

logger = logging.getLogger(__name__)

class ResnetWithTabularInput(ResNet):
    """
    CNN model that processes both ECG (convolutional) and tabular data for classification tasks.
    """
    def __init__(
        self,
        num_filters_list: List[int],
        kernel_sizes_list: List[int],
        strides_list: List[int],
        num_features: List[int],
        num_classes: int,
        lr: float,
        tabular_columns: List[str],
        tabular_layer_sizes: List[int],
        tabular_activation: str = "relu",
        tabular_dropout_rate: float = 0.1,
        padding: str = 0,
        activation: str = "sigmoid",
        dropout_rate: float = 0.1,
        **kwargs: Any,
    ):
        super().__init__(
            num_filters_list=num_filters_list,
            kernel_sizes_list=kernel_sizes_list,
            strides_list=strides_list,
            num_features=num_features,
            num_classes=num_classes,
            lr=lr,
            padding=padding,
            activation=activation,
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
            # self.final_classification_layer = nn.Linear(
            #     in_features=self.num_filters_list[-1] + tabular_layer_sizes[-1], 
            #     out_features=num_classes
            # )
            self.final_classification_net = self._build_tabular_network(
                input_size=self.num_filters_list[-1] + tabular_layer_sizes[-1],
                layer_sizes=[200,100,num_classes],
                tabular_dropout_rate=0.0)
        else:
            self.tabular_network = None
            # self.final_classification_layer = nn.Linear(
            #     in_features=self.num_filters_list[-1],
            #     out_features=num_classes
            # )
            self.final_classification_net = self._build_tabular_network(
                input_size=self.num_filters_list[-1],
                layer_sizes=[200,100,num_classes],
                tabular_dropout_rate=0.0)

    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass for the model.

        Args:
            x: Dictionary with keys 'ecg' (ECG tensor) and tabular column names.

        Returns:
            torch.Tensor: Softmax probabilities for each class.
        """
        ecg_data: torch.Tensor = x['ecg']

        assert ecg_data.shape[1] == self.num_features, (
            f"Expected ECG data with {self.num_features} features, but got {ecg_data.shape[1]} features."
        )

        # Process ECG data through CNN
        ecg_output: torch.Tensor = self.compute_embeddings(ecg_data)
        ecg_output = self.global_avg_pool(ecg_output)
        ecg_output = torch.flatten(ecg_output, start_dim=1)

        if self.tabular_network is not None:
            tabular_data: torch.Tensor = torch.cat([x[col] for col in self.tabular_columns_processed], dim=1)
            assert tabular_data.shape[1] == len(self.tabular_columns_processed), (
                f"Expected tabular data with {len(self.tabular_columns_processed)} features, but got {tabular_data.shape[1]} features."
            )
            tabular_output: torch.Tensor = self.tabular_network(tabular_data)
            combined_output: torch.Tensor = torch.cat((ecg_output, tabular_output), dim=1)
        else:
            combined_output = ecg_output

        # Final classification layers

        logits: torch.Tensor = self.final_classification_net(combined_output)

        # Return softmax probabilities
        return F.softmax(logits, dim=1)

if __name__ == "__main__":
    # Example usage or test can be placed here
    pass