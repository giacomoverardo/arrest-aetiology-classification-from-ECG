from .base import BaseClassificationModelTorch
from ...utils.general import scalar_to_list
from transformers import AutoModel
import torch
from torch.nn import functional as F
import torch.nn as nn
from typing import List

class HubertECG(BaseClassificationModelTorch):
    """
    HuBERT ECG Classification Model for multi-class classification tasks.
    """

    def __init__(
        self,
        size: str,
        num_features: int,
        num_classes: int,
        lr: float,
        **kwargs,
    ):
        """
        Initializes the HuBERT ECG Classification Model.

        Args:
            size (str): Model size, one of ["small", "base", "large"].
            num_features (int): Number of input features.
            num_classes (int): Number of classes.
            lr (float): Learning rate.
        """
        super().__init__(num_classes=num_classes, lr=lr, **kwargs)
        self.num_features = num_features
        self.num_classes = num_classes
        self.size = size
        assert size in ["small", "base", "large"], f"size must be 'small', 'base' or 'large', but got {size}"
        self.core_model = AutoModel.from_pretrained(
            f"Edoardo-BS/hubert-ecg-{size}", trust_remote_code=True
        )
        self.final_layer = nn.Linear(self.core_model.config.hidden_size, num_classes)

    def compute_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the embeddings of the input tensor using the core HuBERT model.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length).

        Returns:
            torch.Tensor: Embedding tensor of shape (batch_size, sequence_length, hidden_size).
        """
        # Pass input through the core model and get the last hidden state

        # Reshape x to match the expected input shape of the core model
        # ecg_data_filtered = ecg_data_filtered.reshape(num_samples,-1) # 1x6000
        x = x.reshape(x.shape[0], -1)  # Reshape to (batch_size, sequence_length)
        x = self.core_model(x).last_hidden_state
        # Flatten the output to (batch_size, -1)
        # x = x.view(x.size(0), -1)
        # Average pooling over the sequence length dimension
        x = x.mean(dim=1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output logits of shape (batch_size, sequence_length, num_classes).
        """
        x = self.compute_embeddings(x)
        x = self.final_layer(x)
        x = F.log_softmax(x, dim=1)  # Apply log softmax to the output
        return x

    def info(self) -> dict:
        """
        Returns a dictionary with model information.

        Returns:
            dict: Model information.
        """
        base_dict = super().info()
        base_dict.update(
            {
                "Model": "HuBERT",
                "Size": self.size,
                "Num features": self.num_features,
                "Num classes": self.num_classes,
            }
        )
        return base_dict

# HubertECG Model, but with reinitialized weights
class HubertECGReinit(HubertECG):
    """
    HuBERT ECG Classification Model with reinitialized weights.
    """

    def __init__(self, size: str, num_features: int, num_classes: int, lr: float, **kwargs):
        """
        Initializes the HuBERT ECG Classification Model with reinitialized weights.

        Args:
            size (str): Model size, one of ["small", "base", "large"].
            num_features (int): Number of input features.
            num_classes (int): Number of classes.
            lr (float): Learning rate.
        """
        super().__init__(size=size, num_features=num_features, num_classes=num_classes, lr=lr, **kwargs)
        self.core_model = AutoModel.from_pretrained(
            f"Edoardo-BS/hubert-ecg-{size}", trust_remote_code=True
        )
        self.final_layer = nn.Linear(self.core_model.config.hidden_size, num_classes)
        # Reinitialize the final layer weights
        nn.init.xavier_uniform_(self.final_layer.weight)
        # Reinitialize the final layer bias
        if self.final_layer.bias is not None:
            nn.init.zeros_(self.final_layer.bias)
        # Reinitialize the core model weights
        for param in self.core_model.parameters():
            if param.requires_grad:
                if param.dim() >= 2:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.zeros_(param)
                
# Example usage (for testing purposes)
if __name__ == "__main__":
    # Example: batch of 2 samples, sequence length 1000
    model = HubertECG(
        size="base",
        num_features=12,  # Example: 12 channels
        num_classes=5,
        lr=1e-3
    )
    dummy_input = torch.randn(2, 1000)
    output = model(dummy_input)
    print("Output shape:", output.shape)