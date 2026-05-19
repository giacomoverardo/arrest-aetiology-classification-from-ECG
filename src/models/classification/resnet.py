from .base import BaseClassificationModelTorch
from ...utils.general import scalar_to_list
import torch
from torch.nn import functional as F
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, activation, dropout_rate):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.batchnorm1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride, padding)
        self.batchnorm2 = nn.BatchNorm1d(out_channels)
        self.activation = activation
        self.dropout = nn.Dropout(dropout_rate)
        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = None

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.batchnorm1(out)
        out = self.activation_fun()(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.batchnorm2(out)
        if self.residual_conv:
            residual = self.residual_conv(residual)
        out += residual
        out = self.activation_fun()(out)
        return out
    
    def activation_fun(self):
        if self.activation == "relu":
            return F.relu
        elif self.activation == "sigmoid":
            return torch.sigmoid
        elif self.activation == "tanh":
            return torch.tanh
        else:
            raise ValueError(f"Unsupported activation function: {self.activation}")
        
class ResNet(BaseClassificationModelTorch):
    def __init__(
        self,
        num_filters_list: list[int],
        kernel_sizes_list: list[int],
        strides_list: list[int],
        num_features: list[int],
        num_classes: int,
        lr: float,
        padding: int = 0,
        activation: str = "sigmoid",
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        """
        Initializes the ResNet model.

        Args:
            num_filters_list (list[int]): List of filter counts for each convolutional layer.
            kernel_sizes_list (list[int]): List of kernel sizes for each convolutional layer.
            strides_list (list[int]): List of strides for each convolutional layer.
            num_features (int): Number of input features.
            num_classes (int): Number of classes.
            lr (float): Learning rate.
            padding (int): Padding for convolutional layers. Default is 0.
            activation (str): Activation function for convolutional layers. Default is "sigmoid".
            dropout_rate (float): Dropout rate for dropout layers. Default is 0.1.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(num_classes=num_classes, lr=lr, **kwargs)
        self.num_layers = len(num_filters_list)
        self.num_filters_list = num_filters_list
        self.kernel_sizes_list = scalar_to_list(kernel_sizes_list, self.num_layers)
        self.strides_list = scalar_to_list(strides_list, self.num_layers)
        self.padding = padding
        self.activation = activation
        self.dropout_rate = dropout_rate
        self.num_features = num_features
        self.num_classes = num_classes
        # Layers
        self.residual_blocks = nn.ModuleList(
            [
                ResidualBlock(
                    in_channels=self.num_filters_list[i - 1] if i > 0 else num_features,
                    out_channels=self.num_filters_list[i],
                    kernel_size=self.kernel_sizes_list[i],
                    stride=self.strides_list[i],
                    padding=self.padding,
                    activation=self.activation,
                    dropout_rate=self.dropout_rate,
                )
                for i in range(self.num_layers)
            ]
        )
        # self.dropout = nn.ModuleList(
        #     [nn.Dropout(dropout_rate) for _ in range(self.num_layers)]
        # )
        # self.conv_layers = nn.ModuleList(
        #     [
        #         nn.Conv1d(
        #             in_channels=self.num_filters_list[i - 1] if i > 0 else num_features,
        #             out_channels=self.num_filters_list[i],
        #             kernel_size=self.kernel_sizes_list[i],
        #             stride=self.strides_list[i],
        #             padding=self.padding,
        #         )
        #         for i in range(self.num_layers)
        #     ]
        # )
        # self.pooling_layers = nn.ModuleList(
        #     [
        #         nn.MaxPool1d(kernel_size=self.kernel_sizes_list[i], stride=1)
        #         for i in range(self.num_layers)
        #     ]
        # )
        self.final_conv = nn.Conv1d(
            in_channels=self.num_filters_list[-1],
            out_channels=num_classes,
            kernel_size=1,
        )  # Convolutional layer for classification
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x["ecg"]
        x = self.compute_embeddings(x)
        x = self.final_conv(x)
        x = self.global_avg_pool(x)
        x = torch.flatten(x, start_dim=1)
        x = F.softmax(x, dim=1)
        return x
        # self.activations = []
        # self.gradients = []
        # x = x["ecg"]
        # x = self.compute_embeddings(x)
        # x = self.final_conv(x)
        # x = self.global_avg_pool(x)
        # x = torch.flatten(x, start_dim=1)
        # x = F.softmax(x, dim=1)
        # return x

    def compute_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.residual_blocks:
            x = block(x)
        return x

    def info(self):
        base_dict = super().info()
        base_dict.update(
            {
                "Model": "Resnet",
                "Num filters per layer": self.num_filters_list,
                "Kernel size per layer": self.kernel_sizes_list,
                "Strides per layer": self.strides_list,
                "Padding": self.padding,
                "Dropout rate": self.dropout_rate,
                "Num features": self.num_features,
            }
        )
        return base_dict

if __name__ == "__main__":
    pass
