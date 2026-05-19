from .base import BaseClassificationModelTorch
import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerModel(BaseClassificationModelTorch):
    def __init__(
        self,
        num_heads: int,
        ff_dim: int,
        num_layers: int,
        num_features: int,
        num_classes: int,
        activation: str,
        lr: float,
        dropout_rate: float = 0.1,
        **kwargs
    ):
        """
        Initializes the Transformer model.

        Args:
            num_heads (int): Number of attention heads.
            ff_dim (int): Dimensionality of the feed-forward layer.
            num_layers (int): Number of Transformer layers.
            num_features (int): Number of input features.
            num_classes (int): Number of classes.
            activation (str): Activation function for the feed-forward layer.
            lr (float): Learning rate.
            dropout_rate (float): Dropout rate for dropout layers. Default is 0.1.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(num_classes=num_classes, lr=lr, **kwargs)
        self.num_layers = num_layers
        self.num_features = num_features
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        self.activation = activation
        # self.newdtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.newdtype = torch.float32
        # Layers
        self.embedding = nn.Sequential(
            nn.Conv1d(
                in_channels=self.num_features,
                out_channels=ff_dim,
                kernel_size=16,
                dtype=self.newdtype,
            ),
            self.activation_fun(),
            nn.AvgPool1d(kernel_size=16, stride=2),
            nn.Conv1d(
                in_channels=ff_dim,
                out_channels=ff_dim,
                kernel_size=16,
                dtype=self.newdtype,
            ),
            self.activation_fun(),
            nn.AvgPool1d(kernel_size=16, stride=2),
            nn.Conv1d(
                in_channels=ff_dim,
                out_channels=ff_dim,
                kernel_size=16,
                dtype=self.newdtype,
            ),
            self.activation_fun(),
            nn.AvgPool1d(kernel_size=16, stride=2),
        )
        self.attention_layers = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=ff_dim,
                    num_heads=num_heads,
                    dropout=dropout_rate,
                    batch_first=True,
                    dtype=self.newdtype,
                )
                for _ in range(num_layers)
            ]
        )
        self.dropout_layers = nn.ModuleList(
            [nn.Dropout(dropout_rate) for _ in range(num_layers)]
        )
        self.norm_layers = nn.ModuleList(
            [nn.LayerNorm(ff_dim, dtype=self.newdtype) for _ in range(num_layers)]
        )
        self.ffn_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(ff_dim, ff_dim, dtype=self.newdtype),
                    self.activation_fun(),
                    nn.Linear(ff_dim, ff_dim, dtype=self.newdtype),
                )
                for _ in range(num_layers)
            ]
        )
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.final_layer = nn.Linear(ff_dim, num_classes, dtype=self.newdtype)

    def compute_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Processes input through embedding and transformer layers, returning feature vector (before final classification).

        Args:
            x: Input tensor of shape (batch, num_features, seq_len)

        Returns:
            torch.Tensor: Feature tensor of shape (batch, ff_dim)
        """
        x = x.to(self.newdtype)
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        for i in range(self.num_layers):
            attn_output, _ = self.attention_layers[i](x, x, x)
            out1 = self.norm_layers[i](x + attn_output)
            ffn_output = self.ffn_layers[i](out1)
            ffn_output = self.dropout_layers[i](ffn_output)
            x = self.norm_layers[i](out1 + ffn_output)
        # No final classification layer, just pooling and flatten
        x = x.permute(0, 2, 1)
        x = self.global_avg_pool(x)
        x = torch.flatten(x, start_dim=1)  # shape: (batch, ff_dim)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using compute_embeddings for feature extraction,
        then applies the final classification layer and softmax.
        """
        x = x["ecg"]
        features = self.compute_embeddings(x)
        logits = self.final_layer(features)
        x = F.softmax(logits, dim=1)
        return x

    def info(self):
        base_dict = super().info()
        base_dict.update(
            {
                "Model": "Transformer",
                "Number of heads": self.num_heads,
                "Feed-forward dimension": self.ff_dim,
                "Number of layers": self.num_layers,
                "Number of features": self.num_features,
                "Dropout rate": self.dropout_rate,
            }
        )
        return base_dict


if __name__ == "__main__":
    pass

