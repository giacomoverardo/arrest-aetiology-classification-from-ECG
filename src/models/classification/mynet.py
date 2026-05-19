import torch
import torch.nn as nn
from torch.nn import functional as F
import torch.nn.init as init
from src.models.classification.base import BaseClassificationModelTorch
# NOTE: Dropout and BatchNorm layers automatically behave correctly in training and evaluation modes.
# Make sure to call model.train() during training and model.eval() during evaluation/testing.

# Implementing Residual Squeeze-and-Excitation model from 
"""
An artificial intelligence–based model for prediction of atrial fibrillation from single-lead sinus rhythm electrocardiograms facilitating screening
"""
# https://academic-oup-com.proxy.kib.ki.se/europace/article/25/4/1332/7070988?login=true&token=eyJhbGciOiJub25lIn0.eyJleHAiOjE3NTkwNDY4MDcsImp0aSI6IjE3ODI1ZWY2LWQwMTMtNDE5OS1iMWYwLTRlYzdlZjQ5NzBlYiJ9.
class ResEBlock(nn.Module):
    def __init__(self, in_channels, reduction):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // reduction, bias=True)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(in_channels // reduction, in_channels, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out_pool = self.global_pool(x).squeeze(-1)
        out_fc1 = self.fc1(out_pool)
        out_relu = self.relu(out_fc1)
        out_fc2 = self.fc2(out_relu)
        out_sigmoid = self.sigmoid(out_fc2).unsqueeze(-1)
        return out_sigmoid * x

class ConvBlock(nn.Module):
    def __init__(self, kernel_size, 
                 strides, num_filters,
                 dropout_rate):
        super().__init__()
        self.conv1d_1 = nn.Conv1d(in_channels=num_filters, out_channels=num_filters, kernel_size=kernel_size, stride=strides, padding='same')
        # Initialize conv1d_1 block
        init.kaiming_normal_(self.conv1d_1.weight, mode='fan_in', nonlinearity='relu')
        self.batch_norm_1 = nn.BatchNorm1d(num_filters)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.conv1d_2 = nn.Conv1d(in_channels=num_filters, out_channels=num_filters, kernel_size=kernel_size, stride=strides, padding='same')
        init.kaiming_normal_(self.conv1d_2.weight, mode='fan_in', nonlinearity='relu')
        self.batch_norm_2 = nn.BatchNorm1d(num_filters)
        self.resE = ResEBlock(num_filters, reduction=16)
        # self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        self.final_relu = nn.ReLU()
        # self.max_pool = nn.MaxPool1d(kernel_size=3)
    def forward(self, x):
        out_conv1d_1 = self.conv1d_1(x)
        out_batch_norm_1 = self.batch_norm_1(out_conv1d_1)
        out_relu_1 = self.relu(out_batch_norm_1)
        out_dropout_1 = self.dropout(out_relu_1)
        out_conv1d_2 = self.conv1d_2(out_dropout_1)
        out_batch_norm_2 = self.batch_norm_2(out_conv1d_2)
        out_resE = self.resE(out_batch_norm_2)
        out_sum = out_resE + x
        out_final_relu = self.final_relu(out_sum)
        # out_max_pool = self.max_pool(out_final_relu)
        return out_final_relu

class RESE2ECG(BaseClassificationModelTorch):
    def __init__(self, num_features, num_classes, lr, **kwargs):
        super().__init__(num_classes=num_classes, lr=lr, **kwargs)
        # Original input was batch_size, num_features, 15000
        # Initial conv was used to reduce from 15000 to 5000
        # Then, since our input for this project is either 5000 or 500 (if decimaition)
        # We keep the input at 5000 and use kernel size=1
        self.initial_kernel_size = 1 # Set it to 3 for the original downsampling model
        self.initial_conv = nn.Conv1d(in_channels=num_features, out_channels=128, kernel_size=self.initial_kernel_size, stride=1, padding='same')
        init.kaiming_normal_(self.initial_conv.weight, mode='fan_in', nonlinearity='relu')
        self.initial_batch_norm = nn.BatchNorm1d(128)
        self.initial_relu = nn.ReLU()
        self.conv_block_1 = ConvBlock(kernel_size=3, strides=1, num_filters=128, dropout_rate=0.2)
        self.conv_block_2 = ConvBlock(kernel_size=3, strides=1, num_filters=128, dropout_rate=0.2)

        # TODO: this is not in the paper, but needed since we have different amount of filters in block 2 and 3
        self.transition_conv_128_to_256 = nn.Conv1d(128, 256, kernel_size=1)

        self.conv_block_3 = ConvBlock(kernel_size=3, strides=1, num_filters=256, dropout_rate=0.2)
        self.conv_block_4 = ConvBlock(kernel_size=3, strides=1, num_filters=256, dropout_rate=0.2)
        self.conv_block_5 = ConvBlock(kernel_size=3, strides=1, num_filters=256, dropout_rate=0.2)
        self.conv_block_6 = ConvBlock(kernel_size=3, strides=1, num_filters=256, dropout_rate=0.2)
        self.conv_block_7 = ConvBlock(kernel_size=3, strides=1, num_filters=256, dropout_rate=0.2)
        self.global_max_pool_block_5 = nn.AdaptiveMaxPool1d(1)
        self.global_max_pool_block_6 = nn.AdaptiveMaxPool1d(1)
        self.global_max_pool_block_7 = nn.AdaptiveMaxPool1d(1)

        self.final_fc_1 = nn.Linear(768, 64) # TODO: final layer is unclear from the paper
        self.final_batch_norm = nn.BatchNorm1d(64)
        self.final_relu = nn.ReLU()
        self.final_dropout = nn.Dropout(0.2)
        self.final_fc_2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x["ecg"] if isinstance(x, dict) else x
        out_embeddings = self.compute_embeddings(x)
        out = self.final_fc_1(out_embeddings)
        out = self.final_batch_norm(out)
        out = self.final_relu(out)
        out = self.final_dropout(out)
        out = self.final_fc_2(out)
        out = F.softmax(out, dim=1)
        return out

    def compute_embeddings(self, x):
        out_initial = self.initial_conv(x)
        out_initial = self.initial_batch_norm(out_initial)
        out_initial = self.initial_relu(out_initial)
        out_conv_block_1 = self.conv_block_1(out_initial)
        out_conv_block_2 = self.conv_block_2(out_conv_block_1)
        # TODO: this is not in the model, but it is needed since we have different amount of filters in block 2 and 3
        out_transition = self.transition_conv_128_to_256(out_conv_block_2)
        out_conv_block_3 = self.conv_block_3(out_transition)

        out_conv_block_4 = self.conv_block_4(out_conv_block_3)
        out_conv_block_5 = self.conv_block_5(out_conv_block_4)
        out_conv_block_6 = self.conv_block_6(out_conv_block_5)
        out_conv_block_7 = self.conv_block_7(out_conv_block_6)
        
        out_max_pool_5 = self.global_max_pool_block_5(out_conv_block_5).squeeze(-1)
        out_max_pool_6 = self.global_max_pool_block_6(out_conv_block_6).squeeze(-1)
        out_max_pool_7 = self.global_max_pool_block_7(out_conv_block_7).squeeze(-1)

        # Concatenate
        out_embeddings = torch.cat((out_max_pool_5, out_max_pool_6, out_max_pool_7), dim=-1)
        return out_embeddings

    def info(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "Model": "RESE2ECG",
            "Total parameters": total_params,
            "Trainable parameters": trainable_params,
            "Initial conv out channels": 128,
            "Block filter sizes": [128, 128, 256, 256, 256, 256, 256],
            "Final FC1 out features": 64,
            "Final FC2 out features": 2,
            "Dropout rate": 0.2,
        }
