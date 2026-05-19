import torch
from torch.fft import rfftn, irfftn
import torch.nn.functional as F

class LoraLayer(torch.nn.Module):
    def __init__(self, n: int, m: int, r: int, alpha: float, dropout_rate: float):
        """
        LoRA layer: projects input through a low-rank decomposition.
        Args:
            n (int): Input dimension.
            m (int): Output dimension.
            r (int): Rank of the low-rank approximation.
            alpha (float): Scaling factor for the LoRA output.
            dropout_rate (float): Dropout rate applied to the input.
        """
        super().__init__()
        self.n = n
        self.m = m
        self.r = r
        self.alpha = alpha
        self.dropout_rate = dropout_rate
        std_dev = 1 / torch.sqrt(torch.tensor(r, dtype=torch.float32))
        self.A = torch.nn.Parameter(torch.randn(n, r) * std_dev)
        self.B = torch.nn.Parameter(torch.zeros(r, m))
        # self.A = torch.nn.Linear(n,r, bias=False)
        # self.B = torch.nn.Linear(r,m, bias=False)
        self.dropout = torch.nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the LoRA layer.
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, n).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, m).
        """
        x = self.dropout(x)
        return self.alpha * (x @ self.A @ self.B)

class LoraLinearLayer(torch.nn.Module):
    def __init__(self, n: int, m: int, r: int, alpha: float, dropout: float):
        """
        Linear layer with LoRA adaptation.
        Args:
            n (int): Input dimension.
            m (int): Output dimension.
            r (int): Rank of the low-rank approximation.
            alpha (float): Scaling factor for the LoRA layer.
            dropout (float): Dropout rate for the LoRA layer.
        """
        super().__init__()
        self.linear = torch.nn.Linear(n, m, bias=False)
        self.lora = LoraLayer(n, m, r, alpha, dropout)
        # Freeze the original linear layer's weights
        for param in self.linear.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the linear layer with LoRA.
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, n).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, m).
        """
        return self.linear(x) + self.lora(x)

def replace_linear_with_lora(module: torch.nn.Module, r: int = 4, alpha: float = 1.0, dropout: float = 0.1) -> torch.nn.Module:
    """
    Recursively replace all torch.nn.Linear layers in a module with LoraLinearLayer.
    Args:
        module (torch.nn.Module): The model or submodule to process.
        r (int): LoRA rank.
        alpha (float): LoRA scaling factor.
        dropout (float): LoRA dropout rate.
    Returns:
        torch.nn.Module: The modified module.
    """
    for name, child in module.named_children():
        if isinstance(child, torch.nn.Linear):
            n, m = child.in_features, child.out_features
            lora_layer = LoraLinearLayer(n, m, r, alpha, dropout)
            lora_layer.linear.weight.data = child.weight.data.clone()
            setattr(module, name, lora_layer)
        else:
            replace_linear_with_lora(child, r, alpha, dropout)
    return module

def to_ntuple(val, n):
    if isinstance(val, (tuple, list)):
        out = tuple(val)
        if len(out) == n:
            return out
        else:
            raise ValueError(f"Cannot cast tuple of length {len(out)} to length {n}.")
    else:
        return n * (val,)

def fft_conv1d(signal, kernel, bias=None, padding=0, stride=1, dilation=1, groups=1):
    # Only supports 1D for simplicity
    n = 1
    stride_ = to_ntuple(stride, n)
    dilation_ = to_ntuple(dilation, n)
    padding_ = to_ntuple(padding, n)
    # Pad signal
    signal = F.pad(signal, (padding_[0], padding_[0]))
    # Dilation
    if dilation_[0] > 1:
        kernel = torch.kron(kernel, torch.eye(dilation_[0], device=kernel.device)[0].unsqueeze(0).unsqueeze(0))
        kernel = kernel[..., :kernel.shape[-1] - (dilation_[0] - 1)]
    # Pad kernel
    kernel_padding = signal.shape[-1] - kernel.shape[-1]
    kernel = F.pad(kernel, (0, kernel_padding))
    # FFT
    signal_fr = rfftn(signal.float(), dim=(-1,))
    kernel_fr = rfftn(kernel.float(), dim=(-1,))
    output_fr = signal_fr * kernel_fr
    output = irfftn(output_fr, s=(signal.shape[-1],), dim=(-1,))
    # Remove extra padding
    output = output[..., :signal.shape[-1] - kernel_padding]
    # Stride
    if stride_[0] > 1:
        output = output[..., ::stride_[0]]
    # Add bias
    if bias is not None:
        output += bias.view(1, -1, 1)
    return output

from functools import partial
from typing import Iterable, Tuple, Union

import torch
import torch.nn.functional as f
from torch import Tensor, nn
from torch.fft import irfftn, rfftn
from math import ceil, floor

def complex_matmul(a: Tensor, b: Tensor, groups: int = 1) -> Tensor:
    """Multiplies two complex-valued tensors."""
    # Scalar matrix multiplication of two tensors, over only the first channel
    # dimensions. Dimensions 3 and higher will have the same shape after multiplication.
    # We also allow for "grouped" multiplications, where multiple sections of channels
    # are multiplied independently of one another (required for group convolutions).
    a = a.view(a.size(0), groups, -1, *a.shape[2:])
    b = b.view(groups, -1, *b.shape[1:])

    a = torch.movedim(a, 2, a.dim() - 1).unsqueeze(-2)
    b = torch.movedim(b, (1, 2), (b.dim() - 1, b.dim() - 2))

    c_mul = torch.matmul(a, b)
    c_mul_resh = torch.movedim(c_mul, c_mul.dim() - 1, 2).squeeze(-1)
    return c_mul_resh.view(c_mul_resh.size(0), -1, *c_mul_resh.shape[3:])


def to_ntuple(val: Union[int, Iterable[int]], n: int) -> Tuple[int, ...]:
    """Casts to a tuple with length 'n'.  Useful for automatically computing the
    padding and stride for convolutions, where users may only provide an integer.

    Args:
        val: (Union[int, Iterable[int]]) Value to cast into a tuple.
        n: (int) Desired length of the tuple

    Returns:
        (Tuple[int, ...]) Tuple of length 'n'
    """
    if isinstance(val, Iterable):
        out = tuple(val)
        if len(out) == n:
            return out
        else:
            raise ValueError(f"Cannot cast tuple of length {len(out)} to length {n}.")
    else:
        return n * (val,)


def fft_conv(
    signal: Tensor,
    kernel: Tensor,
    bias: Tensor = None,
    padding: Union[int, Iterable[int], str] = 0,
    padding_mode: str = "constant",
    stride: Union[int, Iterable[int]] = 1,
    dilation: Union[int, Iterable[int]] = 1,
    groups: int = 1,
) -> Tensor:
    """Performs N-d convolution of Tensors using a fast fourier transform, which
    is very fast for large kernel sizes. Also, optionally adds a bias Tensor after
    the convolution (in order ot mimic the PyTorch direct convolution).

    Args:
        signal: (Tensor) Input tensor to be convolved with the kernel.
        kernel: (Tensor) Convolution kernel.
        bias: (Tensor) Bias tensor to add to the output.
        padding: (Union[int, Iterable[int], str) If int, Number of zero samples to pad then
            input on the last dimension. If str, "same" supported to pad input for size preservation.
        padding_mode: (str) Padding mode to use from {constant, reflection, replication}.
                      reflection not available for 3d.
        stride: (Union[int, Iterable[int]) Stride size for computing output values.
        dilation: (Union[int, Iterable[int]) Dilation rate for the kernel.
        groups: (int) Number of groups for the convolution.

    Returns:
        (Tensor) Convolved tensor
    """

    # Cast padding, stride & dilation to tuples.
    n = signal.ndim - 2
    stride_ = to_ntuple(stride, n=n)
    dilation_ = to_ntuple(dilation, n=n)
    if isinstance(padding, str):
        if padding == "same":
            if stride != 1 or dilation != 1:
                raise ValueError("stride must be 1 for padding='same'.")
            padding_ = [(k - 1) / 2 for k in kernel.shape[2:]]
        else:
            raise ValueError(f"Padding mode {padding} not supported.")
    else:
        padding_ = to_ntuple(padding, n=n)

    # internal dilation offsets
    offset = torch.zeros(1, 1, *dilation_, device=signal.device, dtype=signal.dtype)
    offset[(slice(None), slice(None), *((0,) * n))] = 1.0

    # correct the kernel by cutting off unwanted dilation trailing zeros
    cutoff = tuple(slice(None, -d + 1 if d != 1 else None) for d in dilation_)

    # pad the kernel internally according to the dilation parameters
    kernel = torch.kron(kernel, offset)[(slice(None), slice(None)) + cutoff]

    # Pad the input signal & kernel tensors (round to support even sized convolutions)
    signal_padding = [r(p) for p in padding_[::-1] for r in (floor, ceil)]
    signal = f.pad(signal, signal_padding, mode=padding_mode)

    # Because PyTorch computes a *one-sided* FFT, we need the final dimension to
    # have *even* length.  Just pad with one more zero if the final dimension is odd.
    signal_size = signal.size()  # original signal size without padding to even
    if signal.size(-1) % 2 != 0:
        signal = f.pad(signal, [0, 1])

    kernel_padding = [
        pad
        for i in reversed(range(2, signal.ndim))
        for pad in [0, signal.size(i) - kernel.size(i)]
    ]
    padded_kernel = f.pad(kernel, kernel_padding)

    # Perform fourier convolution -- FFT, matrix multiply, then IFFT
    signal_fr = rfftn(signal.float(), dim=tuple(range(2, signal.ndim)))
    kernel_fr = rfftn(padded_kernel.float(), dim=tuple(range(2, signal.ndim)))

    kernel_fr.imag *= -1
    # Print kernel_fr.shape, signal_fr.shape
    print(f"Kernel shape: {kernel_fr.shape}, Signal shape: {signal_fr.shape}")
    output_fr = complex_matmul(signal_fr, kernel_fr, groups=groups)
    output = irfftn(output_fr, dim=tuple(range(2, signal.ndim)))

    # Remove extra padded values
    crop_slices = [slice(None), slice(None)] + [
        slice(0, (signal_size[i] - kernel.size(i) + 1), stride_[i - 2])
        for i in range(2, signal.ndim)
    ]
    output = output[crop_slices].contiguous()

    # Optionally, add a bias term before returning.
    if bias is not None:
        bias_shape = tuple([1, -1] + (signal.ndim - 2) * [1])
        output += bias.view(bias_shape)

    return output

class FuLoRALayer(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, r, alpha, dropout,
                bias: Tensor = None,
                padding: Union[int, Iterable[int], str] = 0,
                padding_mode: str = "constant",
                stride: Union[int, Iterable[int]] = 1,
                dilation: Union[int, Iterable[int]] = 1,
                groups: int = 1,):

        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.r = r
        self.alpha = alpha
        self.dropout = torch.nn.Dropout(dropout)
        self.bias = bias
        self.padding = padding
        self.padding_mode = padding_mode
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        
    def matmul(self, a: Tensor, b: Tensor, groups) -> Tensor:
        a = a.view(a.size(0), groups, -1, *a.shape[2:])
        b = b.view(groups, -1, *b.shape[1:])

        a = torch.movedim(a, 2, a.dim() - 1).unsqueeze(-2)
        b = torch.movedim(b, (1, 2), (b.dim() - 1, b.dim() - 2))

        c_mul = torch.matmul(a, b)
        c_mul_resh = torch.movedim(c_mul, c_mul.dim() - 1, 2).squeeze(-1)
        return c_mul_resh.view(c_mul_resh.size(0), -1, *c_mul_resh.shape[3:])
    
    def fft_conv(self, signal, kernel, bias=None):
        # Cast padding, stride & dilation to tuples.
        n = signal.ndim - 2
        stride_ = to_ntuple(self.stride, n=n)
        dilation_ = to_ntuple(self.dilation, n=n)
        if isinstance(self.padding, str):
            if self.padding == "same":
                if self.stride != 1 or self.dilation != 1:
                    raise ValueError("stride must be 1 for padding='same'.")
                padding_ = [(k - 1) / 2 for k in kernel.shape[2:]]
            else:
                raise ValueError(f"Padding mode {self.padding} not supported.")
        else:
            padding_ = to_ntuple(self.padding, n=n)

        # internal dilation offsets
        offset = torch.zeros(1, 1, *dilation_, device=signal.device, dtype=signal.dtype)
        offset[(slice(None), slice(None), *((0,) * n))] = 1.0

        # correct the kernel by cutting off unwanted dilation trailing zeros
        cutoff = tuple(slice(None, -d + 1 if d != 1 else None) for d in dilation_)

        # pad the kernel internally according to the dilation parameters
        kernel = torch.kron(kernel, offset)[(slice(None), slice(None)) + cutoff]

        # Pad the input signal & kernel tensors (round to support even sized convolutions)
        signal_padding = [r(p) for p in padding_[::-1] for r in (floor, ceil)]
        signal = f.pad(signal, signal_padding, mode=self.padding_mode)

        # Because PyTorch computes a *one-sided* FFT, we need the final dimension to
        # have *even* length.  Just pad with one more zero if the final dimension is odd.
        signal_size = signal.size()  # original signal size without padding to even
        if signal.size(-1) % 2 != 0:
            signal = f.pad(signal, [0, 1])

        kernel_padding = [
            pad
            for i in reversed(range(2, signal.ndim))
            for pad in [0, signal.size(i) - kernel.size(i)]
        ]
        padded_kernel = f.pad(kernel, kernel_padding)

        # Perform fourier convolution -- FFT, matrix multiply, then IFFT
        signal_fr = rfftn(signal.float(), dim=tuple(range(2, signal.ndim)))
        kernel_fr = rfftn(padded_kernel.float(), dim=tuple(range(2, signal.ndim)))

        kernel_fr.imag *= -1
        # Print kernel_fr.shape, signal_fr.shape
        print(f"Kernel shape: {kernel_fr.shape}, Signal shape: {signal_fr.shape}")
        output_fr = complex_matmul(signal_fr, kernel_fr, groups=self.groups)
        output = irfftn(output_fr, dim=tuple(range(2, signal.ndim)))

        # Remove extra padded values
        crop_slices = [slice(None), slice(None)] + [
            slice(0, (signal_size[i] - kernel.size(i) + 1), stride_[i - 2])
            for i in range(2, signal.ndim)
        ]
        output = output[crop_slices].contiguous()

        # Optionally, add a bias term before returning.
        if bias is not None:
            bias_shape = tuple([1, -1] + (signal.ndim - 2) * [1])
            output += bias.view(bias_shape)

        return output
        
    def forward(self, x):
        """Forward pass through the FuLoRA layer."""
        # 

# class FLoRALayer(torch.nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, r, alpha, dropout):
#         """
#         FLoRA layer: projects input through a low-rank FFT-based convolution.
#         Args:
#             in_channels (int): Input channels.
#             out_channels (int): Output channels.
#             kernel_size (int): Kernel size.
#             r (int): Rank of the low-rank approximation.
#             alpha (float): Scaling factor.
#             dropout (float): Dropout rate.
#         """
#         super().__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.kernel_size = kernel_size
#         self.r = r
#         self.alpha = alpha
#         self.dropout = torch.nn.Dropout(dropout)
#         std_dev = 1 / torch.sqrt(torch.tensor(r, dtype=torch.float32))
#         # Low-rank conv: A (in, r, 1), B (r, out, k)
#         self.A = torch.nn.Parameter(torch.randn(in_channels, r, 1) * std_dev)
#         self.B = torch.nn.Parameter(torch.zeros(r, out_channels, kernel_size))
#     def forward(self, x):
#         # x: (batch, in_channels, length)
#         x = self.dropout(x)
#         # Project input: (batch, r, length)
#         x_proj = torch.nn.functional.conv1d(x, self.A.permute(1,0,2), bias=None, groups=1)
#         # Project output: (batch, out_channels, length)
#         out = torch.nn.functional.conv1d(x_proj, self.B.permute(1,0,2), bias=None, groups=1)
#         return self.alpha * out

# class FLoRAConvLayer(torch.nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, r, alpha, dropout, stride=1, padding=0, dilation=1, groups=1, bias=True):
#         """
#         Conv1d layer with FLoRA adaptation.
#         """
#         super().__init__()
#         self.conv = torch.nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
#         self.flora = FLoRALayer(in_channels, out_channels, kernel_size, r, alpha, dropout)
#         # Freeze the original conv weights
#         for param in self.conv.parameters():
#             param.requires_grad = False
#     def forward(self, x):
#         return self.conv(x) + self.flora(x)

# def replace_conv_with_flora(module: torch.nn.Module, r: int = 4, alpha: float = 1.0, dropout: float = 0.1) -> torch.nn.Module:
#     """
#     Recursively replace all torch.nn.Conv1d layers in a module with FLoRAConvLayer.
#     """
#     for name, child in module.named_children():
#         if isinstance(child, torch.nn.Conv1d):
#             flora_layer = FLoRAConvLayer(
#                 child.in_channels, child.out_channels, child.kernel_size[0], r, alpha, dropout,
#                 stride=child.stride[0], padding=child.padding[0], dilation=child.dilation[0], groups=child.groups, bias=(child.bias is not None)
#             )
#             flora_layer.conv.weight.data = child.weight.data.clone()
#             if child.bias is not None:
#                 flora_layer.conv.bias.data = child.bias.data.clone()
#             setattr(module, name, flora_layer)
#         else:
#             replace_conv_with_flora(child, r, alpha, dropout)
#     return module

if __name__ == '__main__':
    pass