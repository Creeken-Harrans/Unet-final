"""Segmentation model built directly with PlainConvUNet."""

import torch.nn as nn
import torch.nn.functional as F
from dynamic_network_architectures.architectures.unet import PlainConvUNet


class PlainConvUNetForSegmentation(nn.Module):
    def __init__(self, n_channels, n_classes):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.model = PlainConvUNet(
            input_channels=n_channels,
            n_stages=5,
            features_per_stage=(32, 64, 128, 256, 256),
            conv_op=nn.Conv2d,
            kernel_sizes=3,
            strides=(1, 2, 2, 2, 2),
            n_conv_per_stage=2,
            num_classes=n_classes,
            n_conv_per_stage_decoder=2,
            conv_bias=True,
            norm_op=None,
            norm_op_kwargs=None,
            nonlin=nn.ReLU,
            nonlin_kwargs={"inplace": True},
            deep_supervision=False,
        )
        self.model.apply(PlainConvUNet.initialize)

    @staticmethod
    def _pad_to_stride(x, stride_multiple=16):
        height, width = x.shape[-2:]
        pad_h = (stride_multiple - height % stride_multiple) % stride_multiple
        pad_w = (stride_multiple - width % stride_multiple) % stride_multiple
        if pad_h == 0 and pad_w == 0:
            return x, (0, 0, 0, 0)

        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        padded = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))
        return padded, (pad_left, pad_right, pad_top, pad_bottom)

    @staticmethod
    def _crop_to_original_size(x, pad):
        pad_left, pad_right, pad_top, pad_bottom = pad
        if pad == (0, 0, 0, 0):
            return x
        return x[..., pad_top : x.shape[-2] - pad_bottom, pad_left : x.shape[-1] - pad_right]

    def forward(self, x):
        padded_x, pad = self._pad_to_stride(x)
        logits = self.model(padded_x)
        return self._crop_to_original_size(logits, pad)


def build_model(n_channels=1, n_classes=1):
    return PlainConvUNetForSegmentation(n_channels=n_channels, n_classes=n_classes)


class UNet(PlainConvUNetForSegmentation):
    def __init__(self, n_channels, n_classes, bilinear=True):
        super().__init__(n_channels=n_channels, n_classes=n_classes)
        self.bilinear = bilinear


if __name__ == "__main__":
    print(build_model(n_channels=3, n_classes=1))
