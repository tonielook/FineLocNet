"""FineLocNet subpixel architecture used by the bundled GPP model."""

import torch
from torch import nn


class Conv2DLeakyReLUBN(nn.Module):
    def __init__(
        self,
        input_channels,
        layer_width,
        kernel_size,
        padding,
        dilation,
        negative_slope,
    ):
        super(Conv2DLeakyReLUBN, self).__init__()
        self.conv = nn.Conv2d(
            input_channels, layer_width, kernel_size, 1, padding, dilation
        )
        self.lrelu = nn.LeakyReLU(negative_slope, inplace=True)
        self.bn = nn.BatchNorm2d(layer_width)

    def forward(self, x):
        out = self.conv(x)
        out = self.lrelu(out)
        out = self.bn(out)
        return out


class ResConv2DLeakyReLUBN(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, padding, dilation, negative_slope
    ):
        super(ResConv2DLeakyReLUBN, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, 1, padding, dilation
        )
        self.lrelu = nn.LeakyReLU(negative_slope, inplace=True)
        self.bn = nn.BatchNorm2d(out_channels)
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        residual = x
        out = self.conv(x)
        out = self.lrelu(out)
        out = self.bn(out)
        out += residual
        return out


class FineLocNet(nn.Module):
    """Predict a [B,D,H,W] intensity volume and [B,3,H,W] XYZ offsets.

    Offsets lie in [-0.5, 0.5] without spatial upsampling. The included model
    uses H=W=176 and D=60.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.norm = nn.BatchNorm2d(num_features=1, affine=True)
        self.layer1 = Conv2DLeakyReLUBN(1, 64, 3, 1, 1, 0.2)
        self.layer2 = ResConv2DLeakyReLUBN(64, 64, 3, 1, 1, 0.2)
        self.layer3 = ResConv2DLeakyReLUBN(64, 64, 3, (2, 2), (2, 2), 0.2)
        self.layer4 = ResConv2DLeakyReLUBN(64, 64, 3, (4, 4), (4, 4), 0.2)
        self.layer5 = ResConv2DLeakyReLUBN(64, 64, 3, (8, 8), (8, 8), 0.2)
        self.layer6 = ResConv2DLeakyReLUBN(64, 64, 3, (16, 16), (16, 16), 0.2)
        self.dropout = nn.Dropout(p=0.5)
        self.intensity_layer1 = Conv2DLeakyReLUBN(64, opt.D, 3, 1, 1, 0.2)
        self.intensity_layer2 = ResConv2DLeakyReLUBN(opt.D, opt.D, 3, 1, 1, 0.2)
        self.intensity_layer3 = ResConv2DLeakyReLUBN(opt.D, opt.D, 3, 1, 1, 0.2)
        self.intensity_out = nn.Conv2d(opt.D, opt.D, kernel_size=1)
        self.intensity_pred = nn.Hardtanh(min_val=0.0, max_val=opt.scaling_factor)
        self.intensity_scale = nn.Parameter(torch.tensor(1.0))
        self.offset_layer1 = Conv2DLeakyReLUBN(64, 64, 3, 1, 1, 0.2)
        self.offset_layer2 = ResConv2DLeakyReLUBN(64, 64, 3, 1, 1, 0.2)
        self.offset_layer3 = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, im):
        """
        Forward pass

        Args:
            im: [B, 1, H, W] input image

        Returns:
            intensity: [B, D, H, W] intensity heatmap
            offset: [B, 3, H, W] sub-pixel offsets (dx, dy, dz) in [-0.5, 0.5]
        """
        im = self.norm(im)
        out = self.layer1(im)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.dropout(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.dropout(out)
        out = self.layer6(out)
        features = out
        intensity = self.intensity_layer1(features)
        intensity = self.intensity_layer2(intensity)
        intensity = self.intensity_layer3(intensity)
        intensity = self.intensity_out(intensity)
        intensity = self.intensity_pred(intensity)
        intensity = intensity * self.intensity_scale
        offset = self.offset_layer1(features)
        offset = self.offset_layer2(offset)
        offset = self.offset_layer3(offset)
        offset = torch.tanh(offset) * 0.5
        return (intensity, offset)


LocNetSubPixel = FineLocNet
