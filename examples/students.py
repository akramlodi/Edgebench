"""Small student architectures for the distill command."""

from torch import nn


def image_cnn(shape, outputs, width=16):
    """Three strided convolution blocks for channel-first images."""
    layers, channels = [], shape[0]
    for out in (width, width * 2, width * 4):
        layers += [
            nn.Conv2d(channels, out, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out),
            nn.ReLU(),
        ]
        channels = out
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, outputs)
    )
