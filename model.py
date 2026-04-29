import torch
import torch.nn as nn
from torchsummary import summary


class GenreClassifierCNN(nn.Module):
    """
    A simple CNN for audio genre classification using mel spectrograms.
    Stacks 5 convolutional blocks (Conv -> BatchNorm -> ReLU -> MaxPool),
    followed by two fully connected layers with dropout regularization.
    """

    def __init__(self, num_classes=10):
        """
        Args:
            num_classes (int): Number of output classes.
        """
        super(GenreClassifierCNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(512)

        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        # Input size assumes mel spectrogram of shape (1, 128, 1293) after 5 pooling layers
        self.fc1 = nn.Linear(512 * 4 * 40, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.pool(self.relu(self.bn4(self.conv4(x))))
        x = self.pool(self.relu(self.bn5(self.conv5(x))))
        x = x.view(x.size(0), -1)  # Flatten spatial dimensions
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class ResidualBlock(nn.Module):
    """
    A basic residual block with two 3x3 convolutions and a skip connection.
    If the spatial dimensions or channel count change, a 1x1 downsample
    convolution is applied to the identity path.
    """

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        """
        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            stride (int): Stride for the first convolution (used for downsampling).
            downsample (nn.Module or None): Optional projection for the skip connection.
        """
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))  # BN before addition, ReLU after
        out = out + identity
        out = self.relu(out)
        return out


class ClassifierResNET(nn.Module):
    """
    A ResNet-style classifier for audio genre classification.
    Built from configurable residual blocks, ending with adaptive average pooling
    and a fully connected classification head.
    """

    def __init__(self, block, layers, num_classes=10):
        """
        Args:
            block (nn.Module): Residual block class to use (e.g., ResidualBlock).
            layers (list[int]): Number of residual blocks per stage (e.g., [2, 2, 2, 2, 2]).
            num_classes (int): Number of output classes.
        """
        super(ClassifierResNET, self).__init__()
        self.in_channels = 32

        # Initial feature extraction stem
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(2, 2)

        # Residual stages with progressive channel doubling
        self.layer1 = self._make_layer(block, 64, layers[0], stride=2)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride=1):
        """
        Builds a residual stage composed of multiple blocks.

        Args:
            block: Residual block class.
            out_channels (int): Output channel count for this stage.
            num_blocks (int): Number of residual blocks in this stage.
            stride (int): Stride for the first block (handles spatial downsampling).

        Returns:
            nn.Sequential: The assembled residual stage.
        """
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        layers = [block(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels

        for _ in range(1, num_blocks):
            layers.append(block(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


if __name__ == '__main__':
    x = torch.rand((1, 1, 128, 1293), dtype=torch.float32)
    model = ClassifierResNET(ResidualBlock, [2, 2, 2, 2, 2], num_classes=10)
    y = model(x)
    summary(model, (1, 128, 1293))