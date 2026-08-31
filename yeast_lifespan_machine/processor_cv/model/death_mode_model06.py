import torch
import torch.nn as nn
import math
import torchvision.models as models
from yeast_lifespan_machine.processor_cv.script import img_aug
from yeast_lifespan_machine.processor_cv.script.layers import DilateModule, makeConvLayer1D, Sgate

# similar to 201 but predict all the 3 channels, line, area, and dot

frameSize = [1, 144, 144]
# sampleSize = [1, 48, 48]
sampleSize = [1, 72, 72]


def jitterFunc(srcWidth, srcHeight, outWidth, outHeight):
    return img_aug.getJDTransform3(
        srcWidth,
        srcHeight,
        outWidth,
        outHeight,
        0.9,
        1.1,
        0.9,
        1.1,
        False,
        math.pi / 10,
    )


def Dnet(n, inDim, nextDim, causal=False):
    assert n > 0, "n must be greater than 0"
    module = nn.Sequential()
    for i in range(n - 1):
        if causal:
            module.add_module(
                "di_" + str(i),
                DilateModule(inDim, nextDim, 3, 1, (2 * 2**i, 0), 2**i),
            )
        else:
            module.add_module(
                "di_" + str(i), DilateModule(inDim, nextDim, 3, 1, 2**i, 2**i)
            )
    return module


def ConvNet(num_input_channel, num_classes, net_type="res18", pretrained=False):
    if pretrained:
        NotImplementedError("Pretrained model not available")
    else:
        pretrained = None
    if net_type == "res18":
        model = models.resnet18(weights=pretrained)
    elif net_type == "res34":
        model = models.resnet34(weights=pretrained)
    elif net_type == "res50":
        model = models.resnet50(weights=pretrained)
    elif net_type == "res101":
        model = models.resnet101(weights=pretrained)
    elif net_type == "res152":
        model = models.resnet152(weights=pretrained)
    else:
        raise ValueError("Model type not defined " + net_type)

    model.conv1 = nn.Conv2d(
        num_input_channel, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    model.fc = nn.Linear(model.fc.weight.shape[1], num_classes)

    return model


class Net(nn.Module):
    # def __init__(self, num_input_channel, num_classes, net_type='res18'):
    # resnet34 appears to be quite stable < 8%
    # try 50
    def __init__(self, num_input_channel, num_classes, net_type="res34"):
        # def __init__(self, num_input_channel, num_classes, net_type='res50'):
        super(Net, self).__init__()
        # self.conv_net = ConvNet(1, 256, net_type)
        self.conv_net = ConvNet(1, 256, "res50")

        self.linear1 = nn.Linear(256, num_classes)

        self.dnet_module = nn.Sequential(
            Dnet(3, 256, 256),
            makeConvLayer1D(256, 256, 1, 1, 0),
            Sgate(),
            makeConvLayer1D(256, 256, 3, 1, 0),
            nn.MaxPool1d(2),
            Sgate(),
            makeConvLayer1D(256, 256, 3, 1, 0),
            Sgate(),
            makeConvLayer1D(256, 256, 3, 1, 0),
            nn.MaxPool1d(2),
            Sgate(),
            makeConvLayer1D(256, 256, 3, 1, 0),
            Sgate(),
            makeConvLayer1D(256, 256, 3, 1, 0),
            nn.MaxPool1d(2),
            Sgate(),
        )

    def forward(self, inputs):
        # convolutional output
        batch_size, seq_len, h, w = inputs.shape
        out = inputs.reshape(-1, 1, h, w)
        out = self.conv_net(out)
        out = out * torch.sigmoid(out)
        out = out.reshape(batch_size, seq_len, -1)
        out = out.permute(0, 2, 1)

        out = self.dnet_module(out)
        # out = self.dropout(out)
        # out = out.permute(0, 2, 1)
        # out = torch.max(out, dim=2)[0]
        out = torch.mean(out, dim=2)
        out = out.reshape(-1, 256)
        out = self.linear1(out)
        return out
