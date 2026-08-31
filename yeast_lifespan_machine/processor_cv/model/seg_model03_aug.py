import torch
import torch.nn as nn
import math
import albumentations as A
import cv2

# similar to 201 but predict all the 3 channels, line, area, and dot

frameSize = [1, 144, 144]
sampleSize = [1, 144, 144]
maskSize = [2, 144, 144]

img_aug = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.02,
            scale_limit=0.12,
            rotate_limit=9,
            p=0.75,
            border_mode=cv2.BORDER_REPLICATE,
        ),
        A.Resize(sampleSize[1], sampleSize[2]),
        A.Normalize(mean=[0.5], std=[1]),
    ],
    p=1,
)


def makeConvLayer(f1, f2, kw, dw, pw):
    layer = nn.Conv2d(f1, f2, (kw, kw), (dw, dw), (pw, pw))
    nl = kw * kw * f1
    layer.weight.data.normal_(0, math.sqrt(2.0 / nl))
    layer.bias.data.zero_()
    return layer


def makeDeConvLayer(f1, f2, kw, dw, pw):
    layer = nn.ConvTranspose2d(f1, f2, (kw, kw), (dw, dw), (pw, pw))
    nl = kw * kw * f1
    layer.weight.data.normal_(0, math.sqrt(2.0 / nl))
    layer.bias.data.zero_()
    return layer


class Concat(nn.Module):
    def __init__(self, m1, m2):
        super(Concat, self).__init__()
        self.m1 = m1
        self.m2 = m2

    def forward(self, x):
        x1 = self.m1(x)
        x2 = self.m2(x)
        return torch.cat([x1, x2], 1)


def Unet(n, inDim, nextDim):
    assert n > 0, "n must be greater than 0"
    module = nn.Sequential(
        makeConvLayer(inDim, nextDim, 3, 1, 1),
        nn.LeakyReLU(0.1),
        makeConvLayer(nextDim, nextDim, 1, 1, 0),
        nn.LeakyReLU(0.1),
        makeConvLayer(nextDim, nextDim, 3, 1, 1),
        nn.LeakyReLU(0.1),
    )

    nextBranch = nn.Sequential()
    nextBranch.add_module("p1", nn.MaxPool2d(2, 2))
    if n > 1:
        nextBranch.add_module("Unet", Unet(n - 1, nextDim, nextDim * 2))
    else:
        nextBranch.add_module("l1", makeConvLayer(nextDim, 2 * nextDim, 3, 1, 1))
        nextBranch.add_module("l2", nn.LeakyReLU(0.1))
        nextBranch.add_module("l3", makeConvLayer(2 * nextDim, 2 * nextDim, 1, 1, 0))
        nextBranch.add_module("l4", nn.LeakyReLU(0.1))
        nextBranch.add_module("l5", makeConvLayer(2 * nextDim, nextDim, 3, 1, 1))
        nextBranch.add_module("l6", nn.LeakyReLU(0.1))

    # nextBranch.add_module('u1', nn.UpsamplingBilinear2d(scale_factor = 2))
    # nextBranch.add_module('u1', nn.UpsamplingNearest2d(scale_factor = 2))
    nextBranch.add_module("u1", nn.Upsample(scale_factor=2, mode="nearest"))
    # this dropout appears to be essential for good performance
    nextBranch.add_module("d1", nn.Dropout(0.3))

    concat = Concat(nn.Dropout(0.3), nextBranch)

    module.add_module("c1", concat)
    module.add_module("cnv1", makeConvLayer(nextDim * 2, nextDim, 3, 1, 1))
    module.add_module("lky1", nn.LeakyReLU(0.1))
    module.add_module("cnv2", makeConvLayer(nextDim, inDim, 3, 1, 1))
    module.add_module("lky2", nn.LeakyReLU(0.1))

    return module


class Net(nn.Module):
    def __init__(self, n_input_channel):
        super(Net, self).__init__()

        self.model = nn.Sequential(
            makeConvLayer(n_input_channel, 16, 7, 1, 3),
            nn.MaxPool2d((2, 2), (2, 2)),
            nn.LeakyReLU(0.1, True),
            makeConvLayer(16, 32, 3, 1, 1),
            nn.LeakyReLU(0.1, True),
            makeConvLayer(32, 16, 3, 1, 1),
            nn.LeakyReLU(0.1, True),
            Unet(3, 16, 32),
            makeConvLayer(16, 32, 1, 1, 0),
            nn.LeakyReLU(0.1, True),
            Unet(3, 32, 64),
            makeConvLayer(32, 32, 1, 1, 0),
            nn.Dropout(0.3),
            makeDeConvLayer(32, 16, 2, 2, 0),
            nn.LeakyReLU(0.1, True),
            makeConvLayer(16, 16, 3, 1, 1),
            nn.LeakyReLU(0.1, True),
            makeConvLayer(16, 1, 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)
