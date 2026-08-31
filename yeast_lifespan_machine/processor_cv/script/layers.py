import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def gaussian_kernel(size, stdv):
    x = torch.arange(1, size + 1).float()
    x.add_(-math.ceil(size / 2))
    x.mul_(x)
    x = x.div_(-2 * stdv * stdv)
    x.exp_()
    x.div_(math.sqrt(2 * math.pi) * stdv)
    x.div_(x.sum())
    return x


class KLLoss(nn.Module):
    """loss function for budding event detection."""

    def __init__(self, size_average=True):
        super(KLLoss, self).__init__()
        self.size_average = size_average

    def forward(self, input, target):
        # print("input", input.shape)
        # print("target", input.shape, flush=True)
        effective_size = target.data.sum()
        if effective_size < 1:
            effective_size = 1

        loss = -(torch.log(input + 1e-12) * target).sum() / effective_size
        return loss


def makeConvLayer(f1, f2, kw, dw, pw):
    layer = nn.Conv2d(f1, f2, (kw, kw), (dw, dw), (pw, pw))
    nl = kw * kw * f1
    layer.weight.data.normal_(0, math.sqrt(2.0 / nl))
    layer.bias.data.zero_()
    return layer


def Mini_Unet(n, inDim, nextDim, mode="bilinear", dropout=0.1):
    assert n > 0, "n must be greater than 0"

    module_list = []
    next_branch_list = []
    next_branch_list.append(nn.MaxPool2d(2, 2))

    next_branch_list.append(makeConvLayer(inDim, nextDim, 3, 1, 1))
    next_branch_list.append(Sgate())
    next_branch_list.append(makeConvLayer(nextDim, nextDim, 1, 1, 0))
    next_branch_list.append(Sgate())
    if n > 1:
        next_branch_list.append(Mini_Unet(n - 1, nextDim, 2 * nextDim))
    next_branch_list.append(makeConvLayer(nextDim, inDim, 1, 1, 0))
    next_branch_list.append(Sgate())

    next_branch_list.append(Upsample(scale_factor=2, mode=mode))
    next_branch_list.append(nn.Dropout(dropout))

    next_branch = nn.Sequential(*next_branch_list)
    concat = Concat(nn.Dropout(dropout), next_branch)

    module_list.append(concat)
    module_list.append(makeConvLayer(inDim * 2, inDim, 3, 1, 1))
    next_branch_list.append(Sgate())
    return nn.Sequential(*module_list)


class GatedConv(nn.Module):
    def __init__(self, fin, num_depth):
        super(GatedConv, self).__init__()
        self.unet = Mini_Unet(num_depth, fin, 2 * fin)

    def forward(self, x):
        gate = torch.sigmoid(self.unet(x))
        out = x * gate
        return out


def makeDeConvLayer(f1, f2, kw, dw, pw):
    layer = nn.ConvTranspose2d(f1, f2, (kw, kw), (dw, dw), (pw, pw))
    nl = kw * kw * f1
    layer.weight.data.normal_(0, math.sqrt(2.0 / nl))
    layer.bias.data.zero_()
    return layer


def makeConvLayer1D(f1, f2, kw, dw, pw, dilation=1):
    layer = nn.Conv1d(f1, f2, kw, dw, pw, dilation=dilation)
    nl = kw * f1
    layer.weight.data.normal_(0, math.sqrt(2.0 / nl))
    layer.bias.data.zero_()
    return layer


class ResBlock_BottleNeck(nn.Module):
    def __init__(self, fin, drop=0.3):
        super(ResBlock_BottleNeck, self).__init__()
        self.conv1 = (makeConvLayer(fin, fin // 2, 3, 1, 1),)
        self.conv2 = (makeConvLayer(fin // 2, fin, 3, 1, 1),)
        self.dropout = nn.Dropout(drop)

    def forward(self, x):
        out = F.leaky_relu(x, 0.1)
        out = self.conv1(out)
        out = F.leaky_relu(out, 0.1)
        out = self.conv2(out)
        return out + self.dropout(x)


class ResBlock(nn.Module):
    def __init__(self, fin, drop=0.15):
        super(ResBlock, self).__init__()
        self.conv1 = makeConvLayer(fin, fin // 2, 3, 1, 1)
        self.conv2 = makeConvLayer(fin // 2, fin, 3, 1, 1)
        self.dropout = nn.Dropout(drop)

    def forward(self, x):
        out = F.leaky_relu(x, 0.1)
        out = self.conv1(out)
        out = F.leaky_relu(out, 0.1)
        out = self.conv2(out)
        return out + self.dropout(x)


class Concat(nn.Module):
    def __init__(self, m1, m2):
        super(Concat, self).__init__()
        self.m1 = m1
        self.m2 = m2

    def forward(self, x):
        x1 = self.m1.forward(x)
        x2 = self.m2.forward(x)
        return torch.cat([x1, x2], 1)


class Upsample(nn.Module):
    def __init__(self, scale_factor=2, mode="nearest"):
        super(Upsample, self).__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        return nn.functional.interpolate(
            x, scale_factor=self.scale_factor, mode=self.mode
        )


class Add(nn.Module):
    def __init__(self, m1, m2):
        super(Add, self).__init__()
        self.m1 = m1
        self.m2 = m2

    def forward(self, x):
        x1 = self.m1.forward(x)
        x2 = self.m2.forward(x)
        return x1 + x2


class Upsample1d(nn.Module):
    def __init__(self):
        super(Upsample1d, self).__init__()

    def forward(self, x):
        sz = list(x.size())
        x = x.reshape(*sz, 1)
        out = torch.cat([x, x], dim=3)
        return out.reshape(sz[0], sz[1], -1)


def Unet(n, inDim, nextDim, mode="bilinear", dropout=0.1):
    assert n > 0, "n must be greater than 0"
    module_list = [
        makeConvLayer(inDim, nextDim, 3, 1, 1),
        nn.LeakyReLU(0.1),
        makeConvLayer(nextDim, nextDim, 1, 1, 0),
        nn.LeakyReLU(0.1),
        makeConvLayer(nextDim, nextDim, 3, 1, 1),
        nn.LeakyReLU(0.1),
    ]

    next_branch_list = []
    next_branch_list.append(nn.MaxPool2d(2, 2))

    if n > 1:
        next_branch_list.append(Unet(n - 1, nextDim, nextDim * 2))
    else:
        next_branch_list.append(makeConvLayer(nextDim, 2 * nextDim, 3, 1, 1))
        next_branch_list.append(nn.LeakyReLU(0.1))
        next_branch_list.append(makeConvLayer(2 * nextDim, 2 * nextDim, 1, 1, 0))
        next_branch_list.append(nn.LeakyReLU(0.1))
        next_branch_list.append(makeConvLayer(2 * nextDim, nextDim, 3, 1, 1))
        next_branch_list.append(nn.LeakyReLU(0.1))

    next_branch_list.append(Upsample(scale_factor=2, mode=mode))
    next_branch_list.append(nn.Dropout(dropout))

    next_branch = nn.Sequential(*next_branch_list)
    concat = Concat(nn.Dropout(dropout), next_branch)

    module_list.append(concat)
    module_list.append(makeConvLayer(nextDim * 2, nextDim, 3, 1, 1))
    module_list.append(nn.LeakyReLU(0.1))
    module_list.append(makeConvLayer(nextDim, inDim, 3, 1, 1))
    module_list.append(nn.LeakyReLU(0.1))

    return nn.Sequential(*module_list)


def Unet1d(n, inDim, nextDim):
    assert n > 0, "n must be greater than 0"
    module_list = [
        makeConvLayer1D(inDim, nextDim, 3, 1, 1),
        nn.LeakyReLU(0.1),
        makeConvLayer1D(nextDim, inDim, 1, 1, 0),
        nn.LeakyReLU(0.1),
    ]

    next_branch_list = [nn.MaxPool1d(2)]
    if n > 1:
        next_branch_list.append(Unet1d(n - 1, inDim, nextDim))
    else:
        next_branch_list.append(makeConvLayer1D(inDim, nextDim, 3, 1, 1))
        next_branch_list.append(nn.LeakyReLU(0.1))
        next_branch_list.append(makeConvLayer1D(nextDim, inDim, 1, 1, 0))
        next_branch_list.append(nn.LeakyReLU(0.1))

    next_branch_list.append(Upsample1d())
    next_branch_list.append(nn.Dropout(0.1))
    next_branch = nn.Sequential(*next_branch_list)

    module_list.append(Add(nn.Dropout(0.1), next_branch))
    module_list.append(makeConvLayer1D(inDim, nextDim, 1, 1, 0))
    module_list.append(nn.LeakyReLU(0.1))
    module_list.append(makeConvLayer1D(nextDim, inDim, 3, 1, 1))
    module_list.append(nn.LeakyReLU(0.1))

    return nn.Sequential(*module_list)


class DilateModule(nn.Module):
    def __init__(self, f1, f2, kw, dw, pw, diw, dropout=0):
        super(DilateModule, self).__init__()
        if isinstance(pw, tuple):
            self.conv1 = makeConvLayer1D(f1, 2 * f2, kw, dw, 0, dilation=diw)
            self.pad = True
            self.left_pad, self.right_pad = pw
        else:
            self.pad = False
            self.conv1 = makeConvLayer1D(f1, 2 * f2, kw, dw, pw, dilation=diw)

        self.f1 = f1
        self.f2 = f2
        self.dropout = nn.Dropout(dropout)
        if f1 != f2:
            self.conv2 = makeConvLayer1D(f1, f2, 1, 1, 0)

    def forward(self, x):
        if self.pad:
            out = F.pad(x, (self.left_pad, self.right_pad), "constant", 0)
            conv1_out = self.conv1.forward(out)
        else:
            conv1_out = self.conv1.forward(x)
        out1 = F.sigmoid(conv1_out.narrow(1, 0, self.f2))
        out2 = F.tanh(conv1_out.narrow(1, self.f2, self.f2))
        out = out1 * out2
        if self.f1 == self.f2:
            out = self.dropout(x) + out
        else:
            out1 = self.conv2.forward(x)
            out1 = F.leaky_relu(out1, 0.1)
            out = self.dropout(out1) + out
        return out


class Padding(nn.Module):
    def __init__(self, pw):
        super(Padding, self).__init__()
        if isinstance(pw, tuple):
            self.left_pad, self.right_pad = pw
        else:
            self.left_pad = pw
            self.right_pad = pw

    def forward(self, x):
        print(self.left_pad)
        print(self.right_pad)
        print(x.size())
        out = F.pad(x, (self.left_pad, self.right_pad), "constant", 0)
        print(out.size())
        return out


def Dnet(n, inDim, nextDim, causal=False):
    assert n > 0, "n must be greater than 0"
    module_list = []
    for i in range(n - 1):
        if causal:
            module_list.append(DilateModule(inDim, nextDim, 3, 1, (2 * 2**i, 0), 2**i))
        else:
            module_list.append(DilateModule(inDim, nextDim, 3, 1, 2**i, 2**i))
    return nn.Sequential(*module_list)


class AttentionModule(nn.Module):
    """implmentation of the attention module."""

    def __init__(self, n_input_channel, key_len, value_len):
        super(AttentionModule, self).__init__()
        self.key_layer = makeConvLayer1D(n_input_channel, key_len, 1, 1, 0)
        self.query_layer = makeConvLayer1D(n_input_channel, key_len, 1, 1, 0)
        self.value_layer = makeConvLayer1D(n_input_channel, value_len, 1, 1, 0)

    def forward(self, x):
        key = torch.transpose(self.key_layer(x), 1, 2)
        query = self.query_layer(x)
        logits = torch.matmul(key, query)
        probs = F.softmax(logits, dim=1)
        values = self.value_layer(x)
        read = torch.matmul(values, probs)
        return torch.cat([x, read], 1)


class AttentionModule2(nn.Module):
    """implmentation of the attention module."""

    def __init__(self, n_input_channel, key_len, value_len, do_mask=False):
        super(AttentionModule2, self).__init__()
        self.key_layer = makeConvLayer1D(n_input_channel, key_len, 1, 1, 0)
        self.query_layer = makeConvLayer1D(n_input_channel, key_len, 1, 1, 0)
        self.value_layer = makeConvLayer1D(n_input_channel, value_len, 1, 1, 0)
        self.out_layer = makeConvLayer1D(value_len, n_input_channel, 1, 1, 0)
        self.do_mask = do_mask
        if self.do_mask:
            self.mask = nn.Parameter(data=torch.ByteTensor(), requires_grad=False)

    def forward(self, x):
        key = torch.transpose(self.key_layer(x), 1, 2)
        query = self.query_layer(x)
        logits = torch.matmul(key, query)
        sz = logits.size()
        if self.do_mask:
            mask = self.mask.data
            mask.resize_(sz[1], sz[2]).fill_(1)
            mask.triu_(1).view(1, sz[1], sz[2]).expand(sz)
            logits.data.masked_fill_(mask, -float("inf"))

        probs = F.softmax(logits.view(-1, sz[2])).view(sz)
        values = self.value_layer(x)
        read = torch.matmul(values, torch.transpose(probs, 1, 2))
        return F.leaky_relu(self.out_layer(read), 0.1) + x


class Attention2D(nn.Module):
    """implmentation of the attention module."""

    def __init__(self, n_input_channel, key_len, value_len, add=True):
        super(Attention2D, self).__init__()
        self.key_layer = makeConvLayer(n_input_channel, key_len, 1, 1, 0)
        self.query_layer = makeConvLayer(n_input_channel, key_len, 1, 1, 0)
        self.value_layer = makeConvLayer(n_input_channel, value_len, 1, 1, 0)
        self.out_layer = makeConvLayer(value_len, n_input_channel, 1, 1, 0)
        self.add = add
        if self.add and value_len != n_input_channel:
            raise ValueError("when add, input channel must equal value len")

    def forward(self, x):
        key = self.key_layer(x)
        sz = key.size()
        key = torch.transpose(key.view(sz[0], sz[1], -1), 1, 2)

        query = self.query_layer(x)
        query = query.view(sz[0], sz[1], -1)

        logits = torch.matmul(key, query)
        probs = F.softmax(logits, dim=1)

        values = self.value_layer(x)
        sz2 = values.size()
        values = values.view(sz2[0], sz2[1], -1)

        read = torch.matmul(values, probs).view(sz2)
        read = F.leaky_relu(read, 0.1)
        if self.add:
            return read + x
        else:
            return torch.cat([read + x], dim=1)


class Sgate(nn.Module):
    """sgate activation."""

    def __init__(self):
        super(Sgate, self).__init__()

    def forward(self, x):
        return x * F.sigmoid(x)


def rn(x):
    """implement the stacking of the channel in the relational reasoning paper.

    Args:
    x, input tensor of shape NCHW.
    Returs:
    A tensor of size NX(H*W*H*W)*C.
    """
    N, C, H, W = list(x.size())
    x_flat = x.view(N, C, -1).permute(0, 2, 1)
    x_i = x_flat.repeat(1, 1, H * W).view(N, -1, C)
    x_j = x_flat.repeat(1, H * W, 1)
    return torch.cat([x_i, x_j], 2)


class CausalConv1d(nn.Conv1d):
    """code from pytorch forums should use conv1d padding argument as tuple
    instead."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        dilation=1,
        groups=1,
        bias=True,
    ):
        super(CausalConv1d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        self.left_padding = dilation * (kernel_size - 1)

    def forward(self, input):
        x = F.pad(input.unsqueeze(2), (self.left_padding, 0, 0, 0)).squeeze(2)
        return super(CausalConv1d, self).forward(x)


class AgeLoss(nn.Module):
    """loss function for yeast age prediction."""

    def __init__(self, lam=0.3, detach=True, size_average=True):
        super(AgeLoss, self).__init__()
        self.size_average = size_average
        self.L1Loss = nn.L1Loss()
        self.lam = lam
        self.detach = detach

    def forward(self, input, target):
        effective_size = target.data.sum()
        if effective_size < 1:
            effective_size = 1

        l1 = self.L1Loss(input, target)
        if input.size(0) > 2:
            if self.detach:
                diff = input[:-1] - input[1:].detach()
            else:
                diff = input[:-1] - input[1:]
            mse = torch.sum(diff**2) / diff.numel()
            loss = (1 - self.lam) * l1 + self.lam * mse
        else:
            loss = l1

        return loss
