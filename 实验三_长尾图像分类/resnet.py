# -*- coding: utf-8 -*-
"""手写的 ResNet18（环境里没有 torchvision），可直接加载官方 ImageNet 权重。

结构与 torchvision.models.resnet18 一致，state_dict 可直接 load_state_dict(strict=True)。
"""
import os
import urllib.request
import torch
import torch.nn as nn

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights')
URL = 'https://download.pytorch.org/models/resnet18-f37072fd.pth'


def _conv_bn(ci, co, stride=1, k=3, p=1):
    return nn.Sequential(
        nn.Conv2d(ci, co, k, stride=stride, padding=p, bias=False),
        nn.BatchNorm2d(co),
        nn.ReLU(inplace=True),
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, ci, co, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(ci, co, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(co)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(co, co, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(co)
        self.downsample = None
        if stride != 1 or ci != co:
            self.downsample = nn.Sequential(
                nn.Conv2d(ci, co, 1, stride, bias=False), nn.BatchNorm2d(co))

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + idt)


class ResNet18(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make(64, 64, 2, 1)
        self.layer2 = self._make(64, 128, 2, 2)
        self.layer3 = self._make(128, 256, 2, 2)
        self.layer4 = self._make(256, 512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    @staticmethod
    def _make(ci, co, n, stride):
        blocks = [BasicBlock(ci, co, stride)]
        for _ in range(n - 1):
            blocks.append(BasicBlock(co, co, 1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.avgpool(x).flatten(1)


def load_pretrained():
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    p = os.path.join(WEIGHTS_DIR, 'resnet18.pth')
    if not os.path.exists(p):
        print('downloading resnet18 weights ...')
        urllib.request.urlretrieve(URL, p)
    m = ResNet18(num_classes=1000)
    sd = torch.load(p, map_location='cpu', weights_only=True)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.endswith('num_batches_tracked')]
    assert not bad, bad[:10]
    m.eval()
    return m
