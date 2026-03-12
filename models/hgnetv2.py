# ------------------------------------------------------------------------
# Copyright (c) 2021 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# HGNetv2 backbone for RT-DETRv2.
# ------------------------------------------------------------------------

"""
HGNetv2 backbone module.
"""
from collections import OrderedDict
import torch.nn as nn
import torch
import torch.nn.functional as F
from torch import nn, Tensor
from typing import List


class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where batch statistics and affine parameters are fixed.
    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other models than torchvision.models.resnet[18,34,50,101]
    produce nans.
    """
    def __init__(self, n, eps=1e-5):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))
        self.eps = eps

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]
        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        # move reshapes to the beginning
        # to make it fuser-friendly
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = self.eps
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class HGNetv2(nn.Module):
    """
    HGNetv2 backbone for RT-DETRv2.
    Simplified version without external dependencies.
    """
    def __init__(self, name='X', use_lab=False, return_idx=[1, 2, 3], 
                 freeze_at=-1, freeze_norm=False, pretrained=False):
        super().__init__()
        self.use_lab = use_lab
        self.return_idx = return_idx

        stem_channels = {
            'L': [3, 32, 48],
            'X': [3, 32, 64],
            'H': [3, 48, 96]
        }[name]

        stage_config = {
            'L': {
                # in_channels, mid_channels, out_channels, num_blocks, downsample, light_block, kernel_size, layer_num
                "stage1": [48, 48, 128, 1, False, False, 3, 6],
                "stage2": [128, 96, 512, 1, True, False, 3, 6],
                "stage3": [512, 192, 1024, 3, True, True, 5, 6],
                "stage4": [1024, 384, 2048, 1, True, True, 5, 6],
            },
            'X': {
                "stage1": [64, 64, 128, 1, False, False, 3, 6],
                "stage2": [128, 128, 512, 2, True, False, 3, 6],
                "stage3": [512, 256, 1024, 5, True, True, 5, 6],
                "stage4": [1024, 512, 2048, 2, True, True, 5, 6],
            },
            'H': {
                "stage1": [96, 96, 192, 2, False, False, 3, 6],
                "stage2": [192, 192, 512, 3, True, False, 3, 6],
                "stage3": [512, 384, 1024, 6, True, True, 5, 6],
                "stage4": [1024, 768, 2048, 3, True, True, 5, 6],
            }
        }[name]

        self._out_strides = [4, 8, 16, 32]
        self._out_channels = [stage_config[k][2] for k in stage_config]

        # Stem
        self.stem = self._build_stem(stem_channels, use_lab)

        # Stages
        self.stages = nn.ModuleList()
        for i, k in enumerate(stage_config):
            in_channels, mid_channels, out_channels, block_num, downsample, light_block, kernel_size, layer_num = stage_config[k]
            self.stages.append(
                self._build_stage(in_channels, mid_channels, out_channels, block_num, i + 2, downsample, light_block, kernel_size, layer_num, use_lab)
            )

        self._init_weights()

        if freeze_at >= 0:
            self._freeze_parameters(self.stem)
            for i in range(min(freeze_at, 4)):
                self._freeze_parameters(self.stages[i])
        if freeze_norm:
            self._freeze_norm(self)
        if pretrained:
            print(f'Warning: pretrained weights not loaded for HGNetv2_{name}')

    def _build_stem(self, stem_channels, use_lab):
        """Build stem block."""
        modules = []
        # conv1_1: 3x3, stride 2
        modules.append(('conv1_1', nn.Conv2d(stem_channels[0], stem_channels[1], kernel_size=3, stride=2, padding=1, bias=False)))
        modules.append(('norm1_1', FrozenBatchNorm2d(stem_channels[1])))
        modules.append(('act1_1', nn.ReLU(inplace=True)))

        # conv1_2: 3x3, stride 1
        modules.append(('conv1_2', nn.Conv2d(stem_channels[1], stem_channels[1], kernel_size=3, stride=1, padding=1, bias=False)))
        modules.append(('norm1_2', FrozenBatchNorm2d(stem_channels[1])))
        modules.append(('act1_2', nn.ReLU(inplace=True)))

        # conv1_3: 3x3, stride 1
        modules.append(('conv1_3', nn.Conv2d(stem_channels[1], stem_channels[2], kernel_size=3, stride=1, padding=1, bias=False)))
        modules.append(('norm1_3', FrozenBatchNorm2d(stem_channels[2])))
        modules.append(('act1_3', nn.ReLU(inplace=True)))

        # maxpool
        modules.append(('pool', nn.MaxPool2d(kernel_size=3, stride=2, padding=1)))
        return nn.Sequential(OrderedDict(modules))

    def _build_conv_bn_act(self, in_channels, out_channels, kernel_size, stride, use_act, use_lab):
        """Build Conv-BN-Act block."""
        modules = []
        modules.append(('conv', nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=(kernel_size-1)//2, bias=False)))
        modules.append(('norm', FrozenBatchNorm2d(out_channels)))
        if use_act:
            modules.append(('act', nn.ReLU(inplace=True)))
        if use_lab:
            modules.append(('lab', self._build_learnable_affine()))
        return nn.Sequential(OrderedDict(modules))

    def _build_light_conv_bn_act(self, in_channels, out_channels, kernel_size, stride, use_lab):
        """Build LightConvBNAct block."""
        modules = []
        # conv1
        modules.append(('conv1', nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)))
        modules.append(('norm1', FrozenBatchNorm2d(out_channels)))
        # conv2 - depthwise convolution with proper padding
        modules.append(('conv2', nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, groups=out_channels, stride=1, padding=(kernel_size-1)//2, bias=False)))
        modules.append(('norm2', FrozenBatchNorm2d(out_channels)))
        if use_lab:
            modules.append(('lab', self._build_learnable_affine()))
        return nn.Sequential(OrderedDict(modules))

    def _build_learnable_affine(self):
        """Build learnable affine block."""
        return nn.Sequential(
            nn.Linear(1, 1, bias=False),
            nn.Linear(1, 1, bias=False)
        )

    def _build_hg_block(self, in_channels, mid_channels, out_channels, layer_num, identity, light_block, kernel_size, use_lab):
        """Build HG_Block."""
        layers = []
        block_type = self._build_light_conv_bn_act if light_block else self._build_conv_bn_act

        for i in range(layer_num):
            if light_block:
                layers.append(block_type(
                    in_channels=in_channels if i == 0 else mid_channels,
                    out_channels=mid_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    use_lab=use_lab
                ))
            else:
                layers.append(block_type(
                    in_channels=in_channels if i == 0 else mid_channels,
                    out_channels=mid_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    use_act=True,
                    use_lab=use_lab
                ))

        # Feature aggregation
        total_channels = in_channels + layer_num * mid_channels
        agg_squeeze = self._build_conv_bn_act(total_channels, out_channels // 2, kernel_size=1, stride=1, use_act=False, use_lab=use_lab)
        agg_excitation = self._build_conv_bn_act(out_channels // 2, out_channels, kernel_size=1, stride=1, use_act=True, use_lab=use_lab)

        # Create a proper module that can be used in Sequential
        class HGBlock(nn.Module):
            def __init__(self, layers, agg_squeeze, agg_excitation, identity):
                super().__init__()
                self.layers = nn.ModuleList(layers)
                self.agg_squeeze = agg_squeeze
                self.agg_excitation = agg_excitation
                self.identity = identity

            def forward(self, x):
                identity = x
                output = [x]
                for layer in self.layers:
                    x = layer(x)
                    output.append(x)
                x = torch.cat(output, dim=1)
                x = self.agg_excitation(self.agg_squeeze(x))
                if self.identity:
                    x = x + identity
                return x

        return HGBlock(layers, agg_squeeze, agg_excitation, identity)

    def _build_stage(self, in_channels, mid_channels, out_channels, block_num, stage_num, downsample, light_block, kernel_size, layer_num, use_lab):
        """Build HG_Stage."""
        modules = []

        if downsample:
            modules.append(('downsample', self._build_conv_bn_act(in_channels, in_channels, kernel_size=3, stride=2, use_act=False, use_lab=use_lab)))

        hg_blocks = []
        for i in range(block_num):
            hg_blocks.append(self._build_hg_block(
                in_channels=in_channels if i == 0 else out_channels,
                mid_channels=mid_channels,
                out_channels=out_channels,
                layer_num=layer_num,
                identity=False if i == 0 else True,
                light_block=light_block,
                kernel_size=kernel_size,
                use_lab=use_lab
            ))

        modules.append(('blocks', nn.Sequential(*hg_blocks)))

        return nn.Sequential(OrderedDict(modules))

    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def _freeze_parameters(self, m: nn.Module):
        """Freeze parameters."""
        for p in m.parameters():
            p.requires_grad = False

    def _freeze_norm(self, m: nn.Module):
        """Freeze BatchNorm."""
        for name, child in m.named_children():
            if isinstance(child, nn.BatchNorm2d):
                frozen_bn = FrozenBatchNorm2d(child.num_features)
                setattr(m, name, frozen_bn)

    def forward(self, x: Tensor) -> List[Tensor]:
        x = self.stem(x)
        outs = []
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            if idx in self.return_idx:
                outs.append(x)
        return outs
