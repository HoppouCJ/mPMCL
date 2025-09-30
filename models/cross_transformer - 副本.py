import PIL
import time, json
import torch
import torchvision
import torch.nn.functional as F
from einops import rearrange
from torch import nn
import torch.nn.init as init
from einops import rearrange, repeat
import collections
from collections import OrderedDict
from simple_tokenizer import SimpleTokenizer as _Tokenizer
from typing import Union, List
from packaging import version
from sklearn.decomposition import PCA
import numpy as np
# from CrosAttention1 import SA,SE
import math

_tokenizer = _Tokenizer()

class SE(nn.Module):

    def __init__(self, in_channels,para_tune=False,inter_channels=None, mode='embedded', dimension=2, bn_layer=True):
        super(SE, self).__init__()
        assert dimension in [1, 2, 3]
        if mode not in ['gaussian', 'embedded', 'dot', 'concatenate']:
            raise ValueError('`mode` must be one of `gaussian`, `embedded`, `dot` or `concatenate`')
        self.mode = mode
        self.dimension = dimension
        self.para_tune = para_tune
        self.in_channels = in_channels
        self.inter_channels = inter_channels

        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            if self.inter_channels == 0:
                self.inter_channels = 1

        # assign appropriate convolutional, max pool, and batch norm layers for different dimensions
        if dimension == 3:
            conv_nd = nn.Conv3d
            max_pool_layer = nn.MaxPool3d(kernel_size=(1, 2, 2))
            bn = nn.BatchNorm3d
        elif dimension == 2:
            conv_nd = nn.Conv2d
            max_pool_layer = nn.MaxPool2d(kernel_size=(2, 2))
            bn = nn.BatchNorm2d
        else:
            conv_nd = nn.Conv1d
            max_pool_layer = nn.MaxPool1d(kernel_size=(2))
            bn = nn.BatchNorm1d

        # function g in the paper which goes through conv. with kernel size 1
        self.g = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1)
        # add BatchNorm layer after the last conv layer
        if bn_layer:
            self.W_z = nn.Sequential(
                conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1),
                bn(self.in_channels)
            )
            # from section 4.1 of the paper, initializing params of BN ensures that the initial state of non-local block is identity mapping
            nn.init.constant_(self.W_z[1].weight, 0)
            nn.init.constant_(self.W_z[1].bias, 0)
        else:
            self.W_z = conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1)

            # from section 3.3 of the paper by initializing Wz to 0, this block can be inserted to any existing architecture
            nn.init.constant_(self.W_z.weight, 0)
            nn.init.constant_(self.W_z.bias, 0)

        # define theta and phi for all operations except gaussian
        if self.mode == "embedded" or self.mode == "dot" or self.mode == "concatenate":
            self.theta = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1)
            self.phi = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1)

        if self.mode == "concatenate":
            self.W_f = nn.Sequential(
                nn.Conv2d(in_channels=self.inter_channels * 2, out_channels=1, kernel_size=1),
                nn.ReLU()
            )

    def forward(self, x_thisBranch, x_otherBranch):
        #x_thisBranch for g and theta
        #x_otherBranch for phi
        """
        args
            x: (N, C, T, H, W) for dimension=3; (N, C, H, W) for dimension 2; (N, C, T) for dimension 1
        """
        # print(x_thisBranch.shape)

        batch_size = x_thisBranch.size(0)

        # (N, C, THW)
        # this reshaping and permutation is from the spacetime_nonlocal function in the original Caffe2 implementation
        g_x = self.g(x_thisBranch).view(batch_size, self.inter_channels, -1)
        # g_x = g_x.permute(0, 2, 1)

        if self.mode == "gaussian":
            theta_x = x_thisBranch.view(batch_size, self.in_channels, -1)
            phi_x = x_otherBranch.view(batch_size, self.in_channels, -1)
            theta_x = theta_x.permute(0, 2, 1)
            f = torch.matmul(theta_x, phi_x)

        elif self.mode == "embedded" or self.mode == "dot":
            theta_x = self.theta(x_thisBranch).view(batch_size, self.inter_channels, -1)
            theta_x = theta_x.permute(0, 2, 1)
            phi_x = self.phi(x_otherBranch).view(batch_size, self.inter_channels, -1)
            # phi_x = phi_x.permute(0, 2, 1)
            f = torch.matmul(phi_x, theta_x)

        # elif self.mode == "concatenate":
        else: #default as concatenate
            theta_x = self.theta(x_thisBranch).view(batch_size, self.inter_channels, -1, 1)
            phi_x = self.phi(x_otherBranch).view(batch_size, self.inter_channels, 1, -1)

            h = theta_x.size(2)
            w = phi_x.size(3)
            theta_x = theta_x.repeat(1, 1, 1, w)
            phi_x = phi_x.repeat(1, 1, h, 1)

            concat = torch.cat([theta_x, phi_x], dim=1)
            f = self.W_f(concat)
            f = f.view(f.size(0), f.size(2), f.size(3))

        if self.mode == "gaussian" or self.mode == "embedded":
            # a = 1
            f_div_C = F.softmax(f, dim=-1)
        elif self.mode == "dot" or self.mode == "concatenate":
            N = f.size(-1)  # number of position in x
            f_div_C = f / N

        y = torch.matmul(f_div_C, g_x)

        # contiguous here just allocates contiguous chunk of memory
        y = y.contiguous()
        y = y.view(batch_size, self.inter_channels, *x_thisBranch.size()[2:])
        W_y = self.W_z(y)
        # residual connection
        z = W_y + x_thisBranch
        if self.para_tune:
            z = x_thisBranch
        return z


class SA(nn.Module):

    def __init__(self, in_channels, inter_channels=None, mode='embedded',
                 dimension=2, bn_layer=True):
        super(SA, self).__init__()

        assert dimension in [1, 2, 3]

        if mode not in ['gaussian', 'embedded', 'dot', 'concatenate']:
            raise ValueError('`mode` must be one of `gaussian`, `embedded`, `dot` or `concatenate`')

        self.mode = mode
        self.dimension = dimension

        self.in_channels = in_channels
        self.inter_channels = inter_channels

        # the channel size is reduced to half inside the block
        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            if self.inter_channels == 0:
                self.inter_channels = 1

        # assign appropriate convolutional, max pool, and batch norm layers for different dimensions
        if dimension == 3:
            conv_nd = nn.Conv3d
            max_pool_layer = nn.MaxPool3d(kernel_size=(1, 2, 2))
            bn = nn.BatchNorm3d
        elif dimension == 2:
            conv_nd = nn.Conv2d
            max_pool_layer = nn.MaxPool2d(kernel_size=(2, 2))
            bn = nn.BatchNorm2d
        else:
            conv_nd = nn.Conv1d
            max_pool_layer = nn.MaxPool1d(kernel_size=(2))
            bn = nn.BatchNorm1d

        # function g in the paper which goes through conv. with kernel size 1
        self.g = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1)

        # add BatchNorm layer after the last conv layer
        if bn_layer:
            self.W_z = nn.Sequential(
                conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1),
                bn(self.in_channels)
            )
            # from section 4.1 of the paper, initializing params of BN ensures that the initial state of non-local block is identity mapping
            nn.init.constant_(self.W_z[1].weight, 0)
            nn.init.constant_(self.W_z[1].bias, 0)
        else:
            self.W_z = conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1)

            # from section 3.3 of the paper by initializing Wz to 0, this block can be inserted to any existing architecture
            nn.init.constant_(self.W_z.weight, 0)
            nn.init.constant_(self.W_z.bias, 0)

        # define theta and phi for all operations except gaussian
        if self.mode == "embedded" or self.mode == "dot" or self.mode == "concatenate":
            self.theta = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1)
            self.phi = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1)

        if self.mode == "concatenate":
            self.W_f = nn.Sequential(
                nn.Conv2d(in_channels=self.inter_channels * 2, out_channels=1, kernel_size=1),
                nn.ReLU()
            )

    def forward(self, x_thisBranch, x_otherBranch):

        batch_size = x_thisBranch.size(0)

        g_x = self.g(x_thisBranch).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)

        if self.mode == "gaussian":
            theta_x = x_thisBranch.view(batch_size, self.in_channels, -1)
            phi_x = x_otherBranch.view(batch_size, self.in_channels, -1)
            theta_x = theta_x.permute(0, 2, 1)
            f = torch.matmul(theta_x, phi_x)

        elif self.mode == "embedded" or self.mode == "dot":
            theta_x = self.theta(x_thisBranch).view(batch_size, self.inter_channels, -1)
            phi_x = self.phi(x_otherBranch).view(batch_size, self.inter_channels, -1)
            # theta_x = theta_x.permute(0, 2, 1)
            phi_x = phi_x.permute(0, 2, 1)
            f = torch.matmul(phi_x, theta_x)

        else: #default as concatenate
            theta_x = self.theta(x_thisBranch).view(batch_size, self.inter_channels, -1, 1)
            phi_x = self.phi(x_otherBranch).view(batch_size, self.inter_channels, 1, -1)

            h = theta_x.size(2)
            w = phi_x.size(3)
            theta_x = theta_x.repeat(1, 1, 1, w)
            phi_x = phi_x.repeat(1, 1, h, 1)

            concat = torch.cat([theta_x, phi_x], dim=1)
            f = self.W_f(concat)
            f = f.view(f.size(0), f.size(2), f.size(3))

        if self.mode == "gaussian" or self.mode == "embedded":
            f_div_C = F.softmax(f, dim=-1)
        elif self.mode == "dot" or self.mode == "concatenate":
            N = f.size(-1)  # number of position in x
            f_div_C = f / N

        y = torch.matmul(f_div_C, g_x)

        # contiguous here just allocates contiguous chunk of memory
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x_thisBranch.size()[2:])

        W_y = self.W_z(y)
        # residual connection
        z = W_y + x_thisBranch

        return z

class ECABlock(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super(ECABlock, self).__init__()
        kernel_size = int(abs((math.log(channels, 2) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        v = self.avg_pool(x)
        v1= self.max_pool(x)
        v = v+v1
        v = self.conv(v.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        v = self.sigmoid(v)
        return x * v


class SpatialAttentionModule(nn.Module):
    def __init__(self):
        super(SpatialAttentionModule, self).__init__()
        self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b,c,h,w = x.size()
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avgout, maxout], dim=1)
        out = self.sigmoid(self.conv2d(out))
        y = torch.ones(size=(b,c,h,w),dtype=torch.float32).cuda()
        z = torch.zeros(size=(b,c,h,w),dtype=torch.float32).cuda()
        beta = 0.2
        # change the value of beta to acquire best results
        out = torch.where(out.data>=beta,out,z)
        # print(out.grad)

        return out
class EFR(nn.Module):
    def __init__(self, channel):
        super(EFR, self).__init__()
        self.spatial_attention = SpatialAttentionModule()
        self.eca = ECABlock(channel)

    def forward(self, x):
        out = self.eca(x)
        out = self.spatial_attention(out) * out
        return out
def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1, groups=1):
    """standard convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                     padding=padding, dilation=dilation, groups=groups, bias=False)
class PyConv(nn.Module):

    def __init__(self, inplans, planes,  pyconv_kernels=[1, 3, 5], stride=1, pyconv_groups=[1, 4, 8]):
        super(PyConv, self).__init__()
        self.conv2_1 = conv(inplans, planes // 4, kernel_size=pyconv_kernels[0], padding=pyconv_kernels[0] // 2,
                            stride=stride, groups=pyconv_groups[0])

        self.conv2_2 = conv(inplans, planes // 4, kernel_size=pyconv_kernels[1], padding=pyconv_kernels[1] // 2,
                            stride=stride, groups=pyconv_groups[1])
        self.conv2_3 = conv(inplans, planes // 2, kernel_size=pyconv_kernels[2], padding=pyconv_kernels[2] // 2,
                            stride=stride, groups=pyconv_groups[2])
        self.channelspatialselayer1 = EFR(channel=64)
        self.channelspatialselayer2 = EFR(channel=64)
        self.channelspatialselayer3 = EFR(channel=128)
    def forward(self, x):
        x1 = self.conv2_1(x)
        x2 = self.conv2_2(x)
        x3 = self.conv2_3(x)
        x1 = self.channelspatialselayer1(x1)
        x2 = self.channelspatialselayer2(x2)
        x3 = self.channelspatialselayer3(x3)
        return torch.cat((x1,x2,x3), dim=1)
    
def _weights_init(m):
    classname = m.__class__.__name__
    #print(classname)
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv3d):
        init.kaiming_normal_(m.weight)

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x

# 等于 PreNorm
class LayerNormalize(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)
def get_pyconv(inplans, planes, pyconv_kernels, stride=1, pyconv_groups=[1]):
    return PyConv(inplans, planes, pyconv_kernels=pyconv_kernels, stride=stride, pyconv_groups=pyconv_groups)

# 等于 FeedForward
class MLP_Block(nn.Module):
    def __init__(self, dim, hidden_dim, out,dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out),
            nn.Dropout(dropout)
            # nn.Linear(dim, hidden_dim),
            # nn.BatchNorm1d(hidden_dim),
            # nn.ReLU(inplace=True), # first layer
            # nn.Linear(hidden_dim, hidden_dim, bias=False),
            # nn.BatchNorm1d(hidden_dim),
            # nn.ReLU(inplace=True),
            # nn.Linear(hidden_dim, dim),
            # nn.BatchNorm1d(dim, affine=False)
        )

    def forward(self, x):
        return self.net(x)
    
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (batch_size, in_channels, height, width)
        x = self.proj(x)  # (batch_size, embed_dim, height//patch_size, width//patch_size)
        x = x.flatten(2).transpose(1, 2)  # (batch_size, num_patches, embed_dim)
        x = self.norm(x)
        return x
    
class LocalEnhance(nn.Module):
    def __init__(self, dim, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim, padding=kernel_size // 2)  # 深度可分离卷积
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # x: (batch_size, num_patches, embed_dim)
        x = x.transpose(1, 2)  # 转换为 (batch_size, embed_dim, num_patches)
        x = self.conv(x)  # 局部卷积
        x = x.transpose(1, 2)  # 恢复为 (batch_size, num_patches, embed_dim)
        x = self.norm(x)
        return x
    

# Squeeze-and-Excitation (SE) Module
class SELayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y
class CrossAttention(nn.Module):
    def __init__(self, q_dim, kv_dim, dim, heads, droupout=0.1) -> None:
        '''
            给定q和kv, 利用attention的方式返回对q的新空间编码new_q
            其中q的输入维度为(batch, seq, q_dim), 最终输出维度为(batch, seq, dim)
        '''
        super().__init__()
        self.heads = heads
        self.scale = kv_dim ** -0.5 #1/sqrt(dim)

        self.to_q = nn.Linear(q_dim, dim, bias=True) # dim = heads * per_dim
        self.to_k = nn.Linear(kv_dim, dim, bias=True)
        self.to_v = nn.Linear(kv_dim, dim, bias=True)

        self.nn1 = nn.Linear(dim, dim)
        self.do1 = nn.Dropout(droupout)



    def forward(self, x, y, mask=None):
        # x shape is (batch, seq1, q_dim)
        # y shape is (batch, seq2, kv_dim)
        b, n, _, h = *x.shape, self.heads
        by, ny, _, hy= *x.shape, self.heads
        assert b == by

        # q,k,v获取
        qheads, kheads, vheads = self.to_q(x), self.to_k(y), self.to_v(y) # qheads,kvheads shape all is (batch, seq, dim)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (qheads, kheads, vheads))  # split into multi head attentions
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        mask_value = -torch.finfo(dots.dtype).max

        if mask is not None:
            mask = F.pad(mask.flatten(1), (1, 0), value=True)
            assert mask.shape[-1] == dots.shape[-1], 'mask has incorrect dimensions'
            mask = mask[:, None, :] * mask[:, :, None]
            dots.masked_fill_(~mask, float('-inf'))
            del mask

        attn = dots.softmax(dim=-1)  # follow the softmax,q,d,v equation in the paper

        out = torch.einsum('bhij,bhjd->bhid', attn, v)  # product of v times whatever inside softmax
        out = rearrange(out, 'b h n d -> b n (h d)')  # concat heads into one matrix, ready for next encoder block
        out = self.nn1(out)
        out = self.do1(out) # (batch, seq1, dim)
        return out

class ConvEmbed(nn.Module):
    """
    Convolutional embedding layer for ViT.
    """
    def __init__(self, in_channels, embed_dim, patch_size):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: [batch, in_channels, height, width]
        x = self.conv(x)  # [batch, embed_dim, height/patch_size, width/patch_size]
        x = rearrange(x, 'b c h w -> b (h w) c')  # [batch, num_patches, embed_dim]
        x = self.norm(x)
        return x

class Attention(nn.Module):

    def __init__(self, dim, heads, dim_heads, dropout):
        super().__init__()
        inner_dim = dim_heads * heads
        self.heads = heads
        self.scale = dim_heads ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x, mask = None):
        # x:[b,n,dim]
        b, n, _, h = *x.shape, self.heads

        # get qkv tuple:([b,n,head_num*head_dim],[...],[...])
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        # split q,k,v from [b,n,head_num*head_dim] -> [b,head_num,n,head_dim]
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), qkv)

        # transpose(k) * q / sqrt(head_dim) -> [b,head_num,n,n]
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        mask_value = -torch.finfo(dots.dtype).max

        # mask value: -inf
        if mask is not None:
            mask = F.pad(mask.flatten(1), (1, 0), value = True)
            assert mask.shape[-1] == dots.shape[-1], 'mask has incorrect dimensions'
            mask = mask[:, None, :] * mask[:, :, None]
            dots.masked_fill_(~mask, mask_value)
            del mask

        # softmax normalization -> attention matrix
        attn = dots.softmax(dim=-1)
        # value * attention matrix -> output
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        # cat all output -> [b, n, head_num*head_dim]
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out
def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
    """
    Returns the tokenized representation of given input string(s)

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize

    context_length : int
        The context length to use; all CLIP models use 77 as the context length

    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
    """
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if version.parse(torch.__version__) < version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result

class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)
class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head) # 多头注意力
        self.ln_1 = LayerNorm(d_model) # 层归一化
        self.mlp = nn.Sequential(OrderedDict([ # FeedForward 
            ("c_fc", nn.Linear(d_model, d_model * 4)), # 经过第一层线性变换，维度扩大4倍
            ("gelu", QuickGELU()), # GLUE激活函数的快速实现版本
            ("c_proj", nn.Linear(d_model * 4, d_model)) # 最后经过第二层线性变换（c_proj）将维度缩小回d_model
        ])) # 这种设计可以增加模型的表示能力，使得模型能够学习更复杂的函数映射关系。
        self.ln_2 = LayerNorm(d_model) # 层归一化
        self.attn_mask = attn_mask # attention 中使用的mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))# LayerNorm->MultiHead self-attention->残差连接
        x = x + self.mlp(self.ln_2(x))# LayerNorm->FeedForward->残差连接
        return x
    

# class Transformer(nn.Module):
#     def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
#         super().__init__()
#         self.width = width
#         self.layers = layers
#         # layers个ResidualAttentionBlock串联
#         self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

#     def forward(self, x: torch.Tensor):
#         return self.resblocks(x)
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_heads, mlp_dim, dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(LayerNormalize(dim, Attention(dim, heads=heads, dim_heads=dim_heads, dropout=dropout))),
                # Residual(LayerNormalize(dim, MLP_Block(dim, mlp_dim, dropout=dropout)))
                Residual(LayerNormalize(dim, MLP_Block(dim, mlp_dim, dim,dropout=dropout)))
            ]))

    def forward(self, x, mask=None):
        for attention, mlp in self.layers:
            x = attention(x, mask=mask)  # go to attention
            x = mlp(x)  # go to MLP_Block
        return x

class SpatialEnhanceModule(nn.Module):
    def __init__(self, inter_channels, ratio):
        super(SpatialEnhanceModule, self).__init__()
        self.inter_channels = inter_channels
        self.ratio = ratio
        self.T5 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=self.inter_channels, kernel_size=1),
            nn.BatchNorm2d(self.inter_channels),
            nn.Sigmoid()
        )  # 用于处理HSI的模块
        self.T6 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=self.inter_channels, kernel_size=1),
            # nn.MaxPool2d(kernel_size=2, stride=2, padding=1),
            nn.BatchNorm2d(self.inter_channels),
            nn.Sigmoid()
        )  # 用于处理LiDAR的模块

        # 降维和融合后的通道数
        self.dim_reduce1 = nn.Conv1d(
                in_channels=7 * 7 ,
                out_channels=1,
                kernel_size=1,
                bias=False,
            )
        self.attention_layer = nn.MultiheadAttention(embed_dim=inter_channels, num_heads=2,dropout=0.1)

        # 多尺度卷积
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=1),  # 简单的1x1卷积
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv3x3 = nn.Conv2d(16, 8, kernel_size=3, padding=1)  # 3x3卷积
 # 5x5卷积

    def forward(self, data1, data2):  # data1: HSI, data2: LiDAR 64*32*7*7
        batch_size = data1.size(0)
        
        # 提取HSI和LiDAR特征
        t1 = self.T5(data1).view(batch_size, self.inter_channels, -1)  #128*16*49
        t2 = self.T6(data2).view(batch_size, self.inter_channels, -1)

        # 转置和计算相似性矩阵
        t1 = t1.permute(0, 2, 1) #128*49*16
        # Affinity_M = torch.matmul(t1, t2)  # 计算相似性矩阵
        # Affinity_M = Affinity_M.permute(0, 2, 1)  # B*HW*TF --> B*TF*HW 128*49*49
        
        # # 降维操作：从 B*TF*HW --> B*1*HW
        # Affinity_M = self.dim_reduce1(Affinity_M)
        
        # # 将Affinity_M恢复成原图的空间尺寸
        # Affinity_M = Affinity_M.view(batch_size, 1, data1.size(2), data1.size(3))
        
        # 融合操作：利用注意力机制来增强相似性矩阵
        # 这里的Attention机制将HSI和LiDAR特征之间的关系进行建模
        t1 = t1.permute(1, 0, 2)
        t2 = t2.permute(2,0,1)
        t1_attention, _ = self.attention_layer(t1, t2, t2)
        # print(t1_attention.shape)#49*128*16
        # 多尺度卷积特征
        t1_attention = t1_attention.view(batch_size,16,data1.size(2),data1.size(3))
        # t1_attention = torch.exp(t1_attention)
        # t1_attention = t1_attention*10
        multi_scale_features = self.conv1x1(t1_attention)
        # multi_scale_features = torch.cat([
        #     self.conv1x1(t1_attention),  # 1x1卷积
        #     self.conv3x3(t1_attention),  # 3x3卷积
        #     self.conv5x5(t1_attention)   # 5x5卷积
        # ], dim=1)  # 将不同尺度的特征拼接起来
        # convt1 = self.conv1x1(t1_attention)
        # print(convt1.shape)
        # 对拼接的特征应用ReLU激活函数
        # multi_scale_features = F.relu(multi_scale_features)
        # print(multi_scale_features.shape)
        # 最终的特征融合
        # 利用Affinity_M来加权融合HSI和LiDAR特征
        # fused_features1 = data1 * Affinity_M.expand_as(data1)
        fused_features2 = multi_scale_features + data1

        return fused_features2
        # return fused_features2
    
class SpectralEnhanceModule(nn.Module):
    def __init__(self, ratio):
        super(SpectralEnhanceModule, self).__init__()
        self.ratio = ratio
        self.T7 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=1),
            # nn.MaxPool2d(kernel_size=2, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.Sigmoid()
        )  # 用于处理HSI的模块
        self.T8 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=1),
            # nn.MaxPool2d(kernel_size=2, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.Sigmoid()
        )  # 用于处理LiDAR的模块

        # 降维和融合后的通道数
        self.dim_reduce2 = nn.Sequential(
            nn.Conv1d(
                in_channels=32,
                out_channels=1,
                kernel_size=1,
                bias=False,
            ),
        )
        self.attention_layer = nn.MultiheadAttention(embed_dim=32, num_heads=2,dropout=0.1)

        # 多尺度卷积
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(32, 128, kernel_size=1),  # 简单的1x1卷积
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 32, kernel_size=1),  # 简单的1x1卷积
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv3x3 = nn.Conv2d(32, 8, kernel_size=3, padding=1)  # 3x3卷积
        self.conv5x5 = nn.Conv2d(32, 8, kernel_size=5, padding=2)  # 5x5卷积

    def forward(self, data1, data2):  # data1: HSI, data2: LiDAR 64*32*7*7
        batch_size = data1.size(0)
        
        # 提取HSI和LiDAR特征
        t1 = self.T7(data1).view(batch_size, 32, -1)  #128*16*49
        t2 = self.T8(data2).view(batch_size, 32, -1)

        # 转置和计算相似性矩阵
        t2 = t2.permute(0, 2, 1) #128*49*16
        Affinity_M = torch.matmul(t1, t2)  # 计算相似性矩阵
        Affinity_M = Affinity_M.permute(0, 2, 1)  # B*HW*TF --> B*TF*HW 128*49*49
        
        # 降维操作：从 B*TF*HW --> B*1*HW
        Affinity_M = self.dim_reduce2(Affinity_M)
        
        # 将Affinity_M恢复成原图的空间尺寸
        Affinity_M = Affinity_M.view(batch_size, data1.size(1), 1, 1)
        
        # 融合操作：利用注意力机制来增强相似性矩阵
        # 这里的Attention机制将HSI和LiDAR特征之间的关系进行建模
        t2 = t2.permute(1, 0, 2)
        t1 = t1.permute(2, 0, 1)
        # print(t2.shape,t1.shape)
        t1_attention, _ = self.attention_layer(t1, t2, t2)
        # print(t1_attention.shape)#49*128*16
        # 多尺度卷积特征
        t1_attention = t1_attention.view(batch_size,32,data1.size(2),data1.size(3))
        # t1_attention = torch.exp(t1_attention)
        # t1_attention = t1_attention*10
        multi_scale_features = self.conv1x1(t1_attention)

        # multi_scale_features = torch.cat([
        #     self.conv1x1(t1_attention),  # 1x1卷积
        #     self.conv3x3(t1_attention),  # 3x3卷积
        #     self.conv5x5(t1_attention)   # 5x5卷积
        # ], dim=1)  # 将不同尺度的特征拼接起来
        # convt1 = self.conv1x1(t1_attention)
        # print(convt1.shape)
        # 对拼接的特征应用ReLU激活函数
        # multi_scale_features = F.relu(multi_scale_features)
        # print(multi_scale_features.shape)
        # 最终的特征融合
        # 利用Affinity_M来加权融合HSI和LiDAR特征
        # fused_features1 = data1 * Affinity_M.expand_as(data1)
        fused_features2 = data1 + multi_scale_features
        # print(data1 * Affinity_M.expand_as(data1))
        # print(multi_scale_features)
        # fused_features =  multi_scale_features

        return fused_features2
        # return fused_features2

class HSINet(nn.Module):
    def __init__(self, params):
        super(HSINet, self).__init__()
        self.params = params
        net_params = params['net']
        data_params = params['data']

        num_classes = data_params.get("num_classes", 15)
        patch_size = data_params.get("patch_size", 13)
        self.spectral_size = data_params.get("spectral_size", 200)
        self.ratio = data_params.get("ratio", 0.5)
        self.spe_ratio = data_params.get("spe_ratio", 1)

        depth = net_params.get("depth", 1)
        heads = net_params.get("heads", 8)  
        mlp_dim = net_params.get("mlp_dim", 170)
        dropout = net_params.get("dropout", 0)
        embed_dim = net_params.get("embed_dim", 100)
        self.context_length = net_params.get("context_length", 77)
        vocab_size = data_params.get("vocab_size", 50000)

        transformer_width = net_params.get("transformer_width", 120)
        
        conv2d_out = 64
        dim = net_params.get("dim", 16)
        dim_heads = dim
        mlp_head_dim = dim
        self.image_size = patch_size * patch_size
       

        self.pixel_patch_embedding = nn.Linear(self.spectral_size, dim)
        # self.local_VIT = LocalViT(patchsize=7, in_channels=32, num_classes=num_classes, embed_dim=dim, depth=depth, heads=heads, mlp_dim=mlp_dim, dropout=dropout)
        self.local_trans_pixel = Transformer(dim=dim, depth=depth, heads=heads, dim_heads=dim_heads, mlp_dim=mlp_dim, dropout=dropout)
        # self.local_trans_pixel_C = CrossTransformer(dim=dim, depth=depth, heads=heads, dim_heads=dim_heads, mlp_dim=mlp_dim, dropout=dropout)
        # self.trans_text = Transformer(width = transformer_width, layers = transformer_layers, heads = transformer_heads, attn_mask = self.build_attention_mask())
        self.new_image_size = self.image_size
        self.pixel_pos_embedding = nn.Parameter(torch.randn(1, self.new_image_size+1, dim))
        self.pixel_pos_scale = nn.Parameter(torch.ones(1)*0.01)
        self.patch_embed = PatchEmbedding(self.image_size, patch_size, embed_dim)
        self.conv2d_features = nn.Sequential(
            nn.Conv2d(in_channels=self.spectral_size, out_channels=conv2d_out, kernel_size=(3, 3), padding=(1,1)),
            nn.BatchNorm2d(conv2d_out),
            nn.ReLU(),
            # featuremap 是在这之后加一层channel上的压缩
            nn.Conv2d(in_channels=conv2d_out,out_channels=dim,kernel_size=1,stride=1),
            nn.BatchNorm2d(dim),
            nn.ReLU()
        )

        self.cls_token_pixel = nn.Parameter(torch.randn(1, 1, dim))
        self.to_latent_pixel = nn.Identity()

        self.mlp_head =nn.Linear(dim, num_classes)
        torch.nn.init.xavier_uniform_(self.mlp_head.weight)
        torch.nn.init.normal_(self.mlp_head.bias, std=1e-6)
        self.dropout = nn.Dropout(0.1)
      
        mlp_dim1 = mlp_head_dim 
        mlp_dim2 = mlp_dim1 *2
        
        dim_num = 64
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)
        self.classifier_mlp = nn.Sequential(
            nn.Linear(mlp_dim1, mlp_dim2),
            nn.BatchNorm1d(mlp_dim2),
            # nn.Dropout(0.1),
            nn.ReLU(),
            # nn.Linear(mlp_dim2, mlp_dim2),
            # nn.BatchNorm1d(mlp_dim2),
            # nn.Dropout(0.1),
            # nn.ReLU(),
            nn.Linear(mlp_dim2, num_classes),
        )
        
        self.ratio = data_params.get("ratio", 0.5)
        self.pca = data_params.get("pca", 100)
        self.planes_a = [64,128, 32]
        self.planes_b = [8, 16, 32]
        self.inter_channels = self.planes_a[-1]//2
        self.in_channels2 = self.planes_b[-1]
        self.inter_channels2 = self.planes_a[-1]
        FM = 32
        self.conv1_a = nn.Sequential(nn.Conv2d(self.pca, self.planes_a[0], kernel_size=3, padding=1, bias=True),
                                     nn.BatchNorm2d(self.planes_a[0]),
                                     nn.ReLU(inplace=True))
        # self.conv1 = nn.Sequential(
        #     nn.Conv2d(in_channels = self.pca,out_channels = FM,kernel_size = 3,stride = 1,padding = 1),
        #     nn.BatchNorm2d(FM),
        #     nn.LeakyReLU(),
        #     nn.MaxPool2d(kernel_size=2),
        #     # nn.Dropout(0.5),
        # )
        # # For image b (7×7×input_channels2) --> (7×7×planes_b[0])
        self.conv1_b = nn.Sequential(nn.Conv2d(1, self.planes_b[0], kernel_size=3, padding=1, bias=True),
                                     nn.BatchNorm2d(self.planes_b[0]),
                                     nn.ReLU(inplace=True))
        # self.conv4 = nn.Sequential(
        #     nn.Conv2d(1,FM,3,1,1,),
        #     nn.BatchNorm2d(FM),
        #     nn.LeakyReLU(),
        #     nn.MaxPool2d(kernel_size=2),
        # )

        # # For image a (7×7×planes_a[0]) --> (7×7×planes_a[1])
        self.conv2_a = nn.Sequential(nn.Conv2d(self.planes_a[0], self.planes_a[1], kernel_size=3, padding=1, bias=True),
                                     nn.BatchNorm2d(self.planes_a[1]),
                                     nn.ReLU(inplace=True)
                                     ) 
        # self.conv2 = nn.Sequential(
        #     nn.Conv2d(32, FM*2, 3, 1, 1),
        #     nn.BatchNorm2d(FM*2),
        #     nn.LeakyReLU(),
        #     nn.MaxPool2d(2),
        #     nn.Dropout(0.5),
        # )          
        # # For image b (7×7×planes_b[0]) --> (7×7×planes_b[1])
        self.conv2_b = nn.Sequential(nn.Conv2d(self.planes_b[0], self.planes_b[1], kernel_size=3, padding=1, bias=True),
                                     nn.BatchNorm2d(self.planes_b[1]),
                                     nn.ReLU(inplace=True)
                                     )
        # self.conv5 = nn.Sequential(
        #     nn.Conv2d(FM, FM*2, 3, 1, 1),
        #     nn.BatchNorm2d(FM*2),
        #     nn.LeakyReLU(),
        #     nn.MaxPool2d(2),
        #     nn.Dropout(0.5),
        # )
        # # For image a (7×7×planes_a[1]) --> (7×7×planes_a[2])
        self.conv3_a = nn.Sequential(nn.Conv2d(self.planes_a[1], self.planes_a[2], kernel_size=3, padding=1, bias=True),
                                     nn.BatchNorm2d(self.planes_a[2]),
                                     nn.ReLU(inplace=True) 
                                    )
        # self.conv3 = nn.Sequential(
        #     get_pyconv(inplans=FM*2, planes=FM*4, pyconv_kernels=[3, 5, 7], stride=1, pyconv_groups=[1, 4, 8]),
        #     nn.BatchNorm2d(FM*4),
        #     nn.LeakyReLU(),
        #     nn.MaxPool2d(kernel_size=2),
        #     nn.Dropout(0.5),
        #     )
        # # For image b (7×7×planes_b[1]) --> (7×7×planes_b[2])
        self.conv3_b = nn.Sequential(nn.Conv2d(self.planes_b[1], self.planes_b[2], kernel_size=3, padding=1, bias=True),
                                     nn.BatchNorm2d(self.planes_b[2]),
                                     nn.ReLU(inplace=True))
        # self.conv6 = nn.Sequential(
        #     get_pyconv(inplans=FM * 2, planes=FM * 4, pyconv_kernels=[3, 5, 7], stride=1, pyconv_groups=[1, 4, 8]),
        #     nn.BatchNorm2d(FM * 4),
        #     nn.LeakyReLU(),
        #     nn.MaxPool2d(kernel_size=2),
        #     nn.Dropout(0.5),
        # )
        self.sa = SA(in_channels=FM*2)
        self.se = SE(in_channels=FM*2,para_tune=True)

        # self.T1 = nn.Sequential(
        #     nn.Conv2d(in_channels=self.planes_a[-1], out_channels=64, kernel_size=1),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        #     nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2),    # 输出大小：64x16x2x2
        #     nn.BatchNorm2d(32),
        #     nn.ReLU(),
        #     nn.ConvTranspose2d(32, self.inter_channels, kernel_size=1, stride=1),     # 输出大小：64x1x7x7
        #     nn.BatchNorm2d(self.inter_channels),
        #     # nn.Dropout(0.1),
        #     nn.ReLU(),
        #         )
        # self.T2 = nn.Sequential(
        #      nn.Conv2d(in_channels=self.planes_b[-1], out_channels=64, kernel_size=1),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        #     nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2),    # 输出大小：64x16x2x2
        #     nn.BatchNorm2d(32),
        #     nn.ReLU(),
        #     nn.ConvTranspose2d(32, self.inter_channels, kernel_size=1, stride=1),     # 输出大小：64x1x7x7
        #     nn.BatchNorm2d(self.inter_channels),
        #     # nn.Dropout(0.1),
        #     nn.ReLU(),
        # )
        # self.T3 = nn.Sequential(
        #     nn.Conv2d(in_channels=self.in_channels2, out_channels=64, kernel_size=1),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        #     nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2),    # 输出大小：64x16x2x2
        #     nn.BatchNorm2d(32),
        #     nn.ReLU(),
        #     nn.ConvTranspose2d(32, 32, kernel_size=1, stride=1),     # 输出大小：64x1x7x7
        #     nn.BatchNorm2d(32),
        #     # nn.Dropout(0.1),
        #     nn.ReLU(),
        # )
        # self.T4 = nn.Sequential(
        #     nn.Conv2d(in_channels=self.in_channels2, out_channels=64, kernel_size=1),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        #     nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2),    # 输出大小：64x16x2x2
        #     nn.BatchNorm2d(32),
        #     nn.ReLU(),
        #     nn.ConvTranspose2d(32, 32, kernel_size=1, stride=1),     # 输出大小：64x1x7x7
        #     nn.BatchNorm2d(32),
        #     # nn.Dropout(0.1),
        #     nn.ReLU(),
        # )
        self.T5 = nn.Sequential(
            nn.Conv2d(in_channels=self.planes_a[-1], out_channels=self.inter_channels, kernel_size=1),
            nn.BatchNorm2d(self.inter_channels),
            nn.Sigmoid()
        )
        self.T6 = nn.Sequential(
            nn.Conv2d(in_channels=self.planes_b[-1], out_channels=self.inter_channels, kernel_size=1),
            nn.BatchNorm2d(self.inter_channels),
            nn.Sigmoid()
        )
        self.T7 = nn.Sequential(
            nn.Conv2d(in_channels=self.planes_b[-1], out_channels=32, kernel_size=1),
            # nn.MaxPool2d(kernel_size=2, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.Sigmoid()
        )
        self.T8 = nn.Sequential(
            nn.Conv2d(in_channels=self.planes_a[-1], out_channels=32, kernel_size=1),
            # nn.MaxPool2d(kernel_size=2, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.Sigmoid()
        )

        self.SpatialEnhanceModule = SpatialEnhanceModule(inter_channels=self.inter_channels, ratio = self.ratio)
        self.SpetialEnhanceModule = SpectralEnhanceModule(ratio = self.ratio)

        self.dim_reduce1 = nn.Sequential(
            nn.Conv1d(
                in_channels=patch_size * patch_size ,
                out_channels=1,
                kernel_size=1,
                bias=False,
            ),
        )
        self.dim_reduce2 = nn.Sequential(
            nn.Conv1d(
                in_channels=self.in_channels2,
                out_channels=1,
                kernel_size=1,
                bias=False,
            ),
        )
        self.embedding = ConvEmbed(self.inter_channels, embed_dim, patch_size)

        # # build a 2-layer predictor
        pred_dim = 512
        self.predictor = nn.Sequential(nn.Linear(num_classes, pred_dim, bias=False),
                                        nn.BatchNorm1d(pred_dim),
                                        nn.Dropout(0.1),
                                        nn.ReLU(inplace=True), # hidden layer
                                        nn.Linear(pred_dim, num_classes)) # output layer
##--------------------------------------------test part-----------------------------------------------------##
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.FusionLayer = nn.Sequential(
            nn.Conv2d(
                in_channels=self.planes_a[-1] * 4,
                out_channels=self.planes_a[-1],
                kernel_size=1,
            ),
            nn.BatchNorm2d(self.planes_a[-1]),
            nn.ReLU(),
        )
       
        Classes = 7
        self.fc = nn.Linear(self.planes_a[-1], num_classes)
        self.mlp =MLP_Block(32, 64,num_classes,dropout=0.1)
        # self.out1 = nn.Linear(FM*4,Classes)
        # self.out2 = nn.Linear(FM*4,Classes)
        # self.out10 = nn.Linear(256,Classes)
        # self.out20 = nn.Linear(256,Classes)
        # self.out3 = nn.Linear(FM*4,Classes)
        # self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        # self.fc = nn.Linear(FM*4, Classes)
        # self.fc1 = nn.Linear(16, 15)
        # self.fc2 = nn.Linear(1, 15)
        # for m in self.modules():
        #     if isinstance(m, nn.Conv2d):
        #         nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        #     elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        #         nn.init.constant_(m.weight, 1)
        #         nn.init.constant_(m.bias, 0)           
  



    def classifier(self, x):
        '''
        x: (batch, dim)
        '''
        x = x.detach() #禁止掉梯度
        return self.classifier_mlp(x)
    
    
    def fusion(self, data1, data2):
        # data2 = self.auto(data2)
        # data1, data2 = self.augment(data1,data2)
        b, c, h, w = data1.shape
        b, c2,h,w = data2.shape
        # data00 = data1
        # data01 = data2
        # data00 = data00.view(b,-1,self.image_size)
        # f_H00 = data00.permute(0, 2, 1)
        # f_H00 = torch.mean(f_H00, dim=1)
        # f_H00 = self.fc1(f_H00)
        # data01 = data01.view(b,-1,self.image_size)
        # f_L00 = data01.permute(0, 2, 1)
        # f_L00 = torch.mean(f_L00, dim=1)
        # f_L00 = self.fc2(f_L00)

        data1 = self.conv1_a(data1)
        data2 = self.conv1_b(data2)

        data1 = self.conv2_a(data1)
        data2 = self.conv2_b(data2)

        data1 = self.conv3_a(data1)
        data2 = self.conv3_b(data2)
       
        c = data1.shape[1]
        data11 = data1
        data22 = data2
        f_H0 = data11.view(b, 32, self.image_size)
        f_H0 = f_H0.permute(0, 2, 1)
        f_H0 = torch.mean(f_H0, dim=1)
        f_H0 = self.classifier_mlp(f_H0)
        f_L0 = data22.view(b, 32, self.image_size)
        f_L0 = f_L0.permute(0, 2, 1)
        f_L0 = torch.mean(f_L0, dim=1)
        f_L0 = self.classifier_mlp(f_L0)
        
        x1 = self.SpatialEnhanceModule(data1, data2)
        x2 = self.SpetialEnhanceModule(data2, data1)
        # x11,x21= self.augment(x1,x2)
        x11 = x1.view(b, 32, self.image_size)
        x12 = x11.permute(0, 2, 1)
        x21 = x2.view(b, 32, self.image_size)
        x22 = x21.permute(0, 2, 1)
        f_H = torch.mean(x12, dim=1)
        f_H = self.classifier_mlp(f_H)
        f_L = torch.mean(x22, dim=1)
        f_L = self.classifier_mlp(f_L)
        return f_H,f_L,x1,x2,f_H0,f_L0, data1, data2
        # return x1,x2
    

    # def augment(self, data1, data2):
    #     b, c, h, w = data1.shape
    #     # print(data1.shape,data2.shape)
    #     left_mask = torch.rand(b, 1, 7, 7) < 0.9
    #     right_mask = torch.rand(b, 1, 7, 7) < 0.9
    #     right_mask[:, :, h//2, w//2] = 0
    #     x1 = data1 * left_mask.cuda()
    #     x2 = data2 * right_mask.cuda()
    #     return x1, x2
    def forward(self,HSI,LiDAR):
        '''

        x: (batch, s, w, h), s=spectral, w=weigth, h=height

        '''
        
        f_H,f_L,HSI, LiDAR,f_H0,f_L0, data1, data2 = self.fusion(HSI,LiDAR) #64*15,64*32*7*7
        # data1 = self.mlp(data1)
        # data2 = self.mlp(data2)
        # print(HSI.shape,LiDAR.shape,data1.shape,data2.shape)
        p_H = self.predictor(f_H)
        p_L = self.predictor(f_L)
        p_H0 = self.predictor(f_H0)
        p_L0 = self.predictor(f_L0)
        
        x = self.FusionLayer(torch.cat([HSI,LiDAR,data1,data2], 1))
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        # x = self.mlp(x)
        # print(x.shape)
        # x0 = self.FusionLayer(torch.cat([data1, data2], 1))
        # x0 = self.avg_pool(x0)
        # x0 = torch.flatten(x0, 1)
        # x0 = self.fc(x0)
        # x0 = self.mlp(x0)

        # x = x+x0
        
        
        return x, p_H, p_L, f_H.detach(), f_L.detach(), p_H0, p_L0, f_H0.detach(), f_L0.detach()
        # # x1 = self.conv1(HSI)
        # x2 = self.conv4(LiDAR)

        # x1 = self.conv2(x1)#128*64*2*2
        # x2 = self.conv5(x2)
        # x10 = x1
        # x20 = x2
        # x10 = x10.view(x1.size(0), -1)  # flatten the output of conv2 to (batch_size, 32 * 7 * 7)
        # out10 = self.out10(x10)
        # p10 = self.predictor(out10)
        # x20 = x20.view(x2.size(0), -1)  # flatten the output of conv2 to (batch_size, 32 * 7 * 7)
        # out20 = self.out20(x20)
        # p20 = self.predictor(out20)
        
        
        # x1 = self.sa(x1,x2)
        # x2 = self.se(x2,x1)
        # # print(x1.shape,x2.shape)
        # x1 = self.conv3(x1)
        # x2 = self.conv6(x2)
        # # print("最后",x1.shape,x2.shape) #128*128*1*1
        # x1 = x1.view(x1.size(0), -1)  # flatten the output of conv2 to (batch_size, 32 * 7 * 7)
        # out1 = self.out1(x1)
        # # print(out1.shape)
        # p1 = self.predictor(out1)
        # # print(p1.shape)

        # x2 = x2.view(x2.size(0), -1)
        # out2 = self.out2(x2)
        # p2 = self.predictor(out2)
        

        # x = x1 + x2
        
        # out3 = self.out3(x)
        # return out3,p1,p2,out1.detach(),out2.detach(),p10,p20,out10.detach(),out20.detach(), out1, out2
        