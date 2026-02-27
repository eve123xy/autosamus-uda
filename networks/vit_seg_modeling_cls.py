# coding=utf-8
from __future__ import absolute_import, division, print_function
import copy, math, logging
from os.path import join as pjoin
import torch
import torch.nn as nn
import numpy as np
from torch.nn import Linear, Conv2d, LayerNorm, Dropout, Softmax
from torch.nn.modules.utils import _pair
from scipy import ndimage
from . import vit_seg_configs as configs
from .vit_seg_modeling_resnet_skip import ResNetV2

logger = logging.getLogger(__name__)

def np2th(weights, conv=False):
    if conv:
        weights = weights.transpose([3,2,0,1])
    return torch.from_numpy(weights)

class Attention(nn.Module):
    def __init__(self, config, vis):
        super().__init__()
        self.vis=vis
        self.num_heads=config.transformer["num_heads"]
        self.head_dim=int(config.hidden_size/self.num_heads)
        self.all_dim=self.num_heads*self.head_dim
        self.q=Linear(config.hidden_size,self.all_dim)
        self.k=Linear(config.hidden_size,self.all_dim)
        self.v=Linear(config.hidden_size,self.all_dim)
        self.o=Linear(config.hidden_size,config.hidden_size)
        self.softmax=Softmax(dim=-1)
        self.dropout=Dropout(config.transformer["attention_dropout_rate"])

    def transpose(self,x):
        B,N,C=x.size()
        return x.view(B,N,self.num_heads,self.head_dim).permute(0,2,1,3)

    def forward(self,x):
        q=self.transpose(self.q(x))
        k=self.transpose(self.k(x))
        v=self.transpose(self.v(x))
        att=(q@k.transpose(-1,-2))/math.sqrt(self.head_dim)
        p=self.softmax(att)
        out=(p@v).permute(0,2,1,3).contiguous().view(x.size())
        return self.o(out), p

class MLP(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.fc1=Linear(config.hidden_size,config.transformer["mlp_dim"])
        self.fc2=Linear(config.transformer["mlp_dim"],config.hidden_size)
        self.act=torch.nn.functional.gelu
    def forward(self,x):
        return self.fc2(self.act(self.fc1(x)))

class Block(nn.Module):
    def __init__(self,config,vis):
        super().__init__()
        self.norm1=LayerNorm(config.hidden_size,1e-6)
        self.norm2=LayerNorm(config.hidden_size,1e-6)
        self.attn=Attention(config,vis)
        self.mlp=MLP(config)
    def forward(self,x):
        h=x
        x,_=self.attn(self.norm1(x))
        x=x+h
        x=x+self.mlp(self.norm2(x))
        return x,None

class Encoder(nn.Module):
    def __init__(self,config,vis):
        super().__init__()
        self.layers=nn.ModuleList([Block(config,vis) for _ in range(config.transformer["num_layers"])])
        self.norm=LayerNorm(config.hidden_size,1e-6)
    def forward(self,x):
        for l in self.layers:
            x,_=l(x)
        return self.norm(x),None

class Embeddings(nn.Module):
    def __init__(self,config,img_size):
        super().__init__()
        img_size=_pair(img_size)
        patch=_pair(config.patches["size"])
        self.hybrid=None
        if config.patches.get("grid") is not None:
            self.hybrid=ResNetV2(config.resnet.num_layers,config.resnet.width_factor)
            in_ch=self.hybrid.width*16
        else:
            in_ch=3
        self.proj=Conv2d(in_ch,config.hidden_size,kernel_size=patch,stride=patch)
        n_patches=(img_size[0]//patch[0])*(img_size[1]//patch[1])
        self.pos=nn.Parameter(torch.zeros(1,n_patches,config.hidden_size))

    def forward(self,x):
        if self.hybrid:
            x,features=self.hybrid(x)
        else:
            features=None
        x=self.proj(x).flatten(2).transpose(1,2)
        return x+self.pos,features

class Transformer(nn.Module):
    def __init__(self,config,img_size,vis):
        super().__init__()
        self.emb=Embeddings(config,img_size)
        self.enc=Encoder(config,vis)
    def forward(self,x):
        x,feat=self.emb(x)
        x,_=self.enc(x)
        return x,feat

class DecoderCup(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.conv=Conv2d(config.hidden_size,512,3,1,1)
    def forward(self,x,features=None):
        B,N,C=x.size()
        H=W=int(np.sqrt(N))
        x=x.permute(0,2,1).view(B,C,H,W)
        x=self.conv(x)
        self.last_feature=x
        return x

class VisionTransformer(nn.Module):
    def __init__(self,config,img_size,num_classes,zero_head=False,vis=False):
        super().__init__()
        self.transformer=Transformer(config,img_size,vis)
        self.decoder=DecoderCup(config)
        self.head=Conv2d(512,num_classes,1)

    def forward(self,x):
        if x.size(1)==1:
            x=x.repeat(1,3,1,1)
        x,feat=self.transformer(x)
        x=self.decoder(x,feat)
        return self.head(x)

CONFIGS={
    "R50-ViT-B_16":configs.get_r50_b16_config(),
}

