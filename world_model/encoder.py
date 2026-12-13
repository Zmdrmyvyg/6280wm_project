"""Frozen original dual-view DINOv2 with official MultiImageObsEncoder fusion."""
from pathlib import Path
import contextlib
import numpy as np
import torch
from torch import nn
from transformers import Dinov2Config,Dinov2Model
from common.config import PROJECT_ROOT
from third_party.diffusion_policy.diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
class DinoRGBCLS(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Dinov2Model(Dinov2Config.from_json_file(str(PROJECT_ROOT/'checkpoints/dinov2_config.json')))
    def forward(self,images):return self.encoder(images).last_hidden_state[:,0]
class FrozenDinoMultiImageFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        shape_meta={'obs':{key:dict(shape=(3,128,128),type='rgb') for key in ('front_rgb','side_rgb')}}
        self.obs_encoder=MultiImageObsEncoder(shape_meta=shape_meta,rgb_model=DinoRGBCLS(),resize_shape=(224,224),crop_shape=None,random_crop=False,use_group_norm=False,share_rgb_model=True,imagenet_norm=True)
        self.requires_grad_(False);self.eval()
    def train(self,mode=True):return super().train(False)
    def forward(self,tiled):
        assert tuple(tiled.shape[1:])==(128,256,3)
        with torch.autocast('cuda',enabled=False):
            images=tiled.permute(0,3,1,2).float()/255;front,side=images.chunk(2,dim=-1)
            return self.obs_encoder(dict(front_rgb=front,side_rgb=side))
# transformers>=5 names of the DINOv2 attention weights that encoder.pt stores under 4.x names
RENAMED={'.attention.attention.query.':'.attention.q_proj.','.attention.attention.key.':'.attention.k_proj.',
    '.attention.attention.value.':'.attention.v_proj.','.attention.output.dense.':'.attention.o_proj.'}
def current_names(state,model):
    if any('.attention.attention.' in k for k in model.state_dict()):return state
    for old,new in RENAMED.items():state={k.replace(old,new):v for k,v in state.items()}
    return state
class FrozenVisual(nn.Module):
    def __init__(self,path,device='cuda'):
        super().__init__()
        blob=torch.load(path,map_location='cpu',weights_only=False)
        assert blob['config']['kind']=='dino_frozen_multi_image'
        self.visual=nn.Module();self.visual.backbone=FrozenDinoMultiImageFeatures()
        self.visual.backbone.load_state_dict(current_names(blob['visual_state_dict'],self.visual.backbone),strict=True)
        self.dim=blob['config']['latent_dim'];self.to(device).eval().requires_grad_(False)
    def encode(self,x):return self.visual.backbone(x.flatten(0,1)).reshape(x.shape[0],x.shape[1],self.dim)
