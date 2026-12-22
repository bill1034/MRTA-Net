"""Wrapper of EMCAD commit 26c9c31; does not modify or redistribute source.

Official EMCADNet construction/forward wiring is preserved for PVTv2-B2.
See external EMCAD LICENSE (UT Austin Research License).
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .upstream import upstream
from mrta.digest import sha256

WEIGHT_SHA='80711cd1b37ffba12bec6c7a2a7c54efe2315ed635e6d2055fd51c3e909ede4d'

class EMCADPrimary(nn.Module):
    def __init__(self,source_root,weights,num_labels=1):
        super().__init__()
        if not Path(weights).is_file(): raise FileNotFoundError(weights)
        if sha256(weights)!=WEIGHT_SHA: raise ValueError('PVTv2-B2 pretrained weight hash mismatch')
        pvt=upstream(source_root,'EMCAD/lib/pvtv2.py')
        decoder=upstream(source_root,'EMCAD/lib/decoders.py')
        self.backbone=pvt.pvt_v2_b2()
        state=torch.load(weights,map_location='cpu',weights_only=True)
        expected=self.backbone.state_dict()
        missing=set(expected)-set(state)
        if missing: raise ValueError('Incomplete pretrained encoder: '+str(sorted(missing)))
        self.backbone.load_state_dict({k:state[k] for k in expected},strict=True)
        self.decoder=decoder.EMCAD(channels=[512,320,128,64],kernel_sizes=[1,3,5],expansion_factor=2,dw_parallel=True,add=True,lgag_ks=3,activation='relu')
        self.num_labels=num_labels
        self.heads=nn.ModuleList([nn.Conv2d(c,2*num_labels,1) for c in [512,320,128,64]])

    def forward(self,image):
        if image.shape[1:]!=(3,352,352): raise ValueError('Expected [B,3,352,352]')
        x1,x2,x3,x4=self.backbone(image)
        d=self.decoder(x4,[x3,x2,x1])
        logits=[F.interpolate(h(f),size=(352,352),mode='bilinear',align_corners=False) for h,f in zip(self.heads,d)]
        return {'logits':logits,'features':{'s8':d[2],'s4':d[3]}}
