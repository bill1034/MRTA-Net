"""External official ABD UNet, commit 4efd525. License absent upstream.

No ABD source is copied here; local wrapper exposes encoder taps unchanged.
"""
from torch import nn
from .upstream import upstream

class CNNComplement(nn.Module):
    def __init__(self,source_root,num_labels=1):
        super().__init__()
        self.num_labels=num_labels
        self.network=upstream(source_root,'ABD/networks/unet.py').UNet(in_chns=1,class_num=2*num_labels)

    def forward(self,image):
        if image.shape[1:]!=(3,352,352): raise ValueError('Expected [B,3,352,352]')
        f=self.network.encoder(image.mean(1,keepdim=True))
        logits,_=self.network.decoder(f)
        return {'logits':[logits],'features':{'s8':f[3],'s4':f[2]}}
