import math
import torch
from torch import nn
from torch.nn import functional as F

class EntropicOT(nn.Module):
    """Cross-branch entropic transport cost; no debiased self-cost solves."""
    def __init__(self):
        super().__init__()
        self.proj_p=nn.Conv2d(128,32,1); self.proj_c=nn.Conv2d(128,32,1)
        self.register_buffer('ot_skipped_nonfinite',torch.tensor(0,dtype=torch.long))

    @staticmethod
    def selection(pp,pc,up,uc):
        pool=lambda x:F.adaptive_avg_pool2d(x.detach().float(),(16,16)).flatten(1)
        return (pool(pp[:,1:2])>=.05)|(pool(pc[:,1:2])>=.05)|(pool(up)>=.20)|(pool(uc)>=.20)

    def forward(self,fp,fc,selected):
        with torch.autocast(device_type=fp.device.type,enabled=False):
            # Nonfinite feature input must not leave NaNs in skipped gradients.
            if not torch.isfinite(fp).all() or not torch.isfinite(fc).all():
                self.ot_skipped_nonfinite+=1
                return torch.nan_to_num(fp).sum()*0+torch.nan_to_num(fc).sum()*0
            p=F.normalize(F.adaptive_avg_pool2d(self.proj_p(fp.float()),16).flatten(2).transpose(1,2),dim=-1)
            q=F.normalize(F.adaptive_avg_pool2d(self.proj_c(fc.float()),16).flatten(2).transpose(1,2),dim=-1)
            axis=torch.linspace(0,1,16,device=fp.device)
            coords=torch.stack(torch.meshgrid(axis,axis,indexing='ij'),-1).reshape(256,2)
            terms=[]
            for i in range(len(p)):
                mask=selected[i].detach().bool()
                if not mask.any(): continue
                a=p[i,mask]; b=q[i,mask]; xy=coords[mask]
                cost=1-a@b.T+.1*torch.cdist(xy,xy).square()
                logk=-cost/.05; n=len(a); logm=-math.log(n)
                u=torch.zeros(n,device=fp.device); v=u.clone()
                for _ in range(20):
                    u=logm-torch.logsumexp(logk+v[None,:],dim=1)
                    v=logm-torch.logsumexp(logk+u[:,None],dim=0)
                plan=(logk+u[:,None]+v[None,:]).exp()
                term=(plan*cost).sum()
                if not torch.isfinite(term):
                    self.ot_skipped_nonfinite+=1
                    return p.sum()*0+q.sum()*0
                terms.append(term)
            return torch.stack(terms).mean() if terms else (p.sum()+q.sum())*0
