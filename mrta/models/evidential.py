import torch
from torch.nn import functional as F

def evidence(logits):
    with torch.autocast(device_type=logits.device.type, enabled=False):
        a = F.softplus(logits.float().clamp(-20,20)).clamp(0,50) + 1
        s = a.sum(1,keepdim=True).clamp_min(1e-6)
        return a, a/s, 2/s

def expected_ce(alpha, target):
    with torch.autocast(device_type=alpha.device.type, enabled=False):
        a=alpha.float(); y=target.detach().float()
        return (y*(torch.digamma(a.sum(1,keepdim=True))-torch.digamma(a))).sum(1,keepdim=True)

def uniform_kl(alpha,target):
    with torch.autocast(device_type=alpha.device.type, enabled=False):
        y=target.detach().float(); a=y+(1-y)*alpha.float()
        s=a.sum(1,keepdim=True)
        return torch.lgamma(s)-torch.lgamma(a).sum(1,keepdim=True)+((a-1)*(torch.digamma(a)-torch.digamma(s))).sum(1,keepdim=True)
