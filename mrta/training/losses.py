import torch
from torch.nn import functional as F
from mrta.models.evidential import evidence, expected_ce, uniform_kl

def weighted_mean(v,w=None):
    if w is None: w=torch.ones_like(v)
    w=w.detach().float().expand_as(v)
    return (v*w).sum()/w.sum().clamp_min(1e-6)

def soft_dice(p,y,w=None):
    p=p.float(); y=y.detach().float()
    if w is None: w=torch.ones_like(p)
    w=w.detach().float()
    return 1-(2*(w*p*y).sum()+1)/((w*p).sum()+(w*y).sum()+1)

def soft_loss(p,y,w=None):
    p=p.float(); y=y.detach().float()
    return weighted_mean(-(y*p.clamp(1e-6,1).log()).sum(1,keepdim=True),w)+soft_dice(p[:,1:2],y[:,1:2],w)

def supervised(logits,y,kl_weight=0):
    a,p,_=evidence(logits)
    return weighted_mean(expected_ce(a,y))+soft_dice(p[:,1:2],y[:,1:2])+kl_weight*weighted_mean(uniform_kl(a,y))

def deep_supervised(outputs,y,kl_weight=0):
    weights=[.125/1.875,.25/1.875,.5/1.875,1/1.875] if len(outputs)==4 else [1.]
    return sum(w*supervised(z,y,kl_weight) for w,z in zip(weights,outputs))

def boundary(p):
    with torch.autocast(device_type=p.device.type,enabled=False):
        p=p.float()
        k=p.new_tensor([[-1,0,1],[-2,0,2],[-1,0,1]]).reshape(1,1,3,3)
        pad=F.pad(p,(1,1,1,1),mode='replicate')
        gx=F.conv2d(pad,k); gy=F.conv2d(pad,k.transpose(-1,-2))
        # Stabilize the derivative at zero and preserve zero magnitude.
        mag=(gx.square()+gy.square()+1e-12).sqrt()-1e-6
        return (mag/mag.amax((-1,-2),keepdim=True).clamp_min(1e-6)).clamp(0,1)

def boundary_loss(p,y):
    return weighted_mean((boundary(p[:,1:2])-boundary(y.detach()[:,1:2])).abs())
