import copy
import math
import torch
from torch.nn import functional as F
from .losses import boundary


def js(p,q):
    p=p.float().clamp_min(1e-6); q=q.float().clamp_min(1e-6); m=(p+q)/2
    return ((p*(p/m).log()).sum(1,keepdim=True)+(q*(q/m).log()).sum(1,keepdim=True))/2

def patch_mean(x):
    return F.avg_pool2d(x,88,88).flatten(2).transpose(1,2)

@torch.no_grad()
def observations(pw,ps,cw,cs,up,uc):
    qe=1-(up+uc)/2
    qv=1-(js(pw,ps)+js(cw,cs))/(2*math.log(2))
    qa=1-js(pw,cw)/math.log(2)
    qb=1-(boundary(((pw+cw)/2)[:,1:2])-boundary(((ps+cs)/2)[:,1:2])).abs()
    entropy=lambda p: -(p*p.clamp_min(1e-6).log()).sum(1,keepdim=True)
    qh=1-(entropy(pw)+entropy(cw))/(2*math.log(2))
    return patch_mean(torch.cat([qe,qv,qa,qb,qh],1).clamp(0,1)).cpu()

class MarkovPatchBank:
    def __init__(self):
        self.initial=torch.tensor([.70,.20,.08,.02])
        self.transition=torch.tensor([[.85,.15,0,0],[.10,.75,.15,0],[0,.10,.75,.15],[0,0,.05,.95]])
        self.centers=torch.tensor([.15,.40,.70,.92]); self.sigma=.15
        self.records={}; self.pending={}; self.completed_step=0

    def observe(self,key,values):
        if len(key)!=3 or not isinstance(key[0],str) or not isinstance(key[1],str) or not 0<=key[2]<16:
            raise ValueError('Invalid training patch identity')
        v=values.detach().float().cpu().clone()
        if v.shape!=(5,) or not torch.isfinite(v).all(): raise ValueError('Invalid observations')
        self.pending.setdefault(key,[]).append(v.clamp(0,1))

    def posterior(self,keys,device):
        return torch.stack([self.records.get(k,{'posterior':self.initial})['posterior'] for k in keys]).to(device)

    def commit(self,step,successful):
        if not successful:
            self.pending.clear(); return
        if step<=self.completed_step: raise ValueError('Optimizer step must increase')
        for k,vs in self.pending.items():
            v=torch.stack(vs).mean(0)
            old=self.records.get(k)
            prior=self.initial.clone() if old is None else old['posterior'].clone()
            if old is not None and step-old['last_update_step']>512: prior=.9*prior+.1*self.initial
            rho=(v*torch.tensor([.25,.20,.25,.15,.15])).sum().clamp(1e-6,1-1e-6)
            logp=(prior@self.transition).clamp_min(1e-30).log()-(rho-self.centers).square()/(2*self.sigma**2)
            # EMA momentum unspecified by design: explicit fixed .9, logged in config.
            ema=v if old is None else .9*old['ema_observations']+.1*v
            self.records[k]={'posterior':logp.softmax(0),'ema_observations':ema,'last_update_step':step}
        self.pending.clear(); self.completed_step=step

    def state_dict(self):
        return copy.deepcopy(vars(self))

    def load_state_dict(self,state):
        self.__dict__.update(copy.deepcopy(state))
