import torch

def region(j):
    r,c=divmod(int(j),4)
    return slice(r*88,(r+1)*88),slice(c*88,(c+1)*88)

def exchange(weak,strong,target_w,target_s,weight_w,weight_s,pairs_w,pairs_s):
    sources=[v.detach().clone() for v in (weak,strong,target_w,target_s,weight_w,weight_s)]
    out=[v.clone() for v in sources]
    for direction,pairs in enumerate((pairs_w,pairs_s)):
        for b,recipient,donor in pairs:
            rr,rc=region(recipient); dr,dc=region(donor)
            for offset in (0,2,4):
                out[offset+direction][b,:,rr,rc]=sources[offset+1-direction][b,:,dr,dc]
    return tuple(out)

@torch.no_grad()
def select_pairs(recipient_post,donor_post,recipient_prob,donor_prob,agreement,donor_quality,hard_quality,mode,threshold=.70):
    if mode not in ('I','R'): raise ValueError(mode)
    result=[]
    for b in range(len(recipient_post)):
        rel=donor_post[b,:,2:].sum(-1)
        fg=donor_prob[b,:,1]
        eligible=(rel>=threshold)&agreement[b]&((fg>=.10)|(fg<=.05))
        candidates=eligible.nonzero().flatten().tolist()
        if not candidates: continue
        hard=recipient_post[b,:,:2].sum(-1)
        if mode=='I':
            valid=hard>=.70
            if not valid.any(): continue
            score=(hard*hard_quality[b]).masked_fill(~valid,-1)
            recipient=int(score.argmax())
        else:
            recipient=int(recipient_post[b,:,2:].sum(-1).argmin())
        # Compatibility: preserve a clearly foreground/background recipient's class.
        # Ambiguous recipients accept either guarded class; never force a quota.
        recipient_fg=recipient_prob[b,recipient,1]
        if recipient_fg>=.10: candidates=[j for j in candidates if fg[j]>=.10]
        elif recipient_fg<=.05: candidates=[j for j in candidates if fg[j]<=.05]
        if not candidates: continue
        candidates.sort(key=lambda j:(float(donor_post[b,j,3]>=.50),float(rel[j]*donor_quality[b,j]),-j),reverse=True)
        if mode=='I': donor=candidates[0]
        else:
            q=recipient_prob[b,recipient].clamp_min(1e-6)
            def distance(j):
                p=donor_prob[b,j].clamp_min(1e-6)
                return float(.5*((p*(p/q).log()).sum()+(q*(q/p).log()).sum()))
            donor=min(candidates[:4],key=distance)
        result.append((b,recipient,donor))
    return result
