"""V4 ranking surrogate, teacher KL and adaptive group weights."""
import torch
import torch.nn.functional as F
import torch.distributed as dist

def gather(x):
    if not dist.is_initialized(): return x
    parts=[torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts,x.detach().contiguous()); parts[dist.get_rank()]=x
    return torch.cat(parts,0)

def objective(q,p,n,keys,teacher,anchor,rank_weight=1.,distill_weight=.2,anchor_weight=2.):
    # All known positives for matching queries; deduplicate documents globally.
    B=len(q); d=torch.cat((p,n)); dk=torch.cat((keys[:,1],keys[:,2])); s=20*(q.float()@d.float().T)
    first=~torch.tril(dk[:,None].eq(dk[None,:]),diagonal=-1).any(1)
    pos=(keys[:,0,None].eq(keys[None,:,0]).float()@keys[:,1,None].eq(dk[None,:]).float())>0
    valid=first[None,:]&(~keys[:,0,None].eq(dk[None,:])|pos); pos=pos&valid; neg=valid&~pos
    ce=(torch.logsumexp(s.masked_fill(~valid,-torch.inf),1)-torch.logsumexp(s.masked_fill(~pos,-torch.inf),1)).mean()
    # Detached ranks, binary relevance, swap impact |delta nDCG@10|.
    with torch.no_grad():
        order=s.masked_fill(~valid,-torch.inf).argsort(1,descending=True); ranks=order.argsort(1)+1
        discount=torch.where(ranks<=10,1/torch.log2(ranks.float()+1),0.)
        ideal_rank=torch.arange(1,2*B+1,device=q.device)[None,:]
        idcg=(torch.where((ideal_rank<=10)&(ideal_rank<=pos.sum(1,keepdim=True)),1/torch.log2(ideal_rank.float()+1),0.)).sum(1).clamp_min(1e-6)
        pair=pos[:,:,None]&neg[:,None,:]
        weights=(discount[:,:,None]-discount[:,None,:]).abs()/idcg[:,None,None]
        # Small floor supplies gradients even if both docs are outside top ten.
        weights=(weights+.01)*pair
    pair_loss=F.softplus(-(s[:,:,None]-s[:,None,:])); rank=(pair_loss*weights).sum((1,2))/weights.sum((1,2)).clamp_min(1e-6)
    # Teacher's calibrated relative relevance, only own positive/negative.
    student=torch.stack(((q*p).sum(1),(q*n).sum(1)),1)*10
    # Ignore teacher when it contradicts supplied labels (and for argument domain).
    ok=(teacher[:,0]>teacher[:,1]).float(); target=(teacher/2).softmax(1)
    kl=(F.kl_div((student/2).log_softmax(1),target,reduction='none').sum(1)*ok).sum()/ok.sum().clamp_min(1)
    retrieval=ce+rank_weight*rank.mean()+distill_weight*kl
    retention=anchor.mean()
    return retrieval+anchor_weight*retention,retrieval.detach(),retention.detach()

def global_loss(q,p,n,keys,teacher,anchor,**kwargs):
    a,b,c=gather(torch.cat((q,p,n),1)).chunk(3,1)
    loss,retrieval,retention=objective(a,b,c,gather(keys),gather(teacher),gather(anchor),**kwargs)
    world=dist.get_world_size() if dist.is_initialized() else 1
    return loss*world,loss.detach(),retrieval,retention

def group_weights(logw):
    # 20% uniform mixture prevents starvation; weights have mean 1.
    return .8*logw.softmax(0)*len(logw)+.2

def update_group(logw,index,loss,eta):
    with torch.no_grad():
        logw[index]+=eta*loss.clamp(0,10)
        logw-=logw.max();logw.clamp_(min=-4.)
