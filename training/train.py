import os, sys, json, random, math, time, hashlib, argparse, datetime, pathlib, gc
import torch, torch.distributed as dist, torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.elastic.multiprocessing.errors import record
from sentence_transformers import SentenceTransformer
from core import global_loss,group_weights,update_group
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from backup import checkpoint
ROOT=pathlib.Path(__file__).resolve().parent
C=json.loads((ROOT/'config.json').read_text())

def atomic_json(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2)); tmp.replace(p)
def atomic_save(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); torch.save(x,tmp); tmp.replace(p)
def hid(x): return int(hashlib.sha256(' '.join(x.split()).casefold().encode()).hexdigest()[:15],16)
class Encoder(nn.Module):
    def __init__(self,model): super().__init__(); self.model=model
    def forward(self,x): return self.model(x)['sentence_embedding']

def schedule(rows,batch,seed,attempts):
    """Domain-balanced, length-bucketed, deterministic global batches."""
    rng=random.Random(seed); domains={}
    for i,r in enumerate(rows): domains.setdefault(r['domain'],[]).append(i)
    names=sorted(domains); weights=[C['domain_weights'].get(x,1.0) for x in names]
    queues={}
    def refill(d):
        pool=domains[d][:]; rng.shuffle(pool)
        pool.sort(key=lambda i: (rows[i]['length']-1)//64)
        batches=[pool[j:j+batch] for j in range(0,len(pool)-batch+1,batch)]
        if not batches: raise RuntimeError('Not enough rows in '+d)
        rng.shuffle(batches); queues[d]=batches
    for d in names: refill(d)
    for _ in range(attempts):
        d=rng.choices(names,weights=weights,k=1)[0]
        if not queues[d]: refill(d)
        yield d,queues[d].pop()

def prepare_rows(model):
    rows=[json.loads(x) for x in (ROOT/'train.jsonl').read_text(encoding='utf-8').split('\n') if x.strip()]
    # Deduplicate queries within domains; no repeated tokenization in the training loop.
    uniq={}
    for r in rows: uniq.setdefault((r['domain'],hid(r['q'])),r)
    rows=list(uniq.values()); tok=model.tokenizer
    for i in range(0,len(rows),128):
        part=rows[i:i+128]; texts=[t for r in part for t in (C['query_prefix']+r['q'],r['p'],r['n'])]
        enc=tok(texts,truncation=True,max_length=C['train_max_tokens'],padding=False,return_attention_mask=True)
        for j,r in enumerate(part):
            r['tokens']=[{k:v[3*j+l] for k,v in enc.items() if k in ('input_ids','attention_mask','token_type_ids')} for l in range(3)]
            r['length']=max(len(t['input_ids']) for t in r['tokens']); r['keys']=[hid(r[k]) for k in ('q','p','n')]
    return rows

@record
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--batch',type=int,required=True); a=ap.parse_args()
    rank=int(os.environ['RANK']); local=int(os.environ['LOCAL_RANK']); world=int(os.environ['WORLD_SIZE']); assert world in (1,2)
    torch.cuda.set_device(local); device=torch.device('cuda',local)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=60))
    torch.manual_seed(C['seed']); random.seed(C['seed']); torch.set_num_threads(2)
    try:
        model=SentenceTransformer(C['base'],revision=C['revision'],device=str(device),model_kwargs={'torch_dtype':torch.float32},local_files_only=True)
        reference=SentenceTransformer(C['base'],revision=C['revision'],device=str(device),model_kwargs={'torch_dtype':torch.float32},local_files_only=True).eval()
        reference.max_seq_length=C['train_max_tokens']; reference.requires_grad_(False)
        tr=json.loads((ROOT/'teacher_revision.json').read_text())
        teacher_tok=AutoTokenizer.from_pretrained(tr['model'],revision=tr['revision'],local_files_only=True)
        teacher_model=AutoModelForSequenceClassification.from_pretrained(tr['model'],revision=tr['revision'],local_files_only=True).to(device).eval().requires_grad_(False)
        names=sorted(C['domain_weights']); logw=torch.zeros(len(names),device=device)
        model.max_seq_length=C['train_max_tokens']; layers=model[0].auto_model.encoder.layer
        assert len(layers)==24, 'Expected 24-layer BGE-large backbone'
        for p in model.parameters(): p.requires_grad_(False)
        for layer in layers[-C['trainable_layers']:]:
            for p in layer.parameters(): p.requires_grad_(True)
        # Disable dropout in frozen layers; preserve train-mode dropout in adapted layers.
        model.eval()
        for layer in layers[-C['trainable_layers']:]: layer.train()
        wrapper=Encoder(model)
        ddp=DDP(wrapper,device_ids=[local],output_device=local,find_unused_parameters=True,gradient_as_bucket_view=True,broadcast_buffers=False)
        params=[p for p in model.parameters() if p.requires_grad]; trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
        # Fused AdamW where supported; default AdamW is fallback for older CUDA builds.
        try: opt=torch.optim.AdamW(params,lr=C['lr'],weight_decay=.01,fused=True)
        except (TypeError,RuntimeError): opt=torch.optim.AdamW(params,lr=C['lr'],weight_decay=.01)
        scaler=torch.amp.GradScaler('cuda',init_scale=1024.,growth_interval=1000)
        rows=prepare_rows(model); b=a.batch; total=C['train_steps']; max_attempts=total+max(30,total//5)
        attempt=step=0; start=time.time(); ckpt=ROOT/'latest.pt'
        if not a.smoke and ckpt.exists():
            state=torch.load(ckpt,map_location='cpu',weights_only=True)
            assert len(state['rng_cpu'])==world and len(state['rng_cuda'])==world, 'Resume requires original GPU count'
            assert state['batch']==b and state['config']==C, 'Checkpoint config mismatch; preserve it, do not mix runs'
            with torch.no_grad():
                for name,p in trainable.items(): p.copy_(state['weights'][name])
            opt.load_state_dict(state['optimizer']); scaler.load_state_dict(state['scaler']); attempt=state['attempt']; step=state['step']; logw.copy_(state['logw'])
            torch.set_rng_state(state['rng_cpu'][rank]); torch.cuda.set_rng_state(state['rng_cuda'][rank],device=device)
            del state; gc.collect()
            if rank==0: print('Resuming',step,'successful updates',flush=True)
        if a.smoke:
            # Test worst-length examples and two actual backward + optimizer steps.
            ix=sorted(range(len(rows)),key=lambda i:rows[i]['length'],reverse=True)[:world*b]
            plan=iter([('smoke',ix)]*6); target=2
        else: plan=iter(schedule(rows,world*b,C['seed'],max_attempts)); target=total
        for _ in range(attempt): next(plan)
        while step<target:
            try: domain,glob=next(plan)
            except StopIteration: raise RuntimeError(f'Only {step} successful updates; AMP overflow budget exhausted')
            batch=[rows[i] for i in glob[rank*b:(rank+1)*b]]
            order=[r['tokens'][j] for j in range(3) for r in batch]
            features=model.tokenizer.pad(order,padding=True,pad_to_multiple_of=8,return_tensors='pt')
            features={k:v.to(device) for k,v in features.items()}; keys=torch.tensor([r['keys'] for r in batch],device=device,dtype=torch.long)
            opt.zero_grad(set_to_none=True); warm=max(1,total//10); lr=C['lr']*(min((step+1)/warm,1) if step<warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm))))
            for g in opt.param_groups:g['lr']=lr
            with torch.autocast('cuda',dtype=torch.float16): emb=ddp(features)
            q,p,n=F.normalize(emb.float(),dim=-1).split(b)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                ref=F.normalize(reference(features)['sentence_embedding'].float(),dim=-1)
                if domain=='argument': teacher=torch.zeros((b,2),device=device)
                else:
                    tf=teacher_tok([r['q'] for r in batch]*2,[r['p'] for r in batch]+[r['n'] for r in batch],padding=True,truncation=True,max_length=C['train_max_tokens'],return_tensors='pt').to(device)
                    teacher=teacher_model(**tf).logits.float().reshape(2,b).T.contiguous()
            anchor=(1-(torch.cat((q,p,n),0)*ref).sum(1)).clamp_min(0).reshape(3,b).mean(0)
            loss,metric,retrieval,retention=global_loss(q,p,n,keys,teacher,anchor,rank_weight=C['rank_weight'],distill_weight=C['distill_weight'],anchor_weight=C['anchor_weight'])
            if domain in names:
                di=names.index(domain); loss=loss*group_weights(logw)[di]; update_group(logw,di,retrieval,C['dro_eta'])
            finite=torch.isfinite(metric).to(torch.int32); dist.all_reduce(finite,op=dist.ReduceOp.MIN)
            if not finite.item(): raise FloatingPointError('Nonfinite contrastive loss')
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params,1.0)
            # DDP-reduced gradients should have identical overflow decisions on both ranks.
            before=scaler.get_scale(); scaler.step(opt); scaler.update(); ok=int(scaler.get_scale()>=before)
            flag=torch.tensor(ok,device=device); dist.all_reduce(flag)
            if flag.item() not in (0,world): raise RuntimeError('AMP overflow decisions diverged across GPUs')
            attempt+=1; step+=ok
            if rank==0 and (a.smoke or attempt%20==0 or attempt==1):
                row={'attempt':attempt,'step':step,'loss':metric.item(),'rank_retrieval_loss':retrieval.item(),'anchor_drift':retention.item(),'group_weights':dict(zip(names,group_weights(logw).tolist())),'domain':domain,'lr':lr,'elapsed_s':time.time()-start,'batch_per_gpu':b,'peak_vram_gb':torch.cuda.max_memory_allocated()/2**30}
                print(json.dumps(row),flush=True)
                if not a.smoke:
                    with (ROOT/'train_log.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if not a.smoke and ok and (step%C['checkpoint_every']==0 or step==total):
                # Both ranks contribute exact RNG state; only rank 0 writes atomic checkpoint.
                cpu=[None]*world; cuda=[None]*world
                dist.all_gather_object(cpu,torch.get_rng_state()); dist.all_gather_object(cuda,torch.cuda.get_rng_state(device))
                if rank==0:
                    weights={n:p.detach().cpu() for n,p in trainable.items()}
                    if step in C['candidate_steps']: atomic_save(ROOT/f'candidate_{step}.pt',weights)
                    atomic_save(ckpt,{'weights':weights,'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'attempt':attempt,'step':step,'batch':b,'config':C,'rng_cpu':cpu,'rng_cuda':cuda,'logw':logw.detach().cpu()})
                    checkpoint(step)
                dist.barrier()
        if rank==0:
            if a.smoke: print('GPU SMOKE PASSED',flush=True)
            else:
                atomic_json(ROOT/'training_complete.json',{'updates':step,'attempts':attempt,'batch_per_gpu':b,'world_size':world,'elapsed_s':time.time()-start,'candidates':C['candidate_steps']})
                checkpoint(step)
        dist.barrier()
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__': main()
