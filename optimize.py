#!/usr/bin/env python3
"""Measured graph weights, annealing search, and reproducible Jetson experiments.
Python 3 standard library only. No simulated timings in the real runner.
"""
import argparse, csv, itertools, json, math, os, random, statistics, subprocess, time
from pathlib import Path
from dataclasses import dataclass, replace, asdict
ROOT=Path(__file__).resolve().parent
NAMES=['GEMM1','Bias/ReLU','GEMM2','Bias2','Softmax']
D=3072; C=10
@dataclass(frozen=True)
class Config:
    tile:int=16; threads:int=256; grid:int=100; unroll:int=1; fast:int=0; half:int=0
    def args(self,mask=31,baseline=0):
        return [mask,self.tile,self.threads,self.grid,self.unroll,self.fast,self.half,baseline]
@dataclass(frozen=True)
class State:
    mask:int; idx:int; workers:int=1

def cmd(*args):
    cp=subprocess.run([str(ROOT/'partition'),*map(str,args)],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    if cp.returncode: raise RuntimeError(f'Command failed: {args}\n{cp.stdout}\n{cp.stderr}')
    return cp.stdout.strip().splitlines()

def profile(h,b,c):
    nodes=[]; edges=[]
    for line in cmd('profile',ROOT/f'models/h{h}.bin',b,*c.args()):
        f=line.split(',')
        if f[0]=='NODE': nodes.append(dict(zip(('i','cpu','gpu','regs','shared','active','threads','blocks','barriers'),map(float,f[1:]))))
        elif f[0]=='EDGE': edges.append(dict(zip(('i','bytes','up','down'),map(float,f[1:]))))
    assert len(nodes)==5 and len(edges)==6 and all(n['active']>0 and n['cpu']>0 and n['gpu']>0 for n in nodes)
    return {'nodes':nodes,'edges':edges}

def run(h,b,c,mask,data,count,offset,workers=1,baseline=0):
    f=next(x for x in cmd('run',ROOT/f'models/h{h}.bin',b,*c.args(mask,baseline),data,count,offset,workers) if x.startswith('RUN,')).split(',')
    return dict(zip(('ms','images_sec','accuracy','loss','count','wall_ms'),map(float,f[1:])))

def checked(h,b,c,mask,baseline=0):
    return float(next(x for x in cmd('check',ROOT/f'models/h{h}.bin',b,*c.args(mask,baseline)) if x.startswith('CHECK,')).split(',')[1])

def graph_weights(p,h,b,c,device,scales=None):
    """Paper's CL, hardware suitability, transfer volume, interactions; normalized variants.
    Architecture ratios are proxies, not hardware counter measurements.
    """
    scales=scales or {}; scale=lambda k:scales.get(k,1.0)
    total=sum(n['cpu'] for n in p['nodes']); out=[]
    for i,n in enumerate(p['nodes']):
        gemm=i in (0,2); k=D if i==0 else h; width=h if i<=1 else C
        logical=b*width if i!=4 else b
        if gemm:
            slots=math.ceil(b/c.tile)*math.ceil(width/c.tile)*c.tile**2
            kfill=k/(math.ceil(k/c.tile)*c.tile)
            flop=2*b*width*k; parallel=b*width; distinct=2
            tile_loads=math.ceil(b/c.tile)*math.ceil(width/c.tile)*math.ceil(k/c.tile)*2*c.tile*c.tile*(2 if c.half else 4)
            ideal_bytes=(b*k+k*width)*(2 if c.half else 4)+4*b*width
            traffic=tile_loads+4*b*width; working=ideal_bytes; local_working=2*c.tile**2*(2 if c.half else 4)
        else:
            slots=math.ceil(logical/n['threads'])*n['threads'];kfill=1
            flop=b*width*(5 if i==4 else 2);parallel=logical;distinct=5 if i==4 else 2
            traffic=working=4*(2*b*width+(width if i!=4 else 0));local_working=4*int(n['threads'])*(C if i==4 else 1)
        # device: SMs, max threads per SM, register words, SM shared memory, L2 bytes, unified L1/shared capacity
        sm=device['sms']; threads_sm=device['threads_sm']; regs_sm=device['regs_sm']; shared_sm=device['shared_sm']; l2=device['l2']; l1=device['l1_unified']
        regs_per_block=n['regs']*n['threads']; shared_per_block=n['shared']
        # measured occupancy plus sensitivity to effective per-SM resource budgets
        active=min(n['active'],max(1,int(regs_sm*scale('regs')//max(1,regs_per_block))),max(1,int(shared_sm*scale('shared')//max(1,shared_per_block))))
        occupancy=min(1,active*math.ceil(n['threads']/32)*32/threads_sm)
        grid_fill=min(1,n['blocks']*scale('grid')/(sm*max(1,active)))
        lane_eff=logical/max(1,slots)*kfill
        cache_pressure=min(3,working/max(1,l2*scale('l2')))+min(3,local_working/max(1,(l1-shared_per_block)*scale('l1')))
        cl=n['cpu']; gain=(cl-n['gpu'])/max(total,1e-9)
        # Relative load, uniformity, parallelism, software suitability; additional GPU penalties.
        w2=.50*cl/total+.25*gain+.10*min(1,math.log1p(flop/distinct)/20)+.10*min(1,math.log1p(parallel)/12)+.05*occupancy*grid_fill-.08*(1-lane_eff)-.015*cache_pressure-.03*(1-occupancy)
        out.append({**n,'W1N':cl,'W2N':w2,'occupancy':occupancy,'grid_fill':grid_fill,'lane_eff':lane_eff,'estimated_global_bytes':traffic,'working_bytes':working,'cache_pressure':cache_pressure,'regs_block':regs_per_block,'shared_block':shared_per_block})
    es=[]
    for e in p['edges']:
        # 32-byte GPU sector approximation; not PCIe TLP size. One interaction per batch per edge.
        es.append({**e,'W1E':e['bytes']*scale('bytes'),'W2E':1*scale('sync'),'sectors':math.ceil(e['bytes']*scale('bytes')/32),'up_eff':e['up']*(.5*scale('bytes')+.5*scale('sync')),'down_eff':e['down']*(.5*scale('bytes')+.5*scale('sync'))})
    return out,es

def objective(s,configs,weights,accuracy,ref_accuracy,loss_cap=.01):
    c=configs[s.idx];ns,es=weights[s.idx];gpu=[i for i in range(5) if s.mask>>i&1];cpu=[i for i in range(5) if i not in gpu]
    if ref_accuracy-accuracy[s.idx]>loss_cap+1e-10:return math.inf
    if s.workers==2 and (not gpu or not cpu):return math.inf # overlap means actual mixed CPU/GPU batches
    places=[0]+[int(i in gpu) for i in range(5)]+[0];cut=[i for i in range(6) if places[i]!=places[i+1]]
    trans=sum(es[i]['up_eff' if places[i+1] else 'down_eff'] for i in cut)
    cpu_ms=sum(ns[i]['cpu'] for i in cpu);gpu_ms=sum(ns[i]['gpu'] for i in gpu);serial=cpu_ms+gpu_ms+trans
    norm=max(sum(n['cpu'] for n in ns),1e-9)
    # Paper term 1: cut volume. Term 2: interactions per compute load. Term 3: preference separation.
    cut_cost=sum(es[i]['W1E'] for i in cut)/max(1,sum(e['W1E'] for e in es))
    interaction=sum((es[i]['W2E']+es[i+1]['W2E'])/(ns[i]['W1N']/norm+.03) for i in gpu)/max(1,len(gpu))/67
    mean=lambda ix:sum(ns[i]['W2N'] for i in ix)/max(1,len(ix))
    preference=mean(gpu)-mean(cpu)
    # Two independent batches: bounded, ideal overlap estimate with conservative contention charge.
    period=serial if s.workers==1 else max(serial/2,cpu_ms,gpu_ms,trans)+.10*serial
    resource=sum((1-ns[i]['occupancy']*ns[i]['grid_fill']*ns[i]['lane_eff'])*.5+.1*ns[i]['cache_pressure'] for i in gpu)/5
    return period/norm + .15*serial/norm + .06*cut_cost+.04*interaction-.05*preference+.025*resource+2*max(0,ref_accuracy-accuracy[s.idx])

def anneal(configs,weights,acc,ref,cap,seed=366):
    rng=random.Random(seed);cost=lambda s:objective(s,configs,weights,acc,ref,cap)
    feasible=[i for i,a in enumerate(acc) if ref-a<=cap+1e-10]
    if not feasible: raise RuntimeError('No feasible configurations')
    current=State(0,feasible[0],1);best=current;v=cost(current);bv=v;trace=[]
    for step in range(2400):
        temp=.25*(.001/.25)**(step/2399)
        m=rng.randrange(5)
        if m==0: nxt=replace(current,mask=current.mask^(1<<rng.randrange(5)))
        elif m==1:
            j=rng.randrange(4);nxt=replace(current,mask=current.mask^(3<<j))
        elif m in (2,3):nxt=replace(current,idx=rng.choice(feasible))
        else:nxt=replace(current,workers=3-current.workers)
        nv=cost(nxt);delta=nv-v
        if math.isfinite(nv) and (delta<=0 or rng.random()<math.exp(-delta/temp)):current,v=nxt,nv
        if v<bv:best,bv=current,v
        if step%20==0 or step==2399:trace.append({'step':step,'temperature':temp,'current':v,'best':bv})
    # Independent exhaustive audit, not used to choose the SA output.
    ex=min((State(m,i,w) for m in range(32) for i in feasible for w in (1,2)),key=cost)
    return best,bv,cost(ex),trace

def candidates(full=False):
    base=Config(); v=[base,replace(base,fast=1),replace(base,half=1),replace(base,fast=1,half=1)]
    for t in (8,12,20,32):v.append(replace(base,tile=t))
    for th in (128,192,320,512):v.append(replace(base,threads=th))
    for g in (75,125):v.append(replace(base,grid=g))
    v.append(replace(base,unroll=0))
    if full:
        v += [Config(t,th,g,u,f,h) for t,th,g,u,f,h in itertools.product((8,16,32),(128,256),(75,100,125),(0,1),(0,1),(0,1))]
    else:v += [Config(t,128,100,1,1,h) for t,h in itertools.product((8,16,32),(0,1))]
    return list(dict.fromkeys(v))

def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--out',type=Path,default=ROOT/'results/jetson');a.add_argument('--count',type=int,default=512);a.add_argument('--validation',type=int,default=256);a.add_argument('--full-search',action='store_true');a.add_argument('--quick',action='store_true');a.add_argument('--shapes',help='Comma-separated HxB pairs, e.g. 128x16,128x64');a.add_argument('--full-eval',action='store_true');a.add_argument('--cpu-threads',type=int,default=3);opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    os.environ['OMP_NUM_THREADS']=str(opt.cpu_threads);os.environ['OMP_DYNAMIC']='FALSE'
    test=opt.data/'test_batch.bin';valid=opt.data/'data_batch_5.bin';assert test.stat().st_size==10000*3073 and valid.stat().st_size==10000*3073
    dev=cmd('device')[-1].split(','); assert len(dev)==12
    device=dict(zip(('name','major','minor','sms','warp','threads_sm','regs_sm','shared_sm','l2','integrated','max_threads_block','shared_block'),[dev[0],*map(int,dev[1:])]))
    device['l1_unified']=192*1024 if (device['major'],device['minor'])==(8,7) else 128*1024
    (opt.out/'device.json').write_text(json.dumps(device,indent=2));print(device,flush=True)
    pool=candidates(opt.full_search);results=[];profiles=[];choices=[];traces=[];sensitivity=[];checks=[];hist=[];rejected=[]
    shapes=[(128,1),(128,64)] if opt.quick else [(h,b) for h in (64,128,256) for b in (1,16,64)]
    if opt.shapes:shapes=[tuple(map(int,v.split('x'))) for v in opt.shapes.split(',')]
    if any(h not in (64,128,256) or not 1<=b<=1024 for h,b in shapes):raise ValueError('Invalid HxB')
    def save():
        for name,rows in [('benchmarks',results),('weights',profiles),('choices',choices),('annealing',traces),('sensitivity',sensitivity),('checks',checks),('resident',hist),('rejected',rejected)]:write_csv(opt.out/(name+'.csv'),rows)
    for h,b in shapes:
        print(f'--- hidden={h} batch={b} ---',flush=True);count=(min(opt.count,10000)//b)*b;vc=(min(opt.validation,5000)//b)*b
        if count<2*b or vc<b:raise ValueError('Choose at least two test batches and one validation batch')
        base=Config(); ref=run(h,b,base,0,valid,vc,5000)['accuracy']
        ps=[];acc=[];weights=[];configs=[]; precision_acc={}
        for c in pool:
            # No test labels enter the search. Validation precision estimates measured per mode.
            key=(c.half,c.fast)
            try:
                if key not in precision_acc:precision_acc[key]=run(h,b,c,31,valid,vc,5000)['accuracy']
                p=profile(h,b,c);w=graph_weights(p,h,b,c,device)
            except (RuntimeError,AssertionError) as exc:
                rejected.append({'h':h,'batch':b,**asdict(c),'error':str(exc)});save();continue
            i=len(configs);configs.append(c);ps.append(p);acc.append(precision_acc[key]);weights.append(w)
            for n in w[0]:profiles.append({'h':h,'batch':b,'config':i,'type':'node',**asdict(c),**n})
            for e in w[1]:profiles.append({'h':h,'batch':b,'config':i,'type':'edge',**asdict(c),**e})
        if not configs:raise RuntimeError('No valid GPU configuration; inspect rejected.csv')
        def evaluate(tag,c,mask,workers=1,baseline=0,extra=None,check=True,override_count=None):
            print(f'  {tag}: {mask:05b} {c} workers={workers}',flush=True)
            if check:checks.append({'h':h,'batch':b,'tag':tag,'mask':mask,**asdict(c),'max_probability_error':checked(h,b,c,mask,baseline)})
            rr=run(h,b,c,mask,test,override_count or count,0,workers,baseline);row={'h':h,'batch':b,'tag':tag,'mask':mask,'mapping': '/'.join('GPU' if mask>>i&1 else 'CPU' for i in range(5)),'workers':workers,**asdict(c),**rr,**(extra or {})};results.append(row);save();return row
        evaluate('CPU_FP32',base,0);evaluate('P2_CUDA_FP32',base,31,baseline=1)
        old=float(next(x for x in cmd('old',ROOT/f'models/h{h}.bin',b,*base.args()) if x.startswith('OLD,')).split(',')[1]);hist.append({'h':h,'batch':b,'tag':'P2_original_GPU_logits_only','ms':old})
        selected={}
        for precision in (0,1):
            # Restrict search to one precision to isolate numerical precision effects. FP16 is mixed storage/FP32 accumulation.
            aa=[val if c.half==precision else -100 for c,val in zip(configs,acc)]
            for label,cap in [('strict',.005),('relaxed',.02)]:
                if not any(ref-v<=cap for v in aa):
                    choices.append({'h':h,'batch':b,'precision':precision,'requirement':label,'status':'no feasible candidate','validation_ref':ref,'cap':cap});continue
                s,v,exact,trace=anneal(configs,weights,aa,ref,cap,366+precision);c=configs[s.idx];tag=f'SA_{"FP16" if precision else "FP32"}_{label}'
                choices.append({'h':h,'batch':b,'precision':precision,'requirement':label,'status':'selected','config':s.idx,'mask':s.mask,'workers':s.workers,**asdict(c),'validation_ref':ref,'validation_mode_estimate':acc[s.idx],'cap':cap,'cost':v,'exhaustive_cost':exact,'gap':v-exact})
                for t in trace:traces.append({'h':h,'batch':b,'tag':tag,**t})
                # Confirm exact mapping on validation, separately from precision-mode approximation.
                actual=run(h,b,c,s.mask,valid,vc,5000,s.workers if vc>=2*b else 1)['accuracy'];choices[-1]['validation_mapping_accuracy']=actual
                if ref-actual>cap+1e-10:choices[-1]['status']='mapping failed validation';continue
                evaluate(tag,c,s.mask,s.workers,extra={'cost':v,'validation_accuracy':actual,'cap':cap});selected[(precision,label)]=(c,s)
                if s.mask==31:
                    ms=float(next(x for x in cmd('resident',ROOT/f'models/h{h}.bin',b,*c.args()) if x.startswith('RESIDENT,')).split(',')[1]);hist.append({'h':h,'batch':b,'tag':tag,'ms':ms})
        # Always report same-shape fixed mixed precision even if strict optimizer rejected it.
        evaluate('GPU_mixed_FP16',replace(base,half=1),31)
        if opt.full_eval and h==128 and b==16:
            evaluate('full_CPU_FP32',base,0,override_count=10000)
            evaluate('full_P2_CUDA_FP32',base,31,baseline=1,override_count=10000)
            for (precision,label),(cc,ss) in selected.items():
                evaluate(f'full_SA_FP{16 if precision else 32}_{label}',cc,ss.mask,ss.workers,override_count=10000)
        # Explicit overlap experiment: independent batches across CPU/GPU. Same mask, same samples.
        mixed=next(((c,s) for c,s in selected.values() if 0<s.mask<31),(base,State(15,0)))
        for w in (1,2):evaluate(f'overlap_{w}',mixed[0],mixed[1].mask,w)
        # Sensitivity: perturb each selected strict precision configuration, preserving mapping. Physical resource sizes are fixed.
        for precision in (0,1):
            chosen=selected.get((precision,'strict')) or selected.get((precision,'relaxed'))
            if not chosen:continue
            c,s=chosen
            for factor in (.75,1.25):
                # Tile is a dimension; nearest compiled dimension to sqrt(factor)*tile changes threads/block.
                ts=min((6,8,10,12,16,20,24,32),key=lambda t:abs(t*t-c.tile*c.tile*factor))
                th=min(1024,max(32,round(c.threads*factor/32)*32));gr=round(c.grid*factor)
                for knob,new in [('tile',replace(c,tile=ts)),('threads',replace(c,threads=th)),('grid',replace(c,grid=gr))]:
                    tag=f'sens_{precision}_{knob}_{factor:.2f}'
                    try:row=evaluate(tag,new,s.mask,s.workers,extra={'factor':factor,'knob':knob});sensitivity.append({**row,'kind':'actual_launch','original_tile':c.tile,'original_threads':c.threads,'original_grid':c.grid})
                    except RuntimeError as exc:rejected.append({'h':h,'batch':b,'tag':tag,**asdict(new),'error':str(exc)});save()
                # Rerun SA with perturbed effective architecture budgets/transfer demand (model only); execute chosen real mapping.
                for knob in ('regs','shared','l1','l2','bytes','sync'):
                    ww=[graph_weights(p,h,b,k,device,{knob:factor}) for p,k in zip(ps,configs)];aa=[v if k.half==precision else -100 for k,v in zip(configs,acc)];cap=.005 if (precision,'strict') in selected else .02
                    ns,nv,ex,_=anneal(configs,ww,aa,ref,cap,366+precision);nc=configs[ns.idx];tag=f'sens_{precision}_{knob}_{factor:.2f}'
                    row=evaluate(tag,nc,ns.mask,ns.workers,extra={'factor':factor,'knob':knob,'cost':nv});sensitivity.append({**row,'kind':'model_perturbation','original_tile':c.tile,'original_threads':c.threads,'original_grid':c.grid,'exhaustive_cost':ex})
        save()
    print('Done:',opt.out,flush=True)
if __name__=='__main__':main()
