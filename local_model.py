#!/usr/bin/env python3
"""Illustrative offline model, NOT Jetson measurements or a validated timing predictor.
Historical square-GEMM data provide a throughput proxy; local x86 CPU timings
are not ARM timings. Transfer rate and elementwise costs are scenario assumptions.
No classification labels, no GPU execution, FP32 only in annealing.
"""
from optimize import *
R=ROOT/'results/local'
local=list(csv.DictReader((R/'cpu_synthetic.csv').open()))
hist=list(csv.DictReader((ROOT/'baseline/matrix_benchmark.csv').open()))
# CC 8.7 reference assumptions, not queried on this run.
dev={'sms':8,'threads_sm':1536,'regs_sm':65536,'shared_sm':167936,'l2':2097152,'l1_unified':192*1024}
# Historical median throughput at each tile and unroll mode, across square shapes.
ref={}
for tile,un in itertools.product((8,16,32),(0,1)):
    rows=[r for r in hist if int(r['tile'])==tile and r['kernel']==('tiled_unrolled' if un else 'tiled_loop')]
    ref[tile,un]=(statistics.median(float(r['gflops']) for r in rows),statistics.median(float(r['registers_per_thread']) for r in rows),statistics.median(float(r['active_blocks_per_sm']) for r in rows))
# Smallest historical measured square GEMM latency is an illustrative fixed per-stage floor,
# not a measured launch or elementwise latency.
floor=min(float(r['elapsed_ms']) for r in hist)
cs=[Config(tile=t,threads=th,grid=g,unroll=u,fast=0,half=0) for t,th,g,u in itertools.product((8,16,32),(128,256,320),(75,100,125),(0,1))]
def prof(h,b,c,r,bw=10):
    cp=[float(r[k]) for k in ('gemm1_ms','relu_ms','gemm2_ms','bias_ms','softmax_ms')]; ns=[]; rate,regs,active=ref[c.tile,c.unroll]
    for i,ct in enumerate(cp):
        gemm=i in (0,2); k=3072 if i==0 else h; width=h if i<2 else 10; logical=b*width if i!=4 else b
        threads=c.tile**2 if gemm else c.threads; blocks=max(1,math.ceil((math.ceil(b/c.tile)*math.ceil(width/c.tile) if gemm else math.ceil(logical/threads))*c.grid/100)); sh=8*c.tile**2 if gemm else 0
        reg=regs if gemm else 24 # illustrative register assumption for non-GEMM
        ac=int(active) if gemm else max(1,min(16,1536//threads,65536//int(reg*threads)))
        ac=min(ac,1536//threads)
        # Historical square-GEMM rate is not validated for these rectangular matrices.
        fill=max(.125,min(1,blocks/8)); gpu=floor+ (2*b*width*k/(rate*1e6*fill) if gemm else (4*2*b*width)/(bw*1e6))
        ns.append(dict(i=i,cpu=ct,gpu=gpu,regs=reg,shared=sh,active=ac,threads=threads,blocks=blocks,barriers=2*math.ceil(k/c.tile) if gemm else 0))
    es=[dict(i=i,bytes=n,up=n/(bw*1e6)+floor,down=n/(bw*1e6)+floor) for i,n in enumerate([4*b*3072,4*b*h,4*b*h,4*b*10,4*b*10,4*b*10])]
    return {'nodes':ns,'edges':es}
# No measured accuracy is passed as evidence. Equal placeholder values disable the
# accuracy penalty solely for this FP32-only structural scenario.
choices=[]; sens=[]; traces=[]; weight_rows=[]
for r in local:
    if r['precision']!='FP32':continue
    h,b=int(r['h']),int(r['batch']); ps=[prof(h,b,c,r) for c in cs]; ws=[graph_weights(p,h,b,c,dev) for p,c in zip(ps,cs)]; a=[0.]*len(cs)
    def search(w):return anneal(cs,w,a,0.,0.,366)
    def row(s,cost,ex):return dict(source='OFFLINE_SCENARIO_NOT_JETSON_MEASUREMENT',h=h,batch=b,mask=s.mask,mapping='/'.join('GPU' if s.mask>>i&1 else 'CPU' for i in range(5)),workers=s.workers,**asdict(cs[s.idx]),cost=cost,exhaustive=ex,gap=cost-ex)
    s,v,ex,tr=search(ws); choices.append(row(s,v,ex));
    for t in tr:traces.append(dict(h=h,batch=b,**t))
    for n in ws[s.idx][0]:weight_rows.append(dict(h=h,batch=b,kind='node',**n))
    for e in ws[s.idx][1]:weight_rows.append(dict(h=h,batch=b,kind='edge',**e))
    for knob in ('regs','shared','l1','l2','bytes','sync','grid','transfer_bw'):
        for fac in (.75,1.25):
            w=[graph_weights(prof(h,b,c,r,10*fac),h,b,c,dev) for c in cs] if knob=='transfer_bw' else [graph_weights(p,h,b,c,dev,{knob:fac}) for p,c in zip(ps,cs)]
            ss,vv,ee,_=search(w);sens.append(dict(**row(ss,vv,ee),knob=knob,factor=fac,nominal_cost=v))
for n,rr in [('model_choices',choices),('model_sensitivity',sens),('model_trace',traces),('model_selected_weights',weight_rows)]:write_csv(R/(n+'.csv'),rr)
(R/'model_assumptions.json').write_text(json.dumps({'historical_median_square_gflops':{str(k):v[0] for k,v in ref.items()},'historical_min_square_ms_proxy':floor,'assumed_transfer_GB_s':10,'device_reference_assumptions':dev,'accuracy_penalty':'disabled: FP32-only structural scenario, no labels','provenance':'offline analytical scenario, not hardware performance measurements'},indent=2))
