#!/usr/bin/env python3
"""Offline graph-Q variants and their three prescribed online evaluations."""
from __future__ import annotations
import gc, json, os, sys, time
from pathlib import Path
import numpy as np
import v21oc_oracle_continuous_adv as base

ROOT=base.ROOT
OUT=base.OUT / "diag_repeat" / "qvariants"
META=base.SEARCH_META
NODES=48765
BETA=6.0
TARGET_T=(0,50,100,150)
VARIANTS=[f"d{d}_s{s}_{agg}" for d in (1,2) for s in (1,2) for agg in ("hard","soft")]


def jwrite(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n"); tmp.replace(p)

def append_jsonl(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(obj,sort_keys=True,allow_nan=False)+"\n"); f.flush(); os.fsync(f.fileno())

def _source():
    meta=json.loads(META.read_text()); paths={k:base._local_path(v) for k,v in meta["files"].items()}
    obs=np.load(paths["observations"],mmap_mode="r",allow_pickle=False)
    acts=np.load(paths["action_chunks"],mmap_mode="r",allow_pickle=False)
    mean=np.asarray(meta["observation_mean"],np.float64); std=np.asarray(meta["observation_std"],np.float64)
    import h5py
    with h5py.File(base.DATA,"r") as h:
        names=meta["demo_order"]
        lengths=[int(h[f"data/{name}/actions"].shape[0]) for name in names]
    offsets=np.r_[0,np.cumsum(lengths)].astype(np.int64)
    if obs.shape!=(NODES,23) or acts.shape!=(NODES,35) or int(offsets[-1])!=NODES:
        raise RuntimeError(f"source shapes/offsets mismatch: obs={obs.shape}, actions={acts.shape}, rows={offsets[-1]}")
    return meta,obs,acts,mean,std,offsets

def _end_rows(offsets):
    n=int(offsets[-1]); last=np.empty(n,np.int64)
    for a,b in zip(offsets[:-1],offsets[1:]): last[int(a):int(b)]=int(b)-1
    row=np.arange(n,dtype=np.int64)
    return np.minimum(row+5,last),last

def _normalized_memmap(obs,mean,std,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        x=np.load(path,mmap_mode="r+",allow_pickle=False)
        if x.shape!=(NODES,23) or x.dtype!=np.float64: raise RuntimeError("normalized memmap schema mismatch")
        return x
    tmp=path.with_suffix(".npy.tmp")
    m=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float64,shape=(NODES,23)); m.flush(); del m
    tmp.replace(path); x=np.load(path,mmap_mode="r+",allow_pickle=False)
    for a in range(0,NODES,4096): x[a:a+4096]=(np.asarray(obs[a:a+4096],np.float64)-mean)/std
    x.flush(); return x

def _covariance_inverse(x,last,path):
    from scipy.spatial import cKDTree
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        inv=np.load(path,mmap_mode="r",allow_pickle=False)
        if inv.shape!=(NODES,23,23) or inv.dtype!=np.float64: raise RuntimeError("covariance inverse schema mismatch")
        return inv
    tree=cKDTree(x,compact_nodes=True,balanced_tree=True)
    dist,neighbors=tree.query(x,k=64,workers=-1)
    del dist,tree
    tmp=path.with_suffix(".npy.tmp")
    m=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float64,shape=(NODES,23,23)); m.flush(); del m
    tmp.replace(path); inv=np.load(path,mmap_mode="r+",allow_pickle=False)
    eye=np.eye(23,dtype=np.float64)
    for a in range(0,NODES,256):
        b=min(NODES,a+256); ix=neighbors[a:b]
        valid=(ix!=last[ix]); changes=np.asarray(x[np.minimum(ix+1,NODES-1)]-x[ix],np.float64)
        count=valid.sum(axis=1)
        if np.any(count<2): raise RuntimeError(f"too few local changes for covariance rows {a}:{b}")
        changes*=valid[:,:,None]
        mu=changes.sum(axis=1)/count[:,None]
        centered=(changes-mu[:,None,:])*valid[:,:,None]
        cov=np.einsum("bki,bkj->bij",centered,centered,optimize=True)/(count-1)[:,None,None]
        diag=np.diagonal(cov,axis1=1,axis2=2).mean(axis=1)
        eps=1e-3*diag
        cov+=eps[:,None,None]*eye[None,:,:]
        inv[a:b]=np.linalg.inv(cov)
    inv.flush(); del neighbors
    return inv

def _calibrate_kappas(x,inv,offsets):
    d1=[]; d2=[]
    for k in range(1,11):
        starts=np.concatenate([np.arange(int(a),int(b)-k,dtype=np.int64) for a,b in zip(offsets[:-1],offsets[1:])])
        delta=np.asarray(x[starts]-x[starts+k],np.float64)
        e=np.linalg.norm(delta,axis=1)/k
        q=np.einsum("ni,nij,nj->n",delta,np.asarray(inv[starts],np.float64),delta,optimize=True)
        d1.append(e); d2.append(np.sqrt(np.maximum(q,0.0))/k)
    p1=float(np.percentile(np.concatenate(d1),10)); p2=float(np.percentile(np.concatenate(d2),10))
    if not (p1>0 and p2>0): raise RuntimeError(f"invalid kappa percentiles {p1},{p2}")
    return {"d1_p10_d_over_k":p1,"d2_p10_d_over_k":p2,"kappa_d1":1.0/p1,"kappa_d2":1.0/p2}

def _fit_s2(x,acts,obs,ends,path):
    path=Path(path)
    if path.exists():
        z=np.load(path,allow_pickle=False); return {k:z[k] for k in z.files}
    gripper=np.asarray(obs[:,7],np.float64)>=0.02
    delta=np.asarray(x[ends]-x,np.float64)
    result={}
    for name,mask in (("open",gripper),("closed",~gripper)):
        X=np.asarray(acts[mask],np.float64); Y=delta[mask]
        xm=X.mean(axis=0); ym=Y.mean(axis=0); Xc=X-xm; Yc=Y-ym
        gram=Xc.T@Xc + 1e-3*np.eye(X.shape[1]); cross=Xc.T@Yc
        W=np.linalg.solve(gram,cross); b=ym-xm@W
        pred=X@W+b; resid=Y-pred
        sse=np.sum(resid*resid,axis=0); sst=np.sum((Y-ym)**2,axis=0)
        r2=np.where(sst>0,1-sse/sst,np.nan)
        result[name+"_W"]=W; result[name+"_b"]=b; result[name+"_r2"]=r2
        result[name+"_rows"]=np.asarray([len(X)],np.int64)
    path.parent.mkdir(parents=True,exist_ok=True); np.savez(path,**result)
    return result

def _collect_decisions(x,acts,meta,mean,std,support_chunks,offsets):
    source=base._jsonl_read(base.OUT/"diag/oracle/decisions.jsonl")
    targeted=sorted([r for r in source if int(r["t"]) in TARGET_T],key=lambda r:(int(r["seed"]),int(r["decision"])))
    repeat_rows=base._jsonl_read(base.OUT/"diag_repeat/repeats/decisions.jsonl")
    r1={(int(r["seed"]),int(r["decision"])):r for r in repeat_rows if int(r["r"])==1}
    if len(targeted)!=116 or len(r1)!=116: raise RuntimeError(f"decision/r1 rows mismatch {len(targeted)}/{len(r1)}")
    # Load r0 candidate outcomes from oracle episode logs.
    r0_by={}
    files={}
    for d in targeted:
        seed,idx=int(d["seed"]),int(d["decision"])
        if seed not in files: files[seed]=base._jsonl_read(base.OUT/f"diag/oracle/episodes/seed_{seed}.jsonl")
        rows=sorted([r for r in files[seed] if int(r["decision"])==idx],key=lambda r:int(r["candidate"]))
        if len(rows)!=32: raise RuntimeError(f"r0 candidate rows missing {seed}:{idx}")
        r0_by[(seed,idx)]=rows
    arrays={k:np.lib.format.open_memmap(OUT/f"candidate_{k}.npy",mode="w+",dtype=np.float64,shape=(116,32,23)) for k in ("s1","s2")}
    outcome=np.zeros((116,32),np.uint8); choices=np.zeros((116,4),np.int64); scores=np.zeros((116,32),np.float64)
    record=[]; ends,last=_end_rows(offsets)
    for di,d in enumerate(targeted):
        seed,idx=int(d["seed"]),int(d["decision"]); key=(seed,idx)
        r1success=np.asarray(r1[key]["candidate_success"],bool)
        r0success=np.asarray([bool(q["success"]) for q in r0_by[key]],bool)
        if len(r1success)!=32: raise RuntimeError("r1 candidate schema mismatch")
        outcome[di]=r0success.astype(np.uint8)+r1success.astype(np.uint8)
        dec=next(r for r in source if int(r["seed"])==seed and int(r["decision"])==idx)
        base_npz=base.OUT/f"diag/baseline_100k/episodes/seed_{seed}.npz"
        with np.load(base_npz,allow_pickle=False) as z:
            obs=np.asarray(z["observation"][idx],np.float64)
            s=((obs-mean)/std)
            props=np.asarray(z["proposals"][idx,:,:35],np.float64)
            rows=np.asarray(z["support_rows"][idx],np.int64)
            refs=np.asarray(support_chunks[rows],np.float64)
            costs=np.load(base.GRAPH/"cost_steps.npy",mmap_mode="r",allow_pickle=False)
            adv,end=base._advantages_by_row(offsets,costs)
            lambdas,_,resid,_,_=base._project_candidates(props,refs,np.asarray(meta["action_chunk_std_35d"],np.float64),adv[rows])
            drows=np.asarray(x[ends[rows]]-x[rows],np.float64)
            arrays["s1"][di]=s+(lambdas@drows)
            scores[di]=np.asarray(z["vprime"][idx],np.float64)
            critic=np.asarray(z["vprime"][idx],np.float64)+np.maximum(0.0,np.asarray(z["u"][idx],np.float64)-base.TAU)
            choices[di]=[int(dec["selected_index"]),int(base._select(z["vprime"][idx],z["u"][idx],z["nearest_A"][idx],lambdas@adv[rows],z["proposals"][idx],None if np.all(np.isnan(z["previous_proposal"][idx])) else z["previous_proposal"][idx],continuous=True)[0]),int(np.argmax(z["vprime"][idx])),int(np.argmax(critic))]
            action=props
            grip="open" if obs[7]>=0.02 else "closed"
            model=_fit_model_cache
            pred=action@model[grip+"_W"]+model[grip+"_b"]
            arrays["s2"][di]=s+pred
        record.append({"seed":seed,"decision":idx,"t":int(d["t"]),"candidate_success_count":outcome[di].tolist(),"choices":choices[di].tolist(),"projection_residuals":resid.tolist()})
    for a in arrays.values(): a.flush()
    return targeted,outcome,choices,scores,record

# populated once in offline stage for compact helper above
_fit_model_cache={}

def _score_gpu(points,metric,costs,x_gpu,inv_gpu,kappa,agg,device):
    global _Q_KERNELS
    import jax
    import jax.numpy as jnp
    if _Q_KERNELS is None: _Q_KERNELS=_make_q_kernels()
    q=jax.device_put(np.asarray(points,np.float64).reshape(-1,23),device)
    out=[]
    kernel=_Q_KERNELS[(metric,agg)]
    for a in range(0,len(q),4):
        value=kernel(q[a:a+4],x_gpu,inv_gpu,costs,jnp.asarray(kappa,dtype=jnp.float64))
        out.append(np.asarray(jax.device_get(value),np.float64))
    return np.concatenate(out)

def _make_q_kernels():
    import jax
    import jax.numpy as jnp
    def d1hard(q,x,inv,c,k):
        d2=jnp.sum(q*q,axis=1)[:,None]+jnp.sum(x*x,axis=1)[None,:]-2.0*(q@x.T)
        return jnp.min(jnp.sqrt(jnp.maximum(d2,0.0))*k+c[None,:],axis=1)
    def d1soft(q,x,inv,c,k):
        d2=jnp.sum(q*q,axis=1)[:,None]+jnp.sum(x*x,axis=1)[None,:]-2.0*(q@x.T)
        v=jnp.sqrt(jnp.maximum(d2,0.0))*k+c[None,:]
        return -jax.scipy.special.logsumexp(-BETA*v,axis=1)/BETA
    def d2values(q,x,inv,k):
        delta=q[:,None,:]-x[None,:,:]
        trans=jnp.einsum("bni,nij->bnj",delta,inv,optimize=True)
        return jnp.sqrt(jnp.maximum(jnp.sum(trans*delta,axis=-1),0.0))*k
    def d2hard(q,x,inv,c,k): return jnp.min(d2values(q,x,inv,k)+c[None,:],axis=1)
    def d2soft(q,x,inv,c,k): return -jax.scipy.special.logsumexp(-BETA*(d2values(q,x,inv,k)+c[None,:]),axis=1)/BETA
    return {(1,"hard"):jax.jit(d1hard),(1,"soft"):jax.jit(d1soft),
            (2,"hard"):jax.jit(d2hard),(2,"soft"):jax.jit(d2soft)}

_Q_KERNELS=None

def _summary(outcome,choices,qvalues,decisions,kappas,model,records):
    groups={"overall":list(range(116))}; groups.update({str(t):[i for i,d in enumerate(decisions) if int(d["t"])==t] for t in TARGET_T})
    result={"variants":{},"baseline_rules":{},"groups":{},"kappas":kappas,
            "s2_r2_by_dimension_open":np.asarray(model["open_r2"]).tolist(),
            "s2_r2_by_dimension_closed":np.asarray(model["closed_r2"]).tolist(),
            "s1_projection_residual_mean":float(np.mean([v for r in records for v in r["projection_residuals"]]))}
    labels=("existing_rule","continuous_A","argmax_vprime","critic_argmax","candidate_mean")
    for g,ix in groups.items():
        ix=np.asarray(ix,np.int64); succ=outcome[ix].astype(np.float64)/2.0
        result["groups"][g]={"decision_count":len(ix),"baseline_rule_selected_two_run_success_rate_mean":{name:float(np.mean([outcome[j,choices[j,k]]/2.0 for j in ix])) for k,name in enumerate(labels[:4])},"candidate_32_mean":float(np.mean(succ))}
        for v in VARIANTS:
            q=qvalues[v][ix]; order=np.argsort(q,axis=1,kind="stable"); best=order[:,0]
            minima=q.min(axis=1)
            best=np.asarray([int(np.flatnonzero(qr-minq<1e-6)[0]) for qr,minq in zip(q,minima)],np.int64)
            top4=order[:,:4]
            val={"selected_candidate_two_run_success_rate_mean":float(np.mean(succ[np.arange(len(ix)),best])),
                 "top4_candidate_two_run_success_rate_mean":float(np.mean(np.take_along_axis(succ,top4,axis=1))),
                 "tie_decision_fraction":float(np.mean((np.sort(q,axis=1)[:,1]-np.sort(q,axis=1)[:,0])<1e-6))}
            result["variants"].setdefault(v,{})[g]=val
    result["candidate_mean_all_groups"]={g:result["groups"][g]["candidate_32_mean"] for g in groups}
    best=[]
    group_order=["overall","0","50","100","150"]
    for v in VARIANTS:
        for g in group_order:
            best.append((result["variants"][v][g]["selected_candidate_two_run_success_rate_mean"],v,g))
    result["online_winner"]={"variant":max(best,key=lambda x:x[0])[1],"row":max(best,key=lambda x:x[0])[2],"value":max(best,key=lambda x:x[0])[0]}
    result["candidate_success_count_distribution_0_to_2"]={g:np.bincount(outcome[np.asarray(ix)].ravel(),minlength=3).tolist() for g,ix in groups.items()}
    return result

def offline():
    started=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True)
    meta,obs,acts,mean,std,offsets=_source(); x=_normalized_memmap(obs,mean,std,OUT/"cache/normalized_obs.npy")
    ends,last=_end_rows(offsets); np.save(OUT/"cache/end_rows.npy",ends); inv=_covariance_inverse(x,last,OUT/"cache/local_cov_inverse.npy")
    kappas=_calibrate_kappas(x,inv,offsets); np.savez(OUT/"cache/kappa.npz",**kappas)
    model0=_fit_s2(x,acts,obs,ends,OUT/"cache/s2_ridge.npz")
    global _fit_model_cache
    _fit_model_cache={"open_W":model0["open_W"],"open_b":model0["open_b"],"closed_W":model0["closed_W"],"closed_b":model0["closed_b"]}
    model={"open_r2":model0["open_r2"],"closed_r2":model0["closed_r2"]}
    dec,outcome,choices,scores,records=_collect_decisions(x,acts,meta,mean,std,acts,offsets)
    np.save(OUT/"candidate_success_count.npy",outcome); np.save(OUT/"baseline_choices.npy",choices)
    xgpu=None; invgpu=None; costs_gpu=None
    import jax
    jax.config.update("jax_enable_x64",True)
    devices=jax.devices()
    if not devices or devices[0].platform not in ("gpu","cuda"): raise RuntimeError(f"GPU is required for full-node Q evaluation: {devices}")
    device=devices[0]
    xgpu=jax.device_put(np.asarray(x),device)
    invgpu=jax.device_put(np.asarray(inv),device)
    costs=np.load(base.GRAPH/"cost_steps.npy",mmap_mode="r",allow_pickle=False)
    costs_gpu=jax.device_put(np.asarray(costs,np.float64),device)
    qvalues={}
    for s in (1,2):
        points=np.asarray(np.load(OUT/f"candidate_s{s}.npy",mmap_mode="r",allow_pickle=False),np.float64).reshape(-1,23)
        for d,k in ((1,kappas["kappa_d1"]),(2,kappas["kappa_d2"])):
            for agg in ("hard","soft"):
                q=_score_gpu(points,d,costs_gpu,xgpu,invgpu,k,agg,device).reshape(116,32)
                name=f"d{d}_s{s}_{agg}"; np.save(OUT/f"q_{name}.npy",q); qvalues[name]=q
                del q
    qsummary=_summary(outcome,choices,qvalues,dec,kappas,model,records)
    jwrite(OUT/"offline_summary.json",qsummary)
    jwrite(OUT/"offline_decisions.json",{"decisions":records,"winner":qsummary["online_winner"]})
    resource={"stage":"offline_qvariants","wall_seconds":time.perf_counter()-started,"node_count":NODES,"candidate_queries":116*32,"variant_count":8,"memory_cap_bytes":int(os.environ["V21OC_MEMORY_CAP_BYTES"]),"exit_code":0}
    jwrite(OUT/"offline_resources.json",resource); print(json.dumps({"winner":qsummary["online_winner"],"resources":resource},indent=2),flush=True)

def online(step:int):
    import jax
    summary=json.loads((OUT/"offline_summary.json").read_text()); winner=summary["online_winner"]; variant=winner["variant"]
    d,s,agg=variant.split("_"); metric=int(d[1]); successor=int(s[1]);
    qnodes=np.load(OUT/"cache/normalized_obs.npy",mmap_mode="r",allow_pickle=False)
    endmap=np.load(OUT/"cache/end_rows.npy",mmap_mode="r",allow_pickle=False)
    inv=np.load(OUT/"cache/local_cov_inverse.npy",mmap_mode="r",allow_pickle=False)
    costs=np.load(base.GRAPH/"cost_steps.npy",mmap_mode="r",allow_pickle=False)
    m=json.loads(META.read_text())
    modelz=np.load(OUT/"cache/s2_ridge.npz",allow_pickle=False)
    kap=np.load(OUT/"cache/kappa.npz",allow_pickle=False); k=float(kap[f"kappa_d{metric}"])
    jax.config.update("jax_enable_x64",True)
    devices=jax.devices(); device=devices[0]
    if device.platform not in ("gpu","cuda"): raise RuntimeError(f"GPU required: {devices}")
    xg=jax.device_put(np.asarray(qnodes),device)
    ig=jax.device_put(np.asarray(inv),device)
    cg=jax.device_put(np.asarray(costs,np.float64),device)
    original=base._candidate_record
    def q_record(actor_info,observation,seed,decision,eval_id,support,previous,*,continuous=False,project=True):
        q_started=time.perf_counter()
        action,elapsed,detail=original(actor_info,observation,seed,decision,eval_id,support,previous,continuous=False,project=True)
        query=(np.asarray(observation,np.float64)-np.asarray(m["observation_mean"],np.float64))/np.asarray(m["observation_std"],np.float64)
        if successor==1:
            rows=np.asarray(detail["support_rows"],np.int64); lambdas=np.asarray(detail["lambdas"],np.float64)
            # Support rows are graph-subset rows; both arrays are memmaps.
            xcpu=qnodes
            delta=np.asarray(xcpu[np.asarray(endmap[rows],np.int64)]-xcpu[rows],np.float64)
            points=query[None,:]+lambdas@delta
        else:
            actions=np.asarray(detail["proposals"][:,:35],np.float64)
            gripper=float(np.asarray(observation)[7]); group="open" if gripper>=0.02 else "closed"
            points=query[None,:]+actions@np.asarray(modelz[group+"_W"])+np.asarray(modelz[group+"_b"])
        q=_score_gpu(points,metric,cg,xg,ig,k,agg,device)
        qmin=float(np.min(q)); chosen=int(np.flatnonzero(q-qmin<1e-6)[0])
        ordered=np.sort(q); tie=bool(len(ordered)>1 and ordered[1]-ordered[0]<1e-6)
        detail["selected_index"]=chosen; detail["q_g_selected"]=float(q[chosen]); detail["q_g_tie"]=tie
        detail["selected_A_nearest"]=float(detail["nearest_A"][chosen]); detail["selected_A_tilde"]=float(detail["continuous_A"][chosen])
        detail["selected_u"]=float(detail["u"][chosen]); detail["selected_score"]=float(detail["scores"][chosen])
        detail["stage"]="q_g"
        return np.clip(np.asarray(detail["prefixes"][chosen]),-1.0,1.0),elapsed+(time.perf_counter()-q_started),detail
    base._candidate_record=q_record
    # Load context into task-local cache; actor and GPU Q arrays remain in the parent.
    oldout=base.OUT; base.OUT=base.OUT/"diag_repeat"
    try: fields,data,context,support=base._load_context()
    finally: base.OUT=oldout
    actor=base._load_agent(context,step)
    target=OUT/f"online/{variant}/step_{step}/episodes.jsonl"
    done={int(r["seed"]) for r in base._jsonl_read(target)}
    tasks=[{"kind":"eval","seed":seed,"eval_id":f"qg-{variant}-{step}-{seed}","capture_candidates":False} for seed in range(1000,1050) if seed not in done]
    if tasks:
        pool=base.WorkerPool(10); results=[]; start=time.perf_counter()
        def persist(row):
            append_jsonl(target,{k:v for k,v in row.items() if k!="worker_id"})
        try:
            results,inference,wall=pool.run(tasks,{t["eval_id"]:actor for t in tasks},support,continuous=False,capture_candidates=False,callback=persist)
        finally: memory=pool.close()
        core=base._stage_metrics(f"online_{step}",start,len(results),len(tasks),inference,wall,memory,10)
        core.update({"variant":variant,"winner_row":winner["row"],"memory_cap_bytes":int(os.environ["V21OC_MEMORY_CAP_BYTES"]),"exit_code":0})
        jwrite(OUT/f"online/{variant}/step_{step}/core_resources.json",core)
    rows=base._jsonl_read(target); rows.sort(key=lambda r:int(r["seed"]))
    if len(rows)!=50: raise RuntimeError(f"online episodes incomplete for step {step}: {len(rows)}/50")
    summary_ep={"step":step,"variant":variant,"seed_count":len(rows),"success_count":sum(bool(r["success"]) for r in rows),"success_rate":float(np.mean([bool(r["success"]) for r in rows])),"length_p50":float(np.median([int(r["length"]) for r in rows])),"old_v21s2_rule_success_count":{100000:40,200000:32,300000:24}[step],"old_v21s2_rule_success_rate":{100000:0.8,200000:0.64,300000:0.48}[step],"old_three_checkpoint_average_success_count":32.0}
    jwrite(OUT/f"online/{variant}/step_{step}/summary.json",summary_ep)
    print(json.dumps(summary_ep,indent=2),flush=True)
    del fields,data,context,support,actor; base._candidate_record=original; jax.clear_caches(); gc.collect()

def main():
    if len(sys.argv)<2: raise SystemExit("usage: v21oc_qvariants.py offline|online STEP")
    if sys.argv[1]=="offline": offline()
    elif sys.argv[1]=="online" and len(sys.argv)==3: online(int(sys.argv[2]))
    else: raise SystemExit("invalid stage")
if __name__=="__main__": main()
