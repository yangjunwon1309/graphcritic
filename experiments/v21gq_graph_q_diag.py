#!/usr/bin/env python3
"""v2.1gq offline counterfactual graph-Q diagnosis."""
from __future__ import annotations
import gc, hashlib, json, math, multiprocessing as mp, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import v21oc_oracle_continuous_adv as base

ROOT=base.ROOT
OUT=ROOT/"outputs/robomimic/square_mh/v21oc/graph_q"
META=base.SEARCH_META
TARGET_T=(0,50,100,150); N=48765; BETA=6.0; TAU=6.2074664116
VARIANTS=[f"d{d}_s{s}_{agg}" for d in (1,2) for s in (0,1,2) for agg in ("hard","soft")]
GROUPS={"ee_pos":slice(0,3),"ee_quat":slice(3,7),"gripper":slice(7,9),"nut_pos":slice(16,19),"nut_quat":slice(19,23),"nut_ee_relative":slice(9,16)}

def jw(path,obj):
 p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+".tmp"); tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n"); tmp.replace(p)
def jl(path,obj):
 p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
 with p.open("a") as f: f.write(json.dumps(obj,sort_keys=True,allow_nan=False)+"\n"); f.flush(); os.fsync(f.fileno())
def readjl(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def pct(x,q):
 x=np.asarray(x,dtype=np.float64); x=x[np.isfinite(x)]
 return float(np.percentile(x,q)) if len(x) else None
def mean(x):
 x=np.asarray(x,dtype=np.float64); x=x[np.isfinite(x)]
 return float(x.mean()) if len(x) else None

def source():
 meta=json.loads(META.read_text()); paths={k:base._local_path(v) for k,v in meta["files"].items()}
 obs=np.load(paths["observations"],mmap_mode="r",allow_pickle=False); acts=np.load(paths["action_chunks"],mmap_mode="r",allow_pickle=False)
 mu=np.asarray(meta["observation_mean"],np.float64); sd=np.asarray(meta["observation_std"],np.float64)
 import h5py
 with h5py.File(base.DATA,"r") as h: lengths=[int(h[f"data/{name}/actions"].shape[0]) for name in meta["demo_order"]]
 offsets=np.r_[0,np.cumsum(lengths)].astype(np.int64)
 if obs.shape!=(N,23) or acts.shape!=(N,35) or offsets[-1]!=N: raise RuntimeError(f"schema {obs.shape} {acts.shape} {offsets[-1]}")
 return meta,paths,obs,acts,mu,sd,offsets
def end_rows(offsets):
 last=np.empty(N,np.int64); demo=np.empty(N,np.int16)
 for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:])): last[a:b]=b-1; demo[a:b]=i
 row=np.arange(N,dtype=np.int64); return np.minimum(row+5,last),last,demo
def make_x(obs,mu,sd):
 p=OUT/"cache/normalized_obs.npy"; p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists(): return np.load(p,mmap_mode="r",allow_pickle=False)
 x=np.lib.format.open_memmap(p,mode="w+",dtype=np.float64,shape=(N,23))
 for a in range(0,N,4096): x[a:a+4096]=(np.asarray(obs[a:a+4096],np.float64)-mu)/sd
 x.flush(); return x
def local_inverse(x,last):
 from scipy.spatial import cKDTree
 p=OUT/"cache/local_cov_inverse.npy"
 if p.exists(): return np.load(p,mmap_mode="r",allow_pickle=False)
 tree=cKDTree(x,compact_nodes=True,balanced_tree=True); _,near=tree.query(x,k=64,workers=-1); del tree
 out=np.lib.format.open_memmap(p,mode="w+",dtype=np.float64,shape=(N,23,23)); eye=np.eye(23)
 epsvals=np.lib.format.open_memmap(OUT/"cache/cov_epsilon.npy",mode="w+",dtype=np.float64,shape=(N,))
 for a in range(0,N,256):
  b=min(N,a+256); ix=near[a:b]; valid=ix!=last[ix]; nxt=np.minimum(ix+1,N-1)
  ch=np.asarray(x[nxt]-x[ix],np.float64); cnt=valid.sum(1); ch*=valid[:,:,None]
  avg=ch.sum(1)/cnt[:,None]; centered=(ch-avg[:,None,:])*valid[:,:,None]
  cov=np.einsum("bki,bkj->bij",centered,centered,optimize=True)/(cnt-1)[:,None,None]
  eps=1e-3*np.diagonal(cov,axis1=1,axis2=2).mean(1); epsvals[a:b]=eps
  vals,vec=np.linalg.eigh(cov); vals=np.maximum(vals,eps[:,None]); out[a:b]=np.einsum("bik,bk,bjk->bij",vec,1/vals,vec,optimize=True)
  if a%4096==0: print(json.dumps({"stage":"covariance","rows":b}),flush=True)
 out.flush(); epsvals.flush(); return out
def calibrate(x,inv,offsets):
 byk={}; all1=[]; all2=[]
 for k in (1,2,5,10,20):
  starts=np.concatenate([np.arange(int(a),int(b)-k,dtype=np.int64) for a,b in zip(offsets[:-1],offsets[1:])])
  delta=np.asarray(x[starts]-x[starts+k],np.float64); d1=np.linalg.norm(delta,axis=1)/k
  q=np.einsum("ni,nij,nj->n",delta,np.asarray(inv[starts]),delta,optimize=True); d2=np.sqrt(np.maximum(q,0))/k
  byk[str(k)]={"d1_p10":pct(d1,10),"d1_p50":pct(d1,50),"d1_p90":pct(d1,90),"d2_p10":pct(d2,10),"d2_p50":pct(d2,50),"d2_p90":pct(d2,90)}
  if k<=10: all1.extend(d1.tolist()); all2.extend(d2.tolist())
 p1=float(np.percentile(all1,10)); p2=float(np.percentile(all2,10))
 return {"kappa_d1":1/p1,"kappa_d2":1/p2,"d1_p10_d_over_k":p1,"d2_p10_d_over_k":p2,"d_over_k":byk}

def phi(actions):
 a=np.asarray(actions,dtype=np.float64).reshape(-1,5,7)
 return np.concatenate([a[:,:,:3].sum(1),a[:,:,3:6].sum(1),a[:,:,6],np.ones((len(a),1))],axis=1)
def fit_ridge(X,Y):
 xm=X.mean(0); ym=Y.mean(0); xc=X-xm; yc=Y-ym
 W=np.linalg.solve(xc.T@xc+1e-3*np.eye(X.shape[1]),xc.T@yc); b=ym-xm@W
 pred=X@W+b; sse=((Y-pred)**2).sum(0); sst=((Y-ym)**2).sum(0); r2=np.where(sst>0,1-sse/sst,np.nan)
 return W,b,r2
def fit_s2(x,acts,obs,ends,demo):
 gr=(np.asarray(obs[:,7])>=0.02); Y=np.asarray(x[ends]-x,np.float64); X=phi(acts); model={}
 for g,mask in (("open",gr),("closed",~gr)):
  W,b,r2=fit_ridge(X[mask],Y[mask]); model[g+"_W"]=W; model[g+"_b"]=b; model[g+"_r2"]=r2; model[g+"_rows"]=int(mask.sum())
 # Demo-grouped 5-fold out-of-fold predictions for the s2 data-check errors.
 oof=np.empty_like(Y); fold_stats={}
 for f in range(5):
  train=(demo%5)!=f; held=~train
  for g,grmask in (("open",gr),("closed",~gr)):
   tr=train&grmask; te=held&grmask
   W,b,_=fit_ridge(X[tr],Y[tr]); oof[te]=X[te]@W+b
 model["oof_prediction"]=oof; model["phi_rows"]=int(len(X)); return model

def get_targeted(x,acts,meta,mu,sd,offsets,ends):
 source_rows=readjl(base.OUT/"diag/oracle/decisions.jsonl")
 target=sorted((r for r in source_rows if int(r["t"]) in TARGET_T),key=lambda r:(int(r["seed"]),int(r["decision"])))
 repeat=readjl(base.OUT/"diag_repeat/repeats/decisions.jsonl"); r1={(int(r["seed"]),int(r["decision"])):r for r in repeat if int(r["r"])==1}
 if len(target)!=116 or len(r1)!=116: raise RuntimeError(f"target/r1 {len(target)}/{len(r1)}")
 costs=np.load(base.GRAPH/"cost_steps.npy",mmap_mode="r",allow_pickle=False); adv,_=base._advantages_by_row(offsets,costs)
 s1=np.lib.format.open_memmap(OUT/"candidate_s1.npy",mode="w+",dtype=np.float64,shape=(116,32,23)); s2=np.lib.format.open_memmap(OUT/"candidate_s2.npy",mode="w+",dtype=np.float64,shape=(116,32,23))
 labels=np.zeros((116,32),np.float64); r0=np.zeros((116,32),np.uint8); r1arr=np.zeros((116,32),np.uint8)
 scores={k:np.zeros((116,32),np.float64) for k in ("critic_sigma","vprime","A_tilde","A_jstar","u")}; choice=np.zeros((116,),np.int64); details=[]
 per_seed={}
 for di,d in enumerate(target):
  seed,dec=int(d["seed"]),int(d["decision"]); k=(seed,dec); rep=r1[k]
  if seed not in per_seed:
   with np.load(base.OUT/f"diag/baseline_100k/episodes/seed_{seed}.npz",allow_pickle=False) as z: per_seed[seed]={n:np.asarray(z[n]) for n in z.files}
  z=per_seed[seed]; state=np.asarray(z["observation"][dec],np.float64); xq=(state-mu)/sd; rows=np.asarray(z["support_rows"][dec],np.int64); refs=np.asarray(acts[rows],np.float64); proposals=np.asarray(z["proposals"][dec,:,:35],np.float64)
  lamb,_,resid,_,_=base._project_candidates(proposals,refs,np.asarray(meta["action_chunk_std_35d"],np.float64),adv[rows]); ds=np.asarray(x[ends[rows]]-x[rows],np.float64)
  s1[di]=xq+lamb@ds
  a=proposals; s2[di]=xq+phi(a)@model_full["open_W"] if state[7]>=0.02 else xq+phi(a)@model_full["closed_W"]
  r0rows=readjl(base.OUT/f"diag/oracle/episodes/seed_{seed}.jsonl"); r0rows=sorted((r for r in r0rows if int(r["decision"])==dec),key=lambda r:int(r["candidate"]))
  if len(r0rows)!=32: raise RuntimeError(f"r0 rows {seed}/{dec}/{len(r0rows)}")
  r0[di]=[bool(q["success"]) for q in r0rows]; r1arr[di]=rep["candidate_success"]
  labels[di]=(r0[di].astype(float)+r1arr[di])/2
  vp=np.asarray(z["vprime"][dec],np.float64); u=np.asarray(z["u"][dec],np.float64); nearA=np.asarray(z["nearest_A"][dec],np.float64); sigma=vp+np.maximum(0,u-TAU)
  tilde=lamb@adv[rows]
  scores["critic_sigma"][di]=sigma; scores["vprime"][di]=vp; scores["A_tilde"][di]=tilde; scores["A_jstar"][di]=nearA; scores["u"][di]=u; choice[di]=int(d["selected_index"])
  details.append({"seed":seed,"decision":dec,"t":int(d["t"]),"stage":d["stage"],"gripper":"open" if state[7]>=0.02 else "closed","r0_success":r0[di].tolist(),"r1_success":r1arr[di].tolist(),"projection_residual_p50":pct(resid,50)})
  if di%16==0: print(json.dumps({"stage":"target_prepare","count":di+1}),flush=True)
 s1.flush();s2.flush()
 for k,v in scores.items(): np.save(OUT/f"score_{k}.npy",v)
 np.save(OUT/"labels_mean.npy",labels);np.save(OUT/"labels_r1.npy",r1arr);np.save(OUT/"labels_r0.npy",r0);np.save(OUT/"existing_choice.npy",choice);jw(OUT/"target_decisions.json",details)
 return target,labels,r0,r1arr,scores,choice,details

model_full={}
_WORKER_ENV=None
def _init_env():
 global _WORKER_ENV
 os.environ.update({"CUDA_VISIBLE_DEVICES":"","JAX_PLATFORMS":"cpu","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
 _WORKER_ENV=base._make_light_env()
def _s0_task(task):
 global _WORKER_ENV
 di,ci,state,t,actions=task
 env=_WORKER_ENV; obs=base._reset_saved_state(env,np.asarray(state,np.float64),int(t)); done=False
 for action in np.asarray(actions,np.float32).reshape(5,7):
  if done: break
  obs,_,terminated,truncated,_=env.step(np.clip(action,-1,1)); done=bool(terminated or truncated)
 return int(di),int(ci),np.asarray(obs,np.float64).tolist(),int(done)
def s0_run(target):
 from multiprocessing import Pool
 path=OUT/"s0_arrivals.jsonl"; prior=readjl(path) if path.exists() else []; existing={(int(r["decision_row"]),int(r["candidate"])):r for r in prior}
 meta,paths,obs,acts,mu,sd,offsets=source()
 tasks=[]; seeds={}
 for di,d in enumerate(target):
  seed,dec=int(d["seed"]),int(d["decision"])
  if seed not in seeds:
   with np.load(base.OUT/f"diag/baseline_100k/episodes/seed_{seed}.npz",allow_pickle=False) as z: seeds[seed]={k:np.asarray(z[k]) for k in ("sim_state","execution_chunks")}
  for ci in range(32):
   if (di,ci) in existing: continue
   tasks.append((di,ci,seeds[seed]["sim_state"][dec],int(d["t"]),seeds[seed]["execution_chunks"][dec,ci]))
 if tasks:
  with Pool(processes=10,initializer=_init_env) as pool:
   for n,(di,ci,arrival,done) in enumerate(pool.imap_unordered(_s0_task,tasks,chunksize=1)):
    jl(path,{"decision_row":di,"candidate":ci,"arrival":arrival,"terminated_within_chunk":done})
    if n%256==0: print(json.dumps({"stage":"s0","completed":n+1,"total":len(tasks)}),flush=True)
 rows={(int(r["decision_row"]),int(r["candidate"])):r for r in readjl(path)}
 if len(rows)<116*32: raise RuntimeError(f"s0 incomplete {len(rows)}")
 arr=np.lib.format.open_memmap(OUT/"candidate_s0.npy",mode="w+",dtype=np.float64,shape=(116,32,23))
 for (di,ci),r in rows.items(): arr[di,ci]=(np.asarray(r["arrival"],np.float64)-mu)/sd
 arr.flush()

def score_gpu(points,metric,agg,xg,ig,cg,kappa,device):
 import jax, jax.numpy as jnp
 q=jax.device_put(np.asarray(points,np.float64).reshape(-1,23),device); out=[]
 for a in range(0,len(q),4): out.append(np.asarray(jax.device_get(KERNELS[(metric,agg)](q[a:a+4],xg,ig,cg,jnp.asarray(kappa,np.float64))),np.float64))
 return np.concatenate(out)
def kernels():
 import jax, jax.numpy as jnp
 def d1(q,x,iv,c,k,soft=False):
  sq=jnp.sum(q*q,1)[:,None]+jnp.sum(x*x,1)[None,:]-2*q@x.T; val=jnp.sqrt(jnp.maximum(sq,0))*k+c[None,:]
  return -jax.scipy.special.logsumexp(-BETA*val,axis=1)/BETA if soft else jnp.min(val,axis=1)
 def d2(q,x,iv,c,k,soft=False):
  out=[]
  for row in q:
   delta=row[None,:]-x; trans=jnp.einsum("ni,nij->nj",delta,iv,optimize=True); v=jnp.sqrt(jnp.maximum(jnp.einsum("ni,ni->n",trans,delta),0))*k+c
   out.append(-jax.scipy.special.logsumexp(-BETA*v)/BETA if soft else jnp.min(v))
  return jnp.stack(out)
 return {(1,"hard"):jax.jit(lambda q,x,i,c,k:d1(q,x,i,c,k,False)),(1,"soft"):jax.jit(lambda q,x,i,c,k:d1(q,x,i,c,k,True)),(2,"hard"):jax.jit(lambda q,x,i,c,k:d2(q,x,i,c,k,False)),(2,"soft"):jax.jit(lambda q,x,i,c,k:d2(q,x,i,c,k,True))}
KERNELS=None
def _d5_detail(points,metric,xg,ig,cg,kappa,device):
 import jax, jax.numpy as jnp
 if metric==1:
  @jax.jit
  def calc(q,x,c,k):
   ds=jnp.sqrt(jnp.maximum(jnp.sum(q*q,1)[:,None]+jnp.sum(x*x,1)[None,:]-2*q@x.T,0))*k
   vals=ds+c[None,:]; idx=jnp.argmin(vals,axis=1); ridx=jnp.arange(len(q)); return jnp.min(vals,axis=1),idx,ds[ridx,idx]
 else:
  @jax.jit
  def calc(q,x,iv,c,k):
   outs=[]
   for row in q:
    delta=row[None,:]-x; trans=jnp.einsum("ni,nij->nj",delta,iv,optimize=True); ds=jnp.sqrt(jnp.maximum(jnp.einsum("ni,ni->n",trans,delta),0))*k; vals=ds+c; idx=jnp.argmin(vals); outs.append((jnp.min(vals),idx,ds[idx]))
   return tuple(jnp.stack([o[j] for o in outs]) for j in range(3))
 q=jax.device_put(np.asarray(points,np.float64).reshape(-1,23),device); result=[[],[],[]]
 for a in range(0,len(q),4):
  z=calc(q[a:a+4],xg,ig,cg,jnp.asarray(kappa,np.float64)) if metric==2 else calc(q[a:a+4],xg,cg,jnp.asarray(kappa,np.float64))
  for j in range(3): result[j].append(np.asarray(jax.device_get(z[j])))
 return tuple(np.concatenate(v) for v in result)
def score_all():
 import jax
 global KERNELS; KERNELS=kernels(); jax.config.update("jax_enable_x64",True)
 devs=jax.devices(); device=devs[0]
 if device.platform not in ("gpu","cuda"): raise RuntimeError(f"GPU required for all-node Cbar: {devs}")
 x=np.load(OUT/"cache/normalized_obs.npy",mmap_mode="r",allow_pickle=False); inv=np.load(OUT/"cache/local_cov_inverse.npy",mmap_mode="r",allow_pickle=False); c=np.load(base.GRAPH/"cost_steps.npy",mmap_mode="r",allow_pickle=False)
 xg=jax.device_put(np.asarray(x),device); ig=jax.device_put(np.asarray(inv),device); cg=jax.device_put(np.asarray(c,np.float64),device)
 kap=np.load(OUT/"cache/kappa.npz"); points={s:np.load(OUT/f"candidate_{s}.npy",mmap_mode="r",allow_pickle=False) for s in ("s0","s1","s2")}
 for d in (1,2):
  for s in (0,1,2):
   flat=np.asarray(points[f"s{s}"],np.float64).reshape(-1,23)
   for agg in ("hard","soft"):
    name=f"d{d}_s{s}_{agg}"; out=np.lib.format.open_memmap(OUT/f"q_{name}.npy",mode="w+",dtype=np.float64,shape=(116,32))
    for a in range(0,len(flat),128): out.reshape(-1)[a:a+128]=score_gpu(flat[a:a+128],d,agg,xg,ig,cg,float(kap[f"kappa_d{d}"]),device)
    out.flush(); print(json.dumps({"stage":"candidate_q","variant":name,"count":len(flat)}),flush=True)
 # D5 baseline visited decision states, scored with both metrics; compute only hard as specified.
 base_rows=readjl(base.OUT/"diag/baseline_100k/decisions.jsonl"); mmeta=json.loads(META.read_text()); mmean=np.asarray(mmeta["observation_mean"],np.float64); mstd=np.asarray(mmeta["observation_std"],np.float64)
 # D5: flatten NPZ actual decision observations by episode and pair to decision records.
 d5=[]
 for ep in base_rows:
  seed=int(ep["seed"]); npz=base.OUT/f"diag/baseline_100k/episodes/seed_{seed}.npz"
  with np.load(npz,allow_pickle=False) as z:
   ob=np.asarray(z["observation"],np.float64); ts=np.asarray(z["env_t"],np.int64)
  for j in range(len(ts)): d5.append((seed,int(ts[j]),(ob[j]-mmean)/mstd))
 for metric in (1,2):
  arr=np.asarray([r[2] for r in d5],np.float64); q,ix,dist=_d5_detail(arr,metric,xg,ig,cg,float(kap[f"kappa_d{metric}"]),device)
  np.save(OUT/f"d5_d{metric}_hard.npy",q); np.save(OUT/f"d5_d{metric}_argmin.npy",ix); np.save(OUT/f"d5_d{metric}_distance.npy",dist); np.save(OUT/f"d5_meta.npy",np.asarray([[s,t] for s,t,_ in d5],np.int64))
 # D6 5000 deterministic nodes
 rng=np.random.default_rng(0); rows=rng.choice(N,5000,replace=False); np.save(OUT/"d6_random_rows.npy",rows)
 for metric in (1,2):
  q=score_gpu(np.asarray(x[rows]),metric,"hard",xg,ig,cg,float(kap[f"kappa_d{metric}"]),device); np.save(OUT/f"d6_d{metric}_hard.npy",q)
 del xg,ig,cg; gc.collect()

def run_prepare():
 OUT.mkdir(parents=True,exist_ok=True); meta,paths,obs,acts,mu,sd,offsets=source(); x=make_x(obs,mu,sd); ends,last,demo=end_rows(offsets); np.save(OUT/"cache/end_rows.npy",ends); np.save(OUT/"cache/last_rows.npy",last); np.save(OUT/"cache/demo_ids.npy",demo)
 inv=local_inverse(x,last); kappas=calibrate(x,inv,offsets); jw(OUT/"cache/kappa.json",kappas); np.savez(OUT/"cache/kappa.npz",**{k:v for k,v in kappas.items() if k.startswith("kappa_") or k.endswith("d_over_k")})
 global model_full; model_full=fit_s2(x,acts,obs,ends,demo); np.savez(OUT/"cache/s2_phi12.npz",**{k:v for k,v in model_full.items() if isinstance(v,np.ndarray)}); np.save(OUT/"cache/s2_oof_prediction.npy",model_full["oof_prediction"])
 meta2,lab,r0,r1,scores,choice,details=get_targeted(x,acts,meta,mu,sd,offsets,ends)
 # s1 5-fold support-excluded data prediction is calculated separately in bounded batches.
 d4a_s1_validation(x,acts,meta,offsets,demo,ends)
 summary={"kappas":kappas,"s2_rows":{"open":model_full["open_rows"],"closed":model_full["closed_rows"],"all":model_full["phi_rows"]},"r2_open":model_full["open_r2"].tolist(),"r2_closed":model_full["closed_r2"].tolist()}
 jw(OUT/"prepare_summary.json",summary)
def d4a_s1_validation(x,acts,meta,offsets,demo,ends):
 # Demo-held-out local simplex projection; exclude same-demo support rows.
 from scipy.spatial import cKDTree
 pred=np.lib.format.open_memmap(OUT/"cache/s1_oof.npy",mode="w+",dtype=np.float64,shape=(N,23)); action_scale=np.asarray(meta["action_chunk_std_35d"],np.float64)
 for fold in range(5):
  train=demo%5!=fold; rows=np.flatnonzero(train); tree=cKDTree(x[rows]); held=np.flatnonzero(~train)
  for a in range(0,len(held),128):
   rr=held[a:a+128]; _,loc=tree.query(np.asarray(x[rr]),k=16); support=rows[np.asarray(loc,np.int64)]; refs=np.asarray(acts[support],np.float64); cand=np.asarray(acts[rr],np.float64)
   # Vectorized v2.1oc projected-gradient simplex solve with per-query reference matrices.
   c=refs/action_scale[None,None,:]; xx=cand/action_scale[None,:]; gram=np.einsum("bik,bjk->bij",c,c,optimize=True); cross=np.einsum("bk,bik->bi",xx,c,optimize=True)
   L=np.linalg.eigvalsh(gram)[:,-1].clip(1e-30); lam=np.full((len(rr),16),1/16,np.float64); u=np.sort(np.zeros((len(rr),16)),axis=1)
   for _ in range(500):
    grad=np.einsum("bi,bij->bj",lam,gram,optimize=True)-cross; y=lam-grad/L[:,None]; us=np.sort(y,axis=1)[:,::-1]; cssv=np.cumsum(us,axis=1)-1; idx=np.arange(1,17)[None,:]; valid=us-cssv/idx>0; rho=np.maximum(valid.sum(1)-1,0); theta=cssv[np.arange(len(rr)),rho]/(rho+1); lam=np.maximum(y-theta[:,None],0)
   delta=np.asarray(x[ends[support]]-x[support]); pred[rr]=np.asarray(x[rr])+np.einsum("bi,bik->bk",lam,delta,optimize=True)
  print(json.dumps({"stage":"d4a_s1","fold":fold+1}),flush=True)
 pred.flush()

def _env_worker_init(): _init_env()
def stage_s0():
 target=json.loads((OUT/"target_decisions.json").read_text()); s0_run(target)
def stage_score(): score_all()

def _rank_rows(values,low=False):
 from scipy.stats import rankdata
 a=np.asarray(values,np.float64)
 return np.stack([rankdata(r if low else -r,method="average") for r in a])
def _rank_metrics(rank,y):
 rank=np.asarray(rank); y=np.asarray(y,np.float64); ans={}
 for lo in range(1,33,4):
  mask=(rank>=lo)&(rank<lo+4); ans[f"{lo}-{lo+3}"]={"success_rate":mean(y[mask]),"candidate_count":int(mask.sum())}
 winners=rank==np.nanmin(rank,axis=1)[:,None]; ans["top1_success_rate"]=mean(y[winners])
 top=np.argsort(rank,axis=1,kind="stable")[:,:4]; bot=np.argsort(rank,axis=1,kind="stable")[:,-4:]
 ans["top4_minus_bottom4"]=mean(np.take_along_axis(y,top,axis=1))-mean(np.take_along_axis(y,bot,axis=1))
 return ans
def d2_table(labels,details,r1_only=False):
 score_names=VARIANTS+["critic_sigma","vprime","A_tilde","A_jstar","u","existing_rule","random"]
 if r1_only: score_names.append("r0_success_status")
 groups={"overall":np.arange(116),**{str(t):np.asarray([i for i,d in enumerate(details) if d["t"]==t],np.int64) for t in TARGET_T}}
 rng=np.random.default_rng(0); random_global=np.asarray([rng.permutation(32) for _ in range(116)])
 out={}
 for gn,ix in groups.items():
  y=np.load(OUT/"labels_r1.npy",mmap_mode="r",allow_pickle=False)[ix] if r1_only else np.asarray(labels[ix])
  out[gn]={}
  for name in score_names:
   if name in VARIANTS: val=np.load(OUT/f"q_{name}.npy",mmap_mode="r",allow_pickle=False)[ix]; rank=_rank_rows(val,low=True)
   elif name in ("critic_sigma","vprime","A_tilde","A_jstar","u"):
    val=np.load(OUT/f"score_{name}.npy",mmap_mode="r",allow_pickle=False)[ix]; rank=_rank_rows(val,low=name=="u")
   elif name=="existing_rule":
    pick=np.load(OUT/"existing_choice.npy",mmap_mode="r",allow_pickle=False)[ix]; val=np.zeros_like(y); val[np.arange(len(ix)),pick]=1; rank=_rank_rows(val)
   elif name=="random":
    val=random_global[ix]; rank=_rank_rows(val)
   else:
    r0=np.load(OUT/"labels_r0.npy",mmap_mode="r",allow_pickle=False)[ix].astype(bool); index=np.tile(np.arange(32),(len(ix),1)); rank=np.empty_like(index,dtype=np.float64)
    for ri in range(len(ix)):
     order=np.lexsort((index[ri],~r0[ri])); rank[ri,order]=np.arange(1,33)
   out[gn][name]=_rank_metrics(rank,y)
 return out
def d1_table(r0,r1,details):
 groups={"overall":np.arange(116),**{str(t):np.asarray([i for i,d in enumerate(details) if d["t"]==t],np.int64) for t in TARGET_T}}; out={}
 for g,ix in groups.items():
  a=r0[ix].astype(bool); b=r1[ix].astype(float)
  out[g]={"decision_count":len(ix),"r0_success_r1_success_rate":mean(b[a]),"r0_failure_r1_success_rate":mean(b[~a]),"all_r1_success_rate":mean(b)}
 return out
def d3_table(labels):
 result={}
 for d in (1,2):
  for agg in ("hard","soft"):
   q0=np.load(OUT/f"q_d{d}_s0_{agg}.npy",mmap_mode="r",allow_pickle=False); row={}
   for s in (0,1,2):
    q=np.load(OUT/f"q_d{d}_s{s}_{agg}.npy",mmap_mode="r",allow_pickle=False); matches=[]; pairs=0
    for i in range(116):
     diff=q0[i,:,None]-q0[i,None,:]; ii,jj=np.triu_indices(32,1); mask=np.abs(diff[ii,jj])>=0.5
     ds=diff[ii[mask],jj[mask]]; dv=q[i,ii[mask]]-q[i,jj[mask]]; matches.extend((ds*dv>0).tolist()); pairs+=len(ds)
    top=np.argsort(q,axis=1,kind="stable")[:,:4]; bot=np.argsort(q,axis=1,kind="stable")[:,-4:]
    row[f"s{s}"]={"pair_count":pairs,"pair_order_agreement":mean(matches),"top4_minus_bottom4_success":mean(np.take_along_axis(labels,top,axis=1))-mean(np.take_along_axis(labels,bot,axis=1))}
   result[f"d{d}_{agg}"]=row
 return result

def _quat_angle(a,b):
 a=np.asarray(a,np.float64); b=np.asarray(b,np.float64); dot=np.abs(np.sum(a*b,axis=-1)); den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1); return np.degrees(2*np.arccos(np.clip(dot/np.maximum(den,1e-30),-1,1)))
def _component_errors(pred,ref,mu,sd):
 p=np.asarray(pred)*sd+mu; r=np.asarray(ref)*sd+mu; e=p-r
 return {"ee_position_mm":np.linalg.norm(e[...,0:3],axis=-1)*1000,"ee_quaternion_deg":_quat_angle(p[...,3:7],r[...,3:7]),"gripper_qpos":np.max(np.abs(e[...,7:9]),axis=-1),"nut_position_mm":np.linalg.norm(e[...,16:19],axis=-1)*1000,"nut_quaternion_deg":_quat_angle(p[...,19:23],r[...,19:23])}
def _pstats(d): return {k:{"p50":pct(v,50),"p90":pct(v,90)} for k,v in d.items()}
def d4_table():
 meta,paths,obs,acts,mu,sd,offsets=source(); x=np.load(OUT/"cache/normalized_obs.npy",mmap_mode="r",allow_pickle=False); ends,last,demo=end_rows(offsets); gr=np.asarray(obs[:,7])>=0.02
 s1o=np.load(OUT/"cache/s1_oof.npy",mmap_mode="r",allow_pickle=False); s2p=np.load(OUT/"cache/s2_oof_prediction.npy",mmap_mode="r",allow_pickle=False); out={"a_demo_5fold":{}}
 for g,mask in (("open",gr),("closed",~gr)):
  out["a_demo_5fold"][g]={}
  for name,pred in (("s1",s1o),("s2",np.asarray(x)+s2p)):
   out["a_demo_5fold"][g][name]=_pstats(_component_errors(pred[mask],np.asarray(x[ends[mask]]),mu,sd))
 s0=np.load(OUT/"candidate_s0.npy",mmap_mode="r",allow_pickle=False); out["b_actual_candidates"]={}
 from scipy.spatial import cKDTree
 tree=cKDTree(x); _,near=tree.query(s0.reshape(-1,23),k=1); inv=np.load(OUT/"cache/local_cov_inverse.npy",mmap_mode="r",allow_pickle=False); kap=np.load(OUT/"cache/kappa.npz")
 for name in ("s1","s2"):
  pred=np.load(OUT/f"candidate_{name}.npy",mmap_mode="r",allow_pickle=False); out["b_actual_candidates"][name]=_pstats(_component_errors(pred,s0,mu,sd)); delta=(pred-s0).reshape(-1,23); d1=np.linalg.norm(delta,axis=1)*float(kap["kappa_d1"]); q=np.einsum("ni,nij,nj->n",delta,np.asarray(inv[np.asarray(near)]),delta,optimize=True); d2=np.sqrt(np.maximum(q,0))*float(kap["kappa_d2"]); out["b_actual_candidates"][name]["step_distance"]={"d1":_pstats({"distance":d1})["distance"],"d2":_pstats({"distance":d2})["distance"]}
 out["c_q_spread_gap"]={}
 for name in VARIANTS:
  q=np.load(OUT/f"q_{name}.npy",mmap_mode="r",allow_pickle=False); sortedq=np.sort(q,axis=1); out["c_q_spread_gap"][name]={"range_p50":pct(q.max(1)-q.min(1),50),"best_second_gap_p50":pct(sortedq[:,1]-sortedq[:,0],50)}
 z=np.load(OUT/"cache/s2_phi12.npz"); out["s2_r2_by_dimension"]={"open":z["open_r2"].tolist(),"closed":z["closed_r2"].tolist()}; return out

def d5_table():
 qmeta=np.load(OUT/"d5_meta.npy"); costs=np.load(base.GRAPH/"cost_steps.npy",mmap_mode="r",allow_pickle=False)
 node_demo=np.load(base.GRAPH/"node_demos.npy",mmap_mode="r",allow_pickle=False); m,paths,obs,acts,mu,sd,offsets=source(); qj=json.loads((ROOT/"outputs/robomimic/square_mh/v21/g0_selection.json").read_text()); quality={d:q for q,ds in qj["selected_demo_ids_by_quality"].items() for d in ds}; demo_names={i:n for i,n in enumerate(m["demo_order"])}
 row_demo=np.empty(N,np.int16)
 for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:])): row_demo[a:b]=i
 eps=readjl(base.OUT/"diag/baseline_100k/episodes.jsonl"); status={int(e["seed"]):bool(e["success"]) for e in eps}; decs=readjl(base.OUT/"diag/baseline_100k/decisions.jsonl"); lasta={}
 for e in decs:
  aa=[int(d["env_t"]) for d in e["decisions"] if d.get("stage")=="a"]; lasta[int(e["seed"])]=max(aa) if aa else None
 out={"episode_count_success":sum(status.values()),"episode_count_failure":len(status)-sum(status.values()),"bins":{}}
 for result in (True,False):
  grp="success" if result else "failure"; out["bins"][grp]={}
  for b in range(0,400,50):
   ix=np.asarray([i for i,(seed,t) in enumerate(qmeta) if status.get(int(seed),False)==result and b<=int(t)<b+50],np.int64); out["bins"][grp][f"{b}-{b+50}"]={}
   for d in (1,2):
    vals=np.load(OUT/f"d5_d{d}_hard.npy",mmap_mode="r",allow_pickle=False)[ix]; dist=np.load(OUT/f"d5_d{d}_distance.npy",mmap_mode="r",allow_pickle=False)[ix]; win=np.load(OUT/f"d5_d{d}_argmin.npy",mmap_mode="r",allow_pickle=False)[ix]; row=win; cv=np.asarray(costs[row]); qfrac={"okay":[],"worse":[]}
    for rr in row:
     q=quality.get(demo_names[int(row_demo[int(rr)])],"unknown")
     if q in qfrac:qfrac[q].append(1)
    out["bins"][grp][f"{b}-{b+50}"][f"d{d}"]={"decision_count":int(len(ix)),"Cbar_mean":mean(vals),"Cbar_p50":pct(vals,50),"distance_term_share_mean":mean(dist/np.maximum(vals,1e-30)),"C_vstar_mean":mean(cv),"C_vstar_p50":pct(cv,50),"vstar_source_fraction":{"okay":len(qfrac["okay"])/max(1,len(ix)),"worse":len(qfrac["worse"])/max(1,len(ix))}}
 out["failed_last_stage_a_windows"]={}
 for d in (1,2):
  val=np.load(OUT/f"d5_d{d}_hard.npy",mmap_mode="r",allow_pickle=False); out["failed_last_stage_a_windows"][f"d{d}"]={}
  for name,lo,hi in (("before",-50,0),("after",0,50)):
   ix=[i for i,(seed,t) in enumerate(qmeta) if not status.get(int(seed),False) and lasta.get(int(seed)) is not None and lo<=int(t)-lasta[int(seed)]<hi]
   out["failed_last_stage_a_windows"][f"d{d}"][name]={"decision_count":len(ix),"Cbar_mean":mean(val[ix])}
 return out

def d6_table():
 x=np.load(OUT/"cache/normalized_obs.npy",mmap_mode="r",allow_pickle=False); costs=np.load(base.GRAPH/"cost_steps.npy",mmap_mode="r",allow_pickle=False); rows=np.load(OUT/"d6_random_rows.npy"); kap=np.load(OUT/"cache/kappa.npz"); raw=json.loads((OUT/"cache/kappa.json").read_text())["d_over_k"]; curves={}
 for step,values in raw.items(): curves[step]={"d1":{"p10":values["d1_p10"]*float(kap["kappa_d1"]),"p50":values["d1_p50"]*float(kap["kappa_d1"]),"p90":values["d1_p90"]*float(kap["kappa_d1"])},"d2":{"p10":values["d2_p10"]*float(kap["kappa_d2"]),"p50":values["d2_p50"]*float(kap["kappa_d2"]),"p90":values["d2_p90"]*float(kap["kappa_d2"])} }
 out={"d_over_k_calibrated":curves,"random_5000":{}}
 for d in (1,2):
  q=np.load(OUT/f"d6_d{d}_hard.npy",mmap_mode="r",allow_pickle=False); out["random_5000"][f"d{d}_fake_shortcut_fraction"]=float(np.mean(q<np.asarray(costs[rows])-0.5))
 edge=base.GRAPH/"component_edges_upper.npy"
 if edge.exists():
  pairs=np.load(edge,mmap_mode="r",allow_pickle=False); nr=np.load(base.GRAPH/"node_rows.npy",mmap_mode="r",allow_pickle=False); nd=np.load(base.GRAPH/"node_demos.npy",mmap_mode="r",allow_pickle=False); p=pairs[nd[pairs[:,0]]!=nd[pairs[:,1]]]
  if len(p):
   delta=np.asarray(x[nr[p[:,0]]]-x[nr[p[:,1]]]); inv=np.load(OUT/"cache/local_cov_inverse.npy",mmap_mode="r",allow_pickle=False); ix=nr[p[:,0]]; d1=np.linalg.norm(delta,axis=1)*float(kap["kappa_d1"]); d2=np.sqrt(np.maximum(np.einsum("ni,nij,nj->n",delta,np.asarray(inv[ix]),delta,optimize=True),0))*float(kap["kappa_d2"])
   out["bridge_pair_count"]=int(len(p)); out["bridge_cost_steps"]=5; out["bridge_d1_ratio_p10_p50_p90"]=[pct(d1/5,k) for k in (10,50,90)]; out["bridge_d2_ratio_p10_p50_p90"]=[pct(d2/5,k) for k in (10,50,90)]
 # Block contribution shares, using coordinate contributions delta_j * (delta^T Sigma^-1)_j.
 inv=np.load(OUT/"cache/local_cov_inverse.npy",mmap_mode="r",allow_pickle=False); xq=np.load(OUT/"candidate_s0.npy",mmap_mode="r",allow_pickle=False); pred={s:np.load(OUT/f"candidate_{s}.npy",mmap_mode="r",allow_pickle=False) for s in ("s1","s2")}; from scipy.spatial import cKDTree; _,near=cKDTree(x).query(xq.reshape(-1,23),k=1); block={}
 for s in ("s1","s2"):
  delta=(np.asarray(pred[s])-np.asarray(xq)).reshape(-1,23); iv=np.asarray(inv[np.asarray(near)]); tr=np.einsum("ni,nij->nj",delta,iv,optimize=True); total=np.einsum("ni,ni->n",delta,tr); block[s]={name:mean((delta[:,sl]*tr[:,sl]).sum(1)/np.maximum(total,1e-30)) for name,sl in GROUPS.items()}
 qmeta=np.load(OUT/"d5_meta.npy"); means=np.asarray(json.loads(META.read_text())["observation_mean"],np.float64); std=np.asarray(json.loads(META.read_text())["observation_std"],np.float64); states={}
 for seed in np.unique(qmeta[:,0]):
  with np.load(base.OUT/f"diag/baseline_100k/episodes/seed_{int(seed)}.npz",allow_pickle=False) as z:
   for t,ob in zip(np.asarray(z["env_t"],np.int64),np.asarray(z["observation"],np.float64)): states[(int(seed),int(t))]=(ob-means)/std
 qx=np.asarray([states[(int(seed),int(t))] for seed,t in qmeta]); d5share={}
 for d in (1,2):
  win=np.load(OUT/f"d5_d{d}_argmin.npy",mmap_mode="r",allow_pickle=False); delta=qx-np.asarray(x[win]); tr=np.einsum("ni,nij->nj",delta,np.asarray(inv[win]),optimize=True); total=np.einsum("ni,ni->n",delta,tr); d5share[f"d{d}"]={name:mean((delta[:,sl]*tr[:,sl]).sum(1)/np.maximum(total,1e-30)) for name,sl in GROUPS.items()}
 out["d2_squared_mahalanobis_component_share"]={"D4b_actual_arrival_error":block,"D5_trajectory_distance":d5share}
 return out

def d7_table():
 out={}
 for d in (1,2):
  for s in (0,1,2):
   h=np.load(OUT/f"q_d{d}_s{s}_hard.npy",mmap_mode="r",allow_pickle=False); so=np.load(OUT/f"q_d{d}_s{s}_soft.npy",mmap_mode="r",allow_pickle=False); hg=np.sort(h,axis=1); sg=np.sort(so,axis=1); gap_h=hg[:,1]-hg[:,0]; gap_s=sg[:,1]-sg[:,0]
   out[f"d{d}_s{s}"]={"top_choice_changed_fraction":float(np.mean(np.argmin(h,axis=1)!=np.argmin(so,axis=1))),"mean_abs_hard_soft":mean(np.abs(h-so)),"hard_tie_lt_1e-6":float(np.mean(gap_h<1e-6)),"soft_tie_lt_1e-6":float(np.mean(gap_s<1e-6)),"hard_tie_lt_0.5":float(np.mean(gap_h<0.5)),"soft_tie_lt_0.5":float(np.mean(gap_s<0.5))}
 return out

def d8_table(labels,details):
 scores={"d2_s0_soft":np.load(OUT/"q_d2_s0_soft.npy",mmap_mode="r",allow_pickle=False),"d2_s2_soft":np.load(OUT/"q_d2_s2_soft.npy",mmap_mode="r",allow_pickle=False),"d1_s1_hard":np.load(OUT/"q_d1_s1_hard.npy",mmap_mode="r",allow_pickle=False),"critic_sigma":np.load(OUT/"score_critic_sigma.npy",mmap_mode="r",allow_pickle=False)}; u=np.load(OUT/"score_u.npy",mmap_mode="r",allow_pickle=False); out={}
 for sn,sc in scores.items():
  out[sn]={}
  axes={"t":lambda i,d:str(d["t"]),"gripper":lambda i,d:d["gripper"],"original_stage":lambda i,d:d["stage"],"median_candidate_u":lambda i,d:"<=tau" if np.median(u[i])<=TAU else ">tau"}
  for axis,fn in axes.items():
   groups={}
   for i,d in enumerate(details): groups.setdefault(fn(i,d),[]).append(i)
   out[sn][axis]={}
   for group,ix in groups.items():
    ix=np.asarray(ix); q=np.asarray(sc[ix]); y=labels[ix]; order=np.argsort(-q if sn=="critic_sigma" else q,axis=1,kind="stable"); top=order[:,:4]; bot=order[:,-4:]
    out[sn][axis][group]={"decision_count":int(len(ix)),"top1_success_rate":mean(y[np.arange(len(ix)),order[:,0]]),"top4_minus_bottom4":mean(np.take_along_axis(y,top,axis=1))-mean(np.take_along_axis(y,bot,axis=1)),"candidate_mean_success_rate":mean(y)}
 return out

def tables():
 labels=np.load(OUT/"labels_mean.npy",mmap_mode="r",allow_pickle=False); r0=np.load(OUT/"labels_r0.npy",mmap_mode="r",allow_pickle=False); r1=np.load(OUT/"labels_r1.npy",mmap_mode="r",allow_pickle=False); details=json.loads((OUT/"target_decisions.json").read_text())
 data={"D1":d1_table(r0,r1,details),"D2_mean_r0_r1":d2_table(labels,details),"D2_r1_only_upper_bound":d2_table(labels,details,True),"D3":d3_table(labels),"D4":d4_table(),"D5":d5_table(),"D6":d6_table(),"D7":d7_table(),"D8":d8_table(labels,details)}
 jw(OUT/"tables.json",data); make_report(data)
def render_report(): make_report(json.loads((OUT/"tables.json").read_text()))
def make_report(data):
 k=json.loads((OUT/"cache/kappa.json").read_text()); prep=json.loads((OUT/"prepare_summary.json").read_text())
 input_paths={"search_metadata":META,"baseline_decisions":base.OUT/"diag/baseline_100k/decisions.jsonl","oracle_decisions_r0":base.OUT/"diag/oracle/decisions.jsonl","repeat_decisions_r1":base.OUT/"diag_repeat/repeats/decisions.jsonl","bridge_edges":base.GRAPH/"component_edges_upper.npy"}
 input_lines=[f"- {name} SHA-256: `{base._sha256(path)}`" for name,path in input_paths.items() if Path(path).is_file()]
 candidate_files=sorted((base.OUT/"diag/oracle/episodes").glob("seed_*.jsonl")); ch=hashlib.sha256()
 for path in candidate_files: ch.update(path.name.encode()); ch.update(base._sha256(path).encode())
 input_lines.append(f"- oracle candidate episode-log aggregate SHA-256: `{ch.hexdigest()}` ({len(candidate_files)} files)")
 lines=["# Graph Critic v2.1gq — 반사실 그래프 Q 진단","","## 1. 입력·설정","","- 브랜치: `v2.1oc`","- subset SHA-256: `52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515`","- cost_steps SHA-256: `f5a9b9ebae77be817cd798911048eeeb83c250f052793bce93d6ae457d6ce9e5`",*input_lines,"- 결정 수: 116; 후보 수: 32; r 반복: 0, 1","- κ1: `"+str(k["kappa_d1"])+"`; κ2: `"+str(k["kappa_d2"])+"`","- s2 행 수: open `"+str(prep["s2_rows"]["open"])+"`; closed `"+str(prep["s2_rows"]["closed"])+"`; total `48765`","","## 2. D1–D8 수치"]
 for name in ("D1","D2_mean_r0_r1","D2_r1_only_upper_bound","D3","D4","D5","D6","D7","D8"):
  title={"D2_mean_r0_r1":"D2 — y=(r0+r1)/2","D2_r1_only_upper_bound":"D2 — y=r1 only, r0-success-status 상한 행"}.get(name,name); lines += ["","### "+title,"","```json",json.dumps(data[name],indent=2,ensure_ascii=False,allow_nan=False),"```"]
 lines += ["","## 3. 단계별 자원","","| 단계 | MemoryMax bytes | wall time | 최대 PSS bytes | 최대 RSS bytes | 종료 코드 | GPU |","|---|---:|---:|---:|---:|---:|---|"]
 for stage in ("prepare","s0","score","tables"):
  m=OUT/"logs"/f"{stage}.memory.json"; r=json.loads(m.read_text()) if m.exists() else {}; tv=OUT/"logs"/f"{stage}.time-v.txt"; wall="NA"
  if tv.exists():
   for ln in tv.read_text(errors="ignore").splitlines():
    if "Elapsed (wall clock) time" in ln: wall=ln.rsplit(": ",1)[-1].strip()
  lines.append(f"| {stage} | {r.get('memory_cap_bytes','NA')} | {wall} | {r.get('max_process_tree_pss_bytes','NA')} | {r.get('max_process_tree_rss_bytes_record_only','NA')} | {r.get('exit_code','NA')} | {'yes' if stage=='score' else 'no'} |")
 commits=subprocess.check_output(["git","log","--format=%h %s","origin/quasi_develop..HEAD"],cwd=ROOT,text=True).splitlines()
 lines += ["","## 4. 산출물·커밋","","- 산출물: `outputs/robomimic/square_mh/v21oc/graph_q/`","- 수정 저장소: 루트","- QC, FQL, DQC: 변경 없음","- 보고서 커밋 제목: `Report v2.1gq graph-Q diagnosis`","","## push 명령","","- QC: 변경 없음","- FQL: 변경 없음","- DQC: 변경 없음","- 루트 push 대상(보고서 커밋 전):",*['  - `'+c+'`' for c in commits],"- 보고서 커밋은 이 목록 뒤에 추가됨(현재 HEAD)","- 명령:","```bash","cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc","```"]
 p=ROOT/"docs/reports/v2.1gq_graph_q_diag.md"; p.parent.mkdir(parents=True,exist_ok=True); p.write_text("\n".join(lines)+"\n")
def main():
 cmd=sys.argv[1] if len(sys.argv)>1 else ""
 if cmd=="prepare": run_prepare()
 elif cmd=="s0": stage_s0()
 elif cmd=="score": stage_score()
 elif cmd=="tables": tables()
 elif cmd=="render": render_report()
 else: raise SystemExit("usage: v21gq_graph_q_diag.py prepare|s0|score|tables")

if __name__=="__main__": main()
