#!/usr/bin/env python3
"""Local-neighborhood graph-Q check and corrected r0-success upper bound."""
from __future__ import annotations
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/"outputs/robomimic/square_mh/v21oc/graph_q"
OUT=ROOT/"outputs/robomimic/square_mh/v21oc/graph_q_local"
GRAPH=ROOT/"outputs/robomimic/square_mh/v21b/graph"
VARIANTS=[f"d{d}_k{k}_s{s}" for d in (1,2) for k in (16,64) for s in (0,2)]
TS=(0,50,100,150)

def writej(p,obj):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n"); t.replace(p)
def readj(p): return json.loads(Path(p).read_text())
def readjl(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()
def avg(a):
 a=np.asarray(a,np.float64); a=a[np.isfinite(a)]; return float(a.mean()) if len(a) else None
def quant(a,q):
 a=np.asarray(a,np.float64); a=a[np.isfinite(a)]; return float(np.percentile(a,q)) if len(a) else None

def inputs():
 paths={"labels_r0":OLD/"labels_r0.npy","labels_r1":OLD/"labels_r1.npy","s0":OLD/"candidate_s0.npy","s2":OLD/"candidate_s2.npy","critic_sigma":OLD/"score_critic_sigma.npy","normalized_obs":OLD/"cache/normalized_obs.npy","local_cov_inverse":OLD/"cache/local_cov_inverse.npy","kappa":OLD/"cache/kappa.json","random_rows":OLD/"d6_random_rows.npy","cost_steps":GRAPH/"cost_steps.npy"}
 missing=[str(p) for p in paths.values() if not p.is_file()]
 if missing: raise FileNotFoundError("missing v2.1gq inputs: "+", ".join(missing))
 a={k:np.load(v,mmap_mode="r",allow_pickle=False) for k,v in paths.items() if v.suffix==".npy"}
 kappas=readj(paths["kappa"])
 expected={"labels_r0":(116,32),"labels_r1":(116,32),"s0":(116,32,23),"s2":(116,32,23),"critic_sigma":(116,32),"normalized_obs":(48765,23),"local_cov_inverse":(48765,23,23),"random_rows":(5000,),"cost_steps":(48765,)}
 for k,shape in expected.items():
  if a[k].shape!=shape: raise RuntimeError(f"input shape mismatch {k}: {a[k].shape}, expected {shape}")
 return paths,a,kappas

def score_block(q,d,x,inv,c,kappa):
 """Exact full-row distances, then select nearest 64 by d and return local minima."""
 q=np.asarray(q,np.float64); x=np.asarray(x,np.float64); c=np.asarray(c,np.float64)
 if d==1:
  dsq=(np.einsum("bi,bi->b",q,q)[:,None]+np.einsum("ni,ni->n",x,x)[None,:]-2.0*(q@x.T))
  dist=np.sqrt(np.maximum(dsq,0.0))*float(kappa)
 else:
  delta=q[:,None,:]-x[None,:,:]
  trans=np.einsum("bni,nij->bnj",delta,inv,optimize=True)
  dsq=np.einsum("bni,bni->bn",trans,delta,optimize=True)
  dist=np.sqrt(np.maximum(dsq,0.0))*float(kappa)
 idx=np.argpartition(dist,63,axis=1)[:,:64]
 near_d=np.take_along_axis(dist,idx,axis=1); order=np.argsort(near_d,axis=1,kind="stable")
 idx=np.take_along_axis(idx,order,axis=1); near_d=np.take_along_axis(near_d,order,axis=1)
 result={}
 for K in (16,64):
  ii=idx[:,:K]; dd=near_d[:,:K]; vals=dd+c[ii]; pick=np.argmin(vals,axis=1); rr=np.arange(len(q)); node=ii[rr,pick]
  result[K]=(vals[rr,pick],node,dd[rr,pick],c[node])
 return result

def calculate():
 OUT.mkdir(parents=True,exist_ok=True); paths,a,kap=inputs(); x=a["normalized_obs"]; inv=a["local_cov_inverse"]; costs=a["cost_steps"]
 qsets={"s0":np.asarray(a["s0"],np.float64).reshape(-1,23),"s2":np.asarray(a["s2"],np.float64).reshape(-1,23),"node":np.asarray(x[np.asarray(a["random_rows"],np.int64)],np.float64)}
 details={"s0":{},"s2":{},"node":{}}
 for d in (1,2):
  kappa=float(kap[f"kappa_d{d}"])
  for ss,q in qsets.items():
   raw={16:[[],[],[],[]],64:[[],[],[],[]]}
   batch=16
   for lo in range(0,len(q),batch):
    block=score_block(q[lo:lo+batch],d,x,inv,costs,kappa)
    for K in (16,64):
     for j,z in enumerate(block[K]): raw[K][j].append(z)
   for K in (16,64):
    vals,node,dist,cv=[np.concatenate(ch) for ch in raw[K]]
    if ss in ("s0","s2"):
     shape=(116,32); vals=vals.reshape(shape); node=node.reshape(shape); dist=dist.reshape(shape); cv=cv.reshape(shape)
     stem=f"d{d}_k{K}_{ss}"
     np.save(OUT/f"q_{stem}.npy",vals); np.save(OUT/f"best_node_{stem}.npy",node); np.save(OUT/f"best_dist_{stem}.npy",dist); np.save(OUT/f"best_cost_{stem}.npy",cv)
     details[ss][f"d{d}_k{K}"]={"q":vals,"node":node,"dist":dist,"cost":cv}
    else:
     np.save(OUT/f"fake_shortcut_d{d}_k{K}.npy",vals)
     details["node"][f"d{d}_k{K}"]={"q":vals,"node":node,"dist":dist,"cost":cv}
   print(json.dumps({"metric":d,"source":ss,"queries":len(q)}),flush=True)
 # Input/preflight summary; arrays stay in output npy files.
 jhash={k:sha(v) for k,v in paths.items()}
 d1=details["s0"]["d1_k16"]
 labels0=np.asarray(a["labels_r0"],bool); labels1=np.asarray(a["labels_r1"],bool)
 checks={"r0_success_candidate_r1_rate":float(labels1[labels0].mean()),"r0_failure_candidate_r1_rate":float(labels1[~labels0].mean()),"target_success_rate_r0":0.341826,"target_success_rate_r0_failure":0.097501}
 checks["r0_success_match_rounded_1e-6"]=round(checks["r0_success_candidate_r1_rate"],6)==checks["target_success_rate_r0"]
 checks["r0_failure_match_rounded_1e-6"]=round(checks["r0_failure_candidate_r1_rate"],6)==checks["target_success_rate_r0_failure"]
 writej(OUT/"alignment.json",checks)
 writej(OUT/"input_summary.json",{"input_hashes":jhash,"shapes":{k:list(v.shape) for k,v in a.items()},"kappa_d1":kap["kappa_d1"],"kappa_d2":kap["kappa_d2"],"D1_alignment":checks,"candidate_decision_count":116,"candidate_count":3712})

def _rank(values,low):
 a=np.asarray(values,np.float64)
 return np.stack([rankdata(row if low else -row,method="average") for row in a])
def rankcurve(ranks,y):
 ranks=np.asarray(ranks); y=np.asarray(y,np.float64); out={}
 for lo in range(1,33,4):
  mask=(ranks>=lo)&(ranks<lo+4); out[f"{lo}-{lo+3}"]={"candidate_count":int(mask.sum()),"success_rate":avg(y[mask])}
 w=ranks==ranks.min(axis=1)[:,None]; out["top1_success_rate"]=avg(y[w]); top=np.argsort(ranks,axis=1,kind="stable")[:,:4]; bot=np.argsort(ranks,axis=1,kind="stable")[:,-4:]
 out["top4_minus_bottom4"]=avg(np.take_along_axis(y,top,axis=1))-avg(np.take_along_axis(y,bot,axis=1))
 return out
def r0_success_ranks(r0):
 r0=np.asarray(r0,bool); indices=np.tile(np.arange(32),(len(r0),1)); ranks=np.empty_like(indices,dtype=np.float64)
 for i in range(len(r0)):
  order=np.lexsort((indices[i],~r0[i])); ranks[i,order]=np.arange(1,33)
 return ranks
def tables():
 paths,a,kap=inputs(); labels0=np.asarray(a["labels_r0"],np.float64); labels1=np.asarray(a["labels_r1"],np.float64); ymean=(labels0+labels1)/2; details=readj(OLD/"target_decisions.json");
 if len(details)!=116: raise RuntimeError(f"decision manifest length {len(details)}")
 groups={"overall":np.arange(116),**{str(t):np.asarray([i for i,z in enumerate(details) if int(z["t"])==t],np.int64) for t in TS}}
 scores={}
 for v in VARIANTS: scores[v]=np.load(OUT/f"q_{v}.npy",mmap_mode="r",allow_pickle=False)
 scores["critic_sigma"]=a["critic_sigma"]
 rng0=np.random.default_rng(0); random0=np.asarray([rng0.permutation(32) for _ in range(116)]); scores["random"]=random0
 scores["r0_success_status"]=r0_success_ranks(a["labels_r0"])
 out={"T1_mean_r0_r1":{},"T1_r1_only":{}}
 for g,ix in groups.items():
  out["T1_mean_r0_r1"][g]={}; out["T1_r1_only"][g]={}
  for name,val in scores.items():
   if name=="r0_success_status": continue
   direction=not (name=="critic_sigma" or name=="random")
   rk=_rank(np.asarray(val[ix]),low=direction)
   out["T1_mean_r0_r1"][g][name]=rankcurve(rk,ymean[ix]); out["T1_r1_only"][g][name]=rankcurve(rk,labels1[ix])
  rr=scores["r0_success_status"][ix]
  out["T1_r1_only"][g]["r0_success_status"]=rankcurve(rr,labels1[ix])
  # Random-order range, 20 independent rankings with seeds 0..19.
  randstats=[]
  for seed in range(20):
   rng=np.random.default_rng(seed); raw=np.asarray([rng.permutation(32) for _ in ix]); rk=_rank(raw,low=False)
   m=rankcurve(rk,ymean[ix]); one=rankcurve(rk,labels1[ix]); randstats.append({"seed":seed,"mean_label_top1":m["top1_success_rate"],"mean_label_top4_minus_bottom4":m["top4_minus_bottom4"],"r1_top1":one["top1_success_rate"],"r1_top4_minus_bottom4":one["top4_minus_bottom4"]})
  out["T1_mean_r0_r1"][g]["random20_minmax"]={k:{"min":min(z[k] for z in randstats),"max":max(z[k] for z in randstats)} for k in ("mean_label_top1","mean_label_top4_minus_bottom4")}
  out["T1_r1_only"][g]["random20_minmax"]={k:{"min":min(z[k] for z in randstats),"max":max(z[k] for z in randstats)} for k in ("r1_top1","r1_top4_minus_bottom4")}
 # Independent D1 row alignment verification (same r0/r1 arrays and candidate axis).
 align={"r0_success_candidate_r1_rate":float(labels1[labels0.astype(bool)].mean()),"r0_failure_candidate_r1_rate":float(labels1[~labels0.astype(bool)].mean())}
 expected=(0.341826,0.097501); align["rounded_values_match"]=[round(align["r0_success_candidate_r1_rate"],6)==expected[0],round(align["r0_failure_candidate_r1_rate"],6)==expected[1]]
 if not all(align["rounded_values_match"]): raise RuntimeError(f"r0/r1 candidate alignment mismatch: {align}")
 out["T2"]={};
 for d in (1,2):
  for K in (16,64):
   nodeq=np.load(OUT/f"fake_shortcut_d{d}_k{K}.npy",mmap_mode="r",allow_pickle=False); rows=np.asarray(a["random_rows"],np.int64); cv=np.asarray(a["cost_steps"])[rows]
   out["T2"][f"d{d}_k{K}"]={"fake_shortcut_fraction":float(np.mean(nodeq<cv-0.5)),"arrival":{}}
   for s in (0,2):
    name=f"d{d}_k{K}_s{s}"; q=np.load(OUT/f"q_{name}.npy",mmap_mode="r",allow_pickle=False); dist=np.load(OUT/f"best_dist_{name}.npy",mmap_mode="r",allow_pickle=False); cost=np.load(OUT/f"best_cost_{name}.npy",mmap_mode="r",allow_pickle=False); sortedq=np.sort(q,axis=1); spread=q.max(1)-q.min(1); gap=sortedq[:,1]-sortedq[:,0]
    share=np.divide(dist,q,out=np.zeros_like(dist),where=q!=0)
    out["T2"][f"d{d}_k{K}"]["arrival"][f"s{s}"]={"best_source_C_p50":quant(cost.ravel(),50),"distance_term_share_mean":avg(share.ravel()),"Q_range_p50":quant(spread,50),"Q_best_second_gap_p50":quant(gap,50),"gap_below_0.5_fraction":float(np.mean(gap<0.5))}
 # s2-vs-s0 candidate-pair rank agreement.
 out["T3"]={}
 for d in (1,2):
  for K in (16,64):
   q0=np.load(OUT/f"q_d{d}_k{K}_s0.npy",mmap_mode="r",allow_pickle=False); q2=np.load(OUT/f"q_d{d}_k{K}_s2.npy",mmap_mode="r",allow_pickle=False); same=[]; count=0; i0,j0=np.triu_indices(32,1)
   for i in range(116):
    dif=q0[i,i0]-q0[i,j0]; mask=np.abs(dif)>=0.5; dif2=q2[i,i0[mask]]-q2[i,j0[mask]]; same.extend((dif[mask]*dif2>0).tolist()); count+=int(mask.sum())
   out["T3"][f"d{d}_k{K}"]={"qualifying_pair_count":count,"s0_s2_order_agreement":avg(same)}
 writej(OUT/"tables.json",out); write_report(out,align)

def write_report(data,align=None):
 if align is None:
  x=readj(OUT/"alignment.json"); align=x
 if "rounded_values_match" not in align:
  align["rounded_values_match"]=[round(align["r0_success_candidate_r1_rate"],6)==0.341826,round(align["r0_failure_candidate_r1_rate"],6)==0.097501]
 inp=readj(OUT/"input_summary.json"); commits=subprocess.check_output(["git","log","--format=%h %s","origin/quasi_develop..HEAD"],cwd=ROOT,text=True).splitlines()
 lines=["# Graph Critic v2.1gq-l — 국소 C̄ 재확인","","## 1. 입력·정렬 확인","",f"- 결정 수: {inp['candidate_decision_count']}; 후보 수: {inp['candidate_count']}; r: 0, 1",f"- κ₁: {inp['kappa_d1']}; κ₂: {inp['kappa_d2']}","- 입력 SHA-256:"]
 for k,v in inp["input_hashes"].items(): lines.append(f"  - {k}: `{v}`")
 lines += [f"- r0 성공 후보의 r1 성공률: {align['r0_success_candidate_r1_rate']:.9f}",f"- r0 실패 후보의 r1 성공률: {align['r0_failure_candidate_r1_rate']:.9f}",f"- 기준값 반올림 일치: {align['rounded_values_match']}","","## 2. T1–T3 수치"]
 for k in ("T1_mean_r0_r1","T1_r1_only","T2","T3"):
  lines += ["","### "+k,"","```json",json.dumps(data[k],indent=2,ensure_ascii=False,allow_nan=False),"```"]
 lines += ["","## 3. 단계별 자원","","| 단계 | MemoryMax bytes | wall time | max PSS bytes | max RSS bytes | 종료 코드 | GPU |","|---|---:|---:|---:|---:|---:|---|"]
 for stage in ("score","tables"):
  m=OUT/"logs"/f"{stage}.memory.json"; obj=readj(m) if m.exists() else {}; tv=OUT/"logs"/f"{stage}.time-v.txt"; wall="NA"
  if tv.exists():
   for ln in tv.read_text(errors="ignore").splitlines():
    if "Elapsed (wall clock) time" in ln: wall=ln.rsplit(": ",1)[-1].strip()
  lines.append(f"| {stage} | {obj.get('memory_cap_bytes','NA')} | {wall} | {obj.get('max_process_tree_pss_bytes','NA')} | {obj.get('max_process_tree_rss_bytes_record_only','NA')} | {obj.get('exit_code','NA')} | no |")
 lines += ["","- GPU: no; `nvidia-smi` returned NVML/driver version mismatch.","","## 4. 산출물·커밋","","- 산출물: `outputs/robomimic/square_mh/v21oc/graph_q_local/`","- 수정 저장소: 루트","- QC, FQL, DQC: 변경 없음","- 보고서 커밋 제목: `Report v2.1gq-local diagnosis`","","## push 명령","","- QC: 변경 없음","- FQL: 변경 없음","- DQC: 변경 없음","- 루트 push 대상(보고서 커밋 전):",*['  - `'+c+'`' for c in commits],"- 보고서 커밋은 이 목록 뒤에 추가됨(현재 HEAD)","- 명령:","```bash","cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc","```"]
 p=ROOT/"docs/reports/v2.1gq_local.md"; p.parent.mkdir(parents=True,exist_ok=True); p.write_text("\n".join(lines)+"\n")

def main():
 stage=sys.argv[1]
 if stage=="score": calculate()
 elif stage=="tables": tables()
 elif stage=="render": write_report(readj(OUT/"tables.json"),readj(OUT/"alignment.json"))
 else: raise SystemExit("usage: v21gq_local.py score|tables|render")
if __name__=="__main__": main()
