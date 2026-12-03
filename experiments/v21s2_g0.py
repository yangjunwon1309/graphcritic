from __future__ import annotations
import hashlib, json, os, subprocess, sys
from pathlib import Path
import h5py

ROOT=Path('/home/yjw/graphcritic')
SEED1=ROOT/'outputs/robomimic/v21s1'
SPEC={
 'square_wo50': {
  'label':'Square WO50','parent':'square_mh','variant':'wo50','task':'square','horizon':400,
  'dataset':ROOT/'outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5',
  'dataset_sha':'52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515',
  'graph':ROOT/'outputs/robomimic/square_mh/v21b/graph',
  'search_meta':ROOT/'outputs/robomimic/v21e/selection_ood_diag/subset_memmap/square/metadata.json',
  'tau':6.2074664116,'ref_label':'Square WO50',
 },
 'transport_mh300': {
  'label':'Transport MH 300','parent':'transport_mh','variant':'mh300','task':'transport','horizon':800,
  'dataset':Path.home()/'.robomimic/transport/mh/low_dim_v15.hdf5',
  'dataset_sha':'b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347',
  'graph':ROOT/'outputs/robomimic/transport_mh/v21t_mh_gc/graph',
  'search_meta':ROOT/'outputs/robomimic/transport_mh/v21t_mh_gc/eval/cache/support/metadata.json',
  'tau':9.824492645263675,'ref_label':'Transport MH 300',
 }
}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def flags(name,cond,seed):
 s=SPEC[name]; p=ROOT/f"outputs/robomimic/{s['parent']}/v21s{seed}/{s['variant']}/runs/{cond}/seed{seed}"
 xs=sorted(p.rglob('flags.json')) if p.exists() else []
 if len(xs)!=1: raise FileNotFoundError(f'{name}/{cond}/seed{seed} flags.json count {len(xs)} under {p}')
 return xs[0]
def resolve(p):
 p=Path(str(p)).expanduser()
 if p.is_file():return p
 for old in ('/home/url/graphcritic','/home/yjw/graphcritic'):
  try:q=ROOT/p.relative_to(old)
  except ValueError:continue
  if q.is_file():return q
 return p

def main():
 errors=[]; results={}; source_g0_path=ROOT/'outputs/robomimic/v21s1/gates/g0.json'
 source_g0=json.loads(source_g0_path.read_text())
 code_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','v2.1s1'],text=True).strip()
 included=subprocess.run(['git','-C',str(ROOT),'merge-base','--is-ancestor','26cc39e','v2.1s1']).returncode==0
 branch=subprocess.check_output(['git','-C',str(ROOT),'branch','--show-current'],text=True).strip()
 root_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
 origin_q=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','origin/quasi_develop'],text=True).strip()
 root_merge_base=subprocess.check_output(['git','-C',str(ROOT),'merge-base','HEAD','origin/quasi_develop'],text=True).strip()
 ancestry=subprocess.run(['git','-C',str(ROOT),'merge-base','--is-ancestor','570f576','origin/quasi_develop']).returncode==0
 if branch!='v2.1s2':errors.append(f'wrong root branch: {branch}')
 ahead_behind=subprocess.check_output(['git','-C',str(ROOT),'rev-list','--left-right','--count','quasi_develop...origin/quasi_develop'],text=True).split()
 if not ahead_behind or int(ahead_behind[0])!=0:errors.append('local quasi_develop has commits absent from origin')
 if root_merge_base!=origin_q:errors.append('v2.1s2 does not descend from origin/quasi_develop')
 if not ancestry:errors.append('origin/quasi_develop lacks v2.1wb ancestor 570f576')
 if not included:errors.append('local v2.1s1 lacks proposal-count fix 26cc39e')
 expected_heads={'third_party/qc':'d2d62340b7dc3149f04a640870352f95ca5ab1e8',
                 'third_party/fql':'e8cd16eb490332924dfa2492097219f181765933',
                 'third_party/dqc':'f9ba3c71e479cac163e34de3a9f69f19813de4fd'}
 actual_heads={}
 for rel,expected in expected_heads.items():
  actual=subprocess.check_output(['git','-C',str(ROOT/rel),'rev-parse','HEAD'],text=True).strip(); actual_heads[rel]=actual
  if actual!=expected:errors.append(f'{rel} head {actual} != expected {expected}')
 for repo in [ROOT,ROOT/'third_party/qc',ROOT/'third_party/fql',ROOT/'third_party/dqc']:
  status=subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True)
  if status:errors.append(f'dirty repository at G0 start: {repo}')
 for name,s in SPEC.items():
  old=source_g0['inputs'][s['ref_label']]
  d=s['dataset']; g=s['graph']; mpath=s['search_meta']; output=ROOT/f"outputs/robomimic/{s['parent']}/v21s2/{s['variant']}"
  if not old.get('passed'): errors.append(f'{s["label"]}: v2.1s1 source G0 did not pass')
  for p in [d,mpath,g/'cost_steps.npy',g/'graph_targets.npz',g/'graph_targets.json',g/'gsr_retrieval_weights.npy',g/'gsr_retrieval_weights.json']:
   if not p.is_file(): errors.append(f'{s["label"]}: missing {p}')
  if errors and any(not p.is_file() for p in [d,mpath,g/'cost_steps.npy',g/'graph_targets.npz',g/'gsr_retrieval_weights.npy']):
   continue
  dataset_hash=sha(d)
  with h5py.File(d,'r') as f:
   demos=sorted(f['data'].keys())
   rows=sum(int(f['data'][k]['actions'].shape[0]) for k in demos)
  meta=json.loads(mpath.read_text())
  tau_path=(ROOT/'outputs/robomimic/transport_mh/v21t_mh_gc/eval/calib.json') if s['task']=='transport' else None
  tau=float(json.loads(tau_path.read_text())['tau']) if tau_path else float(s['tau'])
  old_tau=old['tau']; old_tau=float(old_tau['value'] if isinstance(old_tau,dict) else old_tau)
  search_files={k:str(resolve(v)) for k,v in meta.get('files',{}).items()}
  missing_search=[p for p in search_files.values() if not Path(p).is_file()]
  bcflags={}; graphflags={}; fpaths={}
  for cond in ('BC','GRAPH'):
   fp=flags(name,cond,1); fpaths[cond]=str(fp); ff=json.loads(fp.read_text())
   (bcflags if cond=='BC' else graphflags).update(ff)
  # Both seed-1 flag files must use the exact source data; GRAPH must keep external files.
  checks={
   'source_seed1_g0_pass':bool(old.get('passed')),
   'dataset_sha256':dataset_hash==s['dataset_sha'],
   'demo_count':len(demos)==int(old['demos']),
   'row_count':rows==int(old['rows']),
   'seed1_bc_flags':bcflags.get('seed')==1 and bcflags.get('robomimic_task')==s['task'] and Path(str(bcflags.get('robomimic_dataset_path',''))).expanduser()==d,
   'seed1_graph_flags':graphflags.get('seed')==1 and graphflags.get('robomimic_task')==s['task'] and Path(str(graphflags.get('robomimic_dataset_path',''))).expanduser()==d,
   'graph_mode_external':graphflags.get('critic_mode')=='graph' and graphflags.get('agent',{}).get('bc_weight_mode')=='external',
   'graph_targets_path':Path(str(graphflags.get('graph_targets',''))).resolve()==(g/'graph_targets.npz').resolve(),
   'weight_path':Path(str(graphflags.get('bc_weights',''))).resolve()==(g/'gsr_retrieval_weights.npy').resolve(),
   'cost_sha256':sha(g/'cost_steps.npy')==old['graph']['cost_sha256'],
   'target_sha256':sha(g/'graph_targets.npz')==old['graph']['target_sha256'],
   'weight_sha256':sha(g/'gsr_retrieval_weights.npy')==old['graph']['weight_sha256'],
   'graph_rows':len(__import__('numpy').load(g/'cost_steps.npy',mmap_mode='r',allow_pickle=False))==rows,
   'tau':abs(float(tau)-old_tau)<1e-10,
   'search_metadata':not missing_search and mpath.is_file(),
  }
  if s['task']=='square': checks['tau_expected']=abs(float(tau)-s['tau'])<1e-10
  else: checks['tau_expected']=abs(float(tau)-s['tau'])<1e-10
  if not all(checks.values()): errors.extend(f'{s["label"]}: failed {k}' for k,v in checks.items() if not v)
  results[name]={
   'setting':name,'label':s['label'],'passed':all(checks.values()),'checks':checks,
   'dataset':str(d),'dataset_sha256':dataset_hash,'expected_dataset_sha256':s['dataset_sha'],
   'demos':len(demos),'rows':rows,'horizon':s['horizon'],'seed1_flags':fpaths,
   'graph':{'dir':str(g),'cost_sha256':sha(g/'cost_steps.npy'),'target_sha256':sha(g/'graph_targets.npz'),
            'weight_sha256':sha(g/'gsr_retrieval_weights.npy'),'rows':len(__import__('numpy').load(g/'cost_steps.npy',mmap_mode='r',allow_pickle=False))},
   'search':{'metadata_path':str(mpath),'metadata_sha256':sha(mpath),'files':search_files,
             'missing_files':missing_search,'tau':float(tau),'observation_width':meta.get('observation_dim',meta.get('obs_dim'))},
  }
 if len(results)!=len(SPEC): errors.append('one or more settings skipped because files were missing')
 gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv'],capture_output=True,text=True)
 gpu_rows=[x.strip() for x in gpu.stdout.splitlines()[1:] if x.strip()]
 if gpu.returncode or gpu_rows: errors.append('GPU compute process present or nvidia-smi failed')
 results_meta={
  'passed':not errors,'errors':errors,'branch':subprocess.check_output(['git','-C',str(ROOT),'branch','--show-current'],text=True).strip(),
  'root_head':root_head,'import_commit':'cd72381',
  'origin_quasi_develop':origin_q,'root_merge_base':root_merge_base,'root_570f576_ancestor':ancestry,
  'origin_quasi_ahead_behind_local':' '.join(ahead_behind),
  'v2.1s1_source_head':code_commit,'v2.1s1_contains_26cc39e':included,
  'imported_files':{
   'experiments/v21s2_seed2.py':'experiments/v21s1_seed1.py',
   'experiments/v21s2_run_stage.sh':'experiments/v21s1_run_stage.sh',
   'experiments/v21s2_watch_pss.py':'experiments/v21s1_watch_pss.py',
   'experiments/v21s2_memory.py':'experiments/v21s1_memory.py',
   'experiments/v21s2_transport_eval_helpers.py':'experiments/v21s1_transport_eval_helpers.py'},
  'dqc_head':actual_heads['third_party/dqc'],'qc_head':actual_heads['third_party/qc'],'fql_head':actual_heads['third_party/fql'],
  'gpu_compute_processes':gpu_rows,'inputs':results,
 }
 for repo in [ROOT,ROOT/'third_party/qc',ROOT/'third_party/fql',ROOT/'third_party/dqc']:
  status=subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True)
  if status: results_meta['passed']=False; results_meta['errors'].append(f'dirty repository: {repo}')
 for name,s in SPEC.items():
  out=ROOT/f"outputs/robomimic/{s['parent']}/v21s2/{s['variant']}/gates/g0.json"
  out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(results_meta,indent=2,sort_keys=True)+'\n')
 if results_meta['passed']:
  src=ROOT/'outputs/robomimic/transport_mh/v21s1/mh300/gates/p1.json'
  prior=json.loads(src.read_text())
  p1={'passed':bool(prior.get('passed')),'rechecked':False,'inherited_from':str(src),
      'source_seed':1,'evaluation_code_unchanged_commit':'cd72381','source_record':prior}
  if not p1['passed']:
   results_meta['passed']=False; results_meta['errors'].append('v2.1s1 Transport P1 gate was not passed')
  else:
   p=ROOT/'outputs/robomimic/transport_mh/v21s2/mh300/gates/p1.json'; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(p1,indent=2,sort_keys=True)+'\n')
  # Refresh G0 files after possible inherited-P1 failure bookkeeping.
  for name,s in SPEC.items():
   out=ROOT/f"outputs/robomimic/{s['parent']}/v21s2/{s['variant']}/gates/g0.json"
   out.write_text(json.dumps(results_meta,indent=2,sort_keys=True)+'\n')
 print(json.dumps(results_meta,indent=2,sort_keys=True))
 return 0 if results_meta['passed'] else 4
if __name__=='__main__': raise SystemExit(main())
