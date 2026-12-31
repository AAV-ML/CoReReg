"""Post-hoc analysis of frozen checkpoints. User-authorized test confirmation; no training or optimizer."""
from pathlib import Path
import sys,json,hashlib,time,itertools,traceback
import numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'CoReReg_Fit4Function_Final'))
from src.model import RegressionModel,encode,ALPHABET
TASKS='Production Production2 HepG2_bind HepG2_tr THLE_bind THLE_tr Liver'.split()
SEEDS=[42,43,44,45,46];MODELS=['tabm','am_tabm','am_quadratic'];PAIRS=list(itertools.combinations(range(7),2))
for d in ['source','results','runs','figures','protocol']: (OUT/d).mkdir(exist_ok=True,parents=True)
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def paths(t,m,s):
 r=ROOT/('CoReReg_Fit4Function_Seed42' if s==42 else 'CoReReg_Project/paper_results/final_candidate_20261208' if t=='Production' else 'CoReReg_Fit4Function_Final')
 tt='production' if t=='Production' and s!=42 else t
 return r/'runs'/tt/m/f's{s}'
def data(t):
 p=ROOT/('CoReReg_Project/paper_results/final_candidate_20261208/data/production/development.csv' if t=='Production' else f'CoReReg_Fit4Function_Final/data/{t}/development.csv')
 d=pd.read_csv(p);tr=d[d['set']=='train']
 if t=='Production':
  tp=p.parent/'test.npz';z=np.load(tp);v=pd.DataFrame({'AA':z['AA'],'target':z['target']});files=[tp]
 else:
  ti=p.parent/'test_inputs.csv';tt=p.parent/'heldout_targets.csv';v=pd.read_csv(ti).merge(pd.read_csv(tt),on='row_id',validate='one_to_one',sort=False);files=[ti,tt]
 assert v.AA.is_unique and not set(v.AA)&set(d.AA)
 dump(OUT/'protocol'/f'{t}_data.json',dict(test_n=len(v),development_sha256=sha(p),test_files={str(q):sha(q) for q in files},train_label_sd=float(tr.target.std(ddof=1))))
 return v,float(tr.target.std(ddof=1)),p

def archived(t,m,s):
 root=paths(t,m,s).parents[3];tt='production' if t=='Production' and s!=42 else t
 path=root/'evaluation'/tt/m/f's{s}'/'predictions.npz' if t=='Production' and s!=42 else root/'evaluation'/tt/'predictions.npz'
 z=np.load(path);return z['target'],z['prediction' if t=='Production' and s!=42 else f'{m}_s{s}']

def load(t,m,s):
 p=paths(t,m,s);v=json.loads((p/'validation.json').read_text(encoding='utf-8-sig'));assert sha(p/'best.pt')==v['checkpoint_sha256']
 mo=RegressionModel(m!='tabm','quadratic' if m=='am_quadratic' else 'original').cuda().eval();c=torch.load(p/'best.pt',map_location='cpu',weights_only=False);mo.load_state_dict(c['state'],strict=True)
 for x in mo.parameters():x.requires_grad_(False)
 return mo,v
@torch.inference_mode()
def predict(m,x,bypass=False):
 out=[]
 for chunk in torch.split(x,256):
  if bypass:
   h=torch.nn.functional.one_hot(chunk,20).float();z=m.core.output(m.core.backbone(m.core.ensemble_view(h.flatten(1)))).squeeze(-1)
  else:z=m(chunk)
  out.append(z.mean(1).cpu().numpy())
 return np.concatenate(out).astype('float64')
@torch.inference_mode()
def attention(m,x):
 am=m.interaction;av=[];entropy=[];norms=[]
 for xx in torch.split(x,256):
  b=len(xx);one=torch.nn.functional.one_hot(xx,20).float();h=am.embed(one)+am.position;split=lambda z:z.reshape(b,7,4,8).transpose(1,2)
  ww=[]
  for branch in range(2):
   inp=h if branch==0 else torch.nn.functional.relu(h).log1p();q=split(am.q[branch](am.prompt[branch][None].expand(b,-1,-1)));k=split(am.k[branch](inp));w=(q@k.transpose(-1,-2)/np.sqrt(8)).softmax(-1);w=w/w.sum(-1,keepdim=True).clamp_min(1e-8);ww.append(w.cpu().numpy())
  ww=np.stack(ww,axis=1);av.append(ww);entropy.append(-(ww*np.log(np.clip(ww,1e-12,None))).sum(-1)/np.log(7));enh=am(one);norms.append(((enh-one).square().sum((1,2))/one.square().sum((1,2))).sqrt().cpu().numpy())
 weights=np.concatenate(av);return weights.mean(0),np.concatenate(entropy).mean(0),np.concatenate(norms),2*am.mix_gate(torch.zeros(1,32,device='cuda')).softmax(-1).cpu().numpy()[0]

protocol=dict(model_frozen=True,new_training=False,independent_test_access=True,analysis_partition="test",reference_partition="validation",historical_exposure="Production test previously used; other tasks historical use documented in data audit",checkpoint_seeds=SEEDS,tasks=TASKS,models=MODELS,analysis_rng=20261215,
 positions='1..7 are inserted peptide positions, not capsid VP1 residue numbers',
 pfi={'n':2048,'repeats':3,'metric':'MSE(permuted)-MSE(original), divided by train-label variance','permutation':'within fixed test subset; same permutations for seeds/models'},
 interactions={'n':512,'donors':2,'all_pairs':21,'formula':'f(x)-f(x_i<-d_i)-f(x_j<-d_j)+f(x_ij<-d_ij)','score':'RMS calculated separately over 512 backgrounds per donor; average two donor RMS, then five seeds; normalized by unchanged train-label SD'},
 residue_profile={'n_background':256,'all_positions':7,'all_residues':20,'centering':'frozen original validation frequencies; same centering reference'},
 residue_pair_grid={'top_pairs_per_task':2,'selection':'14 position pairs copied from validation analysis before test inference; no re-selection','n_background':128,'different_from_ranking_subset':True,'all_combinations':400,'centering':'weighted double centering using frozen original validation frequencies','minimum_observed_validation_support_for_examples':20},
 attention={'rows':'learned prompt/output slots','columns':'input peptide positions','warning':'attention is not residue contact or causal interaction'},
 caveats=['perturbed sequences can be off distribution','seed SD is not biological replicate uncertainty','candidate grids selected on validation only; no test-driven reselection','no wet-lab validation','same-library tasks and different label-available subsets'],
 source_hashes={'model.py':sha(ROOT/'CoReReg_Fit4Function_Final/src/model.py'),'analyze.py':sha(__file__)})
pp=OUT/'protocol/analysis_protocol.json'
if pp.exists():assert json.loads(pp.read_text())==protocol
else:dump(pp,protocol)
for ti,t in enumerate(TASKS):
 v,scale,source=data(t);tok=encode(v.AA);n=len(v);rng=np.random.default_rng(20261215+ti);order=rng.permutation(n);idx=order[:min(2048,n)];ib=order[:512];ip=order[512:768];ig=order[768:896]
 x=torch.tensor(tok,device='cuda');xs=x[idx];xb=x[ib];freq=np.load(ROOT/'CoReReg_Biological_Interpretation/runs'/t/'am_quadratic/s42/single_residue_pdp.npz')['frequencies']
 perms=[rng.permutation(len(idx)) for _ in range(3)];donors=[rng.permutation(len(ib)) for _ in range(2)]
 dump(OUT/'protocol'/f'{t}_sampling.json',dict(n_test=n,train_label_sd=scale,development_sha256=sha(source),pfi_indices=idx.tolist(),interaction_indices=ib.tolist(),single_background_indices=ip.tolist(),grid_background_indices=ig.tolist()))
 for model in MODELS:
  for seed in SEEDS:
   out=OUT/'runs'/t/model/f's{seed}';out.mkdir(parents=True,exist_ok=True)
   if (out/'complete.json').exists():print('SKIP',t,model,seed,flush=True);continue
   start=time.monotonic();m,valid=load(t,model,seed);base=predict(m,x);ay,ap=archived(t,model,seed);assert np.allclose(ay,v.target.to_numpy(),rtol=0,atol=1e-10);assert np.max(np.abs(ap-base))<1e-4;archive_rmse=float(np.sqrt(np.mean((ay-ap)**2)));baseMSE=float(np.mean((base-v.target.to_numpy())**2));pos=[];pairs=[]
   for ri,perm in enumerate(perms):
    donor=xs[perm]
    for j in range(7):
     z=xs.clone();z[:,j]=donor[:,j];pr=predict(m,z);delta=pr-base[idx]
     pos.append(dict(task=t,model=model,seed=seed,repeat=ri,position=j+1,delta_MSE=float(np.mean((pr-v.target.to_numpy()[idx])**2)-np.mean((base[idx]-v.target.to_numpy()[idx])**2)),normalized_delta_MSE=float((np.mean((pr-v.target.to_numpy()[idx])**2)-np.mean((base[idx]-v.target.to_numpy()[idx])**2))/scale**2),rms_prediction_change=float(np.sqrt(np.mean(delta**2))),normalized_rms=float(np.sqrt(np.mean(delta**2))/scale)))
   for ri,perm in enumerate(donors):
    donor=xb[perm];single=[]
    for j in range(7):
     z=xb.clone();z[:,j]=donor[:,j];single.append(predict(m,z))
    for i,j in PAIRS:
     z=xb.clone();z[:,i]=donor[:,i];z[:,j]=donor[:,j];pij=predict(m,z);inter=base[ib]-single[i]-single[j]+pij
     pairs.append(dict(task=t,model=model,seed=seed,repeat=ri,position_i=i+1,position_j=j+1,interaction_rms=float(np.sqrt(np.mean(inter**2))),normalized_rms=float(np.sqrt(np.mean(inter**2))/scale),interaction_mean=float(inter.mean()),mean_abs_interaction=float(np.abs(inter).mean())))
   pd.DataFrame(pos).to_csv(out/'positions.csv',index=False);pd.DataFrame(pairs).to_csv(out/'pairs.csv',index=False)
   np.savez_compressed(out/'test_predictions.npz',AA=v.AA.to_numpy(),target=v.target.to_numpy(),prediction=base)
   details=dict(task=t,model=model,seed=seed,baseline_test_RMSE=float(np.sqrt(baseMSE)),archived_test_RMSE=archive_rmse,prediction_replay_max_difference=float(np.max(np.abs(ap-base))),rmse_replay_difference=abs(np.sqrt(baseMSE)-archive_rmse),checkpoint_sha256=valid['checkpoint_sha256'],scale=scale)
   if model!='tabm':
    att,ent,norm,gates=attention(m,x[idx]);np.savez_compressed(out/'attention.npz',mean_weights=att,normalized_entropy=ent,correction_norm_ratio=norm,gates=gates)
    off=predict(m,x,bypass=True);details.update(amfusion_bypass_RMSE=float(np.sqrt(np.mean((off-v.target.to_numpy())**2))),correction_norm_median=float(np.median(norm)),gate_add=float(gates[0]),gate_multiply=float(gates[1]))
   if model=='am_quadratic':
    values=np.empty((7,20,len(ip)))
    for j in range(7):
     z=x[ip][None,:,:].expand(20,-1,-1).clone();z[:,:,j]=torch.arange(20,device='cuda')[:,None];values[j]=predict(m,z.reshape(-1,7)).reshape(20,-1)
    np.savez_compressed(out/'single_residue_pdp.npz',predictions=values,frequencies=freq,background_AA=v.AA.to_numpy()[ip])
   details['elapsed_seconds']=time.monotonic()-start;dump(out/'complete.json',details);print('DONE',t,model,seed,round(details['elapsed_seconds'],1),'s',flush=True);del m;torch.cuda.empty_cache()
 # Only after all primary comparisons finish: two explicitly exploratory residue grids.
 frozen=json.loads((ROOT/'CoReReg_Biological_Interpretation/protocol'/f'{t}_selected_pairs.json').read_text());top=[tuple(p) for p in frozen['pairs']];dump(OUT/'protocol'/f'{t}_selected_pairs.json',dict(method=protocol['residue_pair_grid']['selection'],pairs=frozen['pairs']))
 for seed in SEEDS:
  out=OUT/'runs'/t/'am_quadratic'/f's{seed}'
  if (out/'grid_complete.json').exists():continue
  start=time.monotonic();m,_=load(t,'am_quadratic',seed)
  for ii,jj in top:
   i,j=ii-1,jj-1;z=x[ig][None,:,:].expand(400,-1,-1).clone();a=torch.arange(20,device='cuda').repeat_interleave(20);b=torch.arange(20,device='cuda').repeat(20);z[:,:,i]=a[:,None];z[:,:,j]=b[:,None]
   values=predict(m,z.reshape(-1,7)).reshape(20,20,len(ig));np.savez_compressed(out/f'pair_grid_{ii}_{jj}.npz',predictions=values,frequency_i=freq[i],frequency_j=freq[j],background_AA=v.AA.to_numpy()[ig])
  dump(out/'grid_complete.json',dict(task=t,seed=seed,elapsed_seconds=time.monotonic()-start));print('GRID',t,seed,round(time.monotonic()-start,1),'s',flush=True);del m;torch.cuda.empty_cache()
print('ALL COMPLETE',flush=True)
