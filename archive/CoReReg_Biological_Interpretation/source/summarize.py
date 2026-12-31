from pathlib import Path
import json,itertools
import numpy as np,pandas as pd
from scipy.stats import spearmanr,t
ROOT=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parents[1];R=O/'results';R.mkdir(exist_ok=True)
TASKS='Production Production2 HepG2_bind HepG2_tr THLE_bind THLE_tr Liver'.split();SEEDS=[42,43,44,45,46];MODELS=['tabm','am_tabm','am_quadratic'];AA='ACDEFGHIKLMNPQRSTVWY'
def save(d,n):d.to_csv(R/(n+'.csv'),index=False,encoding='utf-8-sig');return d
def data(task):
 p=ROOT/('CoReReg_Project/paper_results/final_candidate_20261208/data/production/development.csv' if task=='Production' else f'CoReReg_Fit4Function_Final/data/{task}/development.csv');f=pd.read_csv(p);return f[f['set']=='validation'].reset_index(drop=True)
details=[];positions=[];pairs=[];attrows=[];singles=[];gridrows=[];quartets=[];obs=[];alignment=[];gridvalidation=[]
for task in TASKS:
 v=data(task);tokens=np.array([list(s) for s in v.AA]);y=v.target.to_numpy();n=len(v)
 for model in MODELS:
  for seed in SEEDS:
   p=O/'runs'/task/model/f's{seed}';meta=json.loads((p/'complete.json').read_text());details.append(meta);positions.append(pd.read_csv(p/'positions.csv'));pr=pd.read_csv(p/'pairs.csv');pairs.append(pr)
   if model!='tabm':
    z=np.load(p/'attention.npz');w=z['mean_weights'];ent=z['normalized_entropy']
    for b,h,i,j in itertools.product(range(2),range(4),range(7),range(7)):
     attrows.append(dict(task=task,model=model,seed=seed,branch=['additive','multiplicative'][b],head=h+1,query_slot=i+1,key_position=j+1,attention=w[b,h,i,j],entropy=ent[b,h,i]))
    pf=pd.read_csv(p/'positions.csv').groupby('position').normalized_delta_MSE.mean().sort_index();keymass=w.mean((0,1,2));sym=w.mean((0,1));pa=pr.groupby(['position_i','position_j']).normalized_rms.mean();atts=np.array([(sym[i-1,j-1]+sym[j-1,i-1])/2 for i,j in pa.index]);alignment.append(dict(task=task,model=model,seed=seed,key_attention_vs_position_importance_rho=spearmanr(keymass,pf).statistic,slot_symmetric_attention_vs_pair_rms_rho=spearmanr(atts,pa).statistic,normalized_attention_entropy=float(ent.mean()),note='descriptive; prompt slots are not residue queries'))
   if model=='am_quadratic':
    z=np.load(p/'single_residue_pdp.npz');f=z['predictions'].mean(-1);freq=z['frequencies'];center=f-(f*freq).sum(1,keepdims=True)
    for i,a in itertools.product(range(7),range(20)):
     subset=tokens[:,i]==AA[a];obsmean=float(y[subset].mean()) if subset.any() else np.nan
     singles.append(dict(task=task,seed=seed,position=i+1,residue=AA[a],centered_prediction=center[i,a],normalized_effect=center[i,a]/meta['scale'],validation_n=int(subset.sum()),observed_label_mean=obsmean,observed_marginal_difference=obsmean-y.mean()))
 # Literal same-background experimental rectangles, not perturbation predictions.
 for i,j in itertools.combinations(range(7),2):
  groups={}
  for seq,label in zip(v.AA,y):groups.setdefault(''.join(seq[k] for k in range(7) if k not in [i,j]),{})[(seq[i],seq[j])]=label
  nq=0;nb=0;vals=[]
  for background,g in groups.items():
   byrow={}
   for a,b in g:byrow.setdefault(a,set()).add(b)
   used=False
   for a,a2 in itertools.combinations(sorted(byrow),2):
    for b,b2 in itertools.combinations(sorted(byrow[a]&byrow[a2]),2):
     nq+=1;used=True;vals.append(g[a,b]-g[a,b2]-g[a2,b]+g[a2,b2])
   nb+=int(used)
  quartets.append(dict(task=task,position_i=i+1,position_j=j+1,n_experimental_rectangles=nq,n_backgrounds=nb,mean_abs_label_interaction=float(np.mean(np.abs(vals))) if vals else np.nan))
 selected=json.loads((O/'protocol'/f'{task}_selected_pairs.json').read_text())['pairs']
 for ii,jj in selected:
  i,j=ii-1,jj-1;inter=[];fmean=[]
  for seed in SEEDS:
   z=np.load(O/'runs'/task/'am_quadratic'/f's{seed}'/f'pair_grid_{ii}_{jj}.npz');vpred=z['predictions'];pa=z['frequency_i'];pb=z['frequency_j'];fi=(vpred*pb[None,:,None]).sum(1,keepdims=True);fj=(vpred*pa[:,None,None]).sum(0,keepdims=True);mu=(vpred*pa[:,None,None]*pb[None,:,None]).sum((0,1),keepdims=True);inte=vpred-fi-fj+mu;inter.append(inte);fmean.append(vpred.mean(-1))
  inter=np.stack(inter);seedmeans=inter.mean(-1);avg_bg=inter.mean(0);grand=seedmeans.mean(0);sd=seedmeans.std(0,ddof=1);labeldiff=np.full((20,20),np.nan);counts=np.zeros((20,20),int)
  for a,b in itertools.product(range(20),range(20)):
   ma=tokens[:,i]==AA[a];mb=tokens[:,j]==AA[b];ab=ma&mb;count=int(ab.sum());counts[a,b]=count;raw=float(y[ab].mean()) if count else np.nan;excess=raw-y[ma].mean()-y[mb].mean()+y.mean() if count else np.nan;labeldiff[a,b]=excess
   gridrows.append(dict(task=task,position_i=ii,position_j=jj,residue_i=AA[a],residue_j=AA[b],model_interaction_mean=grand[a,b],model_interaction_seed_sd=sd[a,b],model_interaction_seed_ci95_low=grand[a,b]-t.ppf(.975,4)*sd[a,b]/np.sqrt(5),model_interaction_seed_ci95_high=grand[a,b]+t.ppf(.975,4)*sd[a,b]/np.sqrt(5),positive_seeds=int((seedmeans[:,a,b]>0).sum()),validation_n=count,observed_pair_mean=raw,observed_pair_excess=excess,background_positive_fraction=float((avg_bg[a,b]>0).mean()),background_sd=float(avg_bg[a,b].std(ddof=1)),supported=count>=20))
  mask=(counts>=20)&np.isfinite(labeldiff);rho=float(spearmanr(grand[mask],labeldiff[mask]).statistic) if mask.sum()>2 else np.nan;gridvalidation.append(dict(task=task,position_i=ii,position_j=jj,n_pairs_support20=int(mask.sum()),model_vs_observational_excess_rho=rho,sign_agreement_fraction=float(np.mean(np.sign(grand[mask])==np.sign(labeldiff[mask]))) if mask.any() else np.nan,n_backgrounds=128,n_seeds=5,n_total_combinations=400,note='observational excess retains confounding by other positions; exploratory grid selected on interaction score'))

details=save(pd.DataFrame(details),'checkpoint_and_intervention_105');pos=save(pd.concat(positions,ignore_index=True),'position_permutation_raw');pair=save(pd.concat(pairs,ignore_index=True),'pair_interaction_raw');att=save(pd.DataFrame(attrows),'attention_all_heads');single=save(pd.DataFrame(singles),'single_residue_per_seed');grid=save(pd.DataFrame(gridrows),'residue_pairs_all_5600');save(pd.DataFrame(quartets),'experimental_quartet_support');save(pd.DataFrame(gridvalidation),'grid_observational_agreement');alignment=save(pd.DataFrame(alignment),'attention_functional_alignment')
ps=pos.groupby(['task','model','seed','position'])[['delta_MSE','normalized_delta_MSE','rms_prediction_change','normalized_rms']].mean().reset_index();ps['rank']=ps.groupby(['task','model','seed']).normalized_delta_MSE.rank(ascending=False,method='min');save(ps,'position_per_seed')
def grouped(d,keys,cols):
 z=d.groupby(keys)[cols].agg(['mean','std']).reset_index();z.columns=['_'.join(c).rstrip('_') for c in z.columns];return z
psu=grouped(ps,['task','model','position'],['delta_MSE','normalized_delta_MSE','rms_prediction_change','normalized_rms']);top=ps.assign(top1=ps['rank']==1,top3=ps['rank']<=3).groupby(['task','model','position'])[['top1','top3']].sum().reset_index();psu=psu.merge(top);save(psu,'position_summary')
pi=pair.groupby(['task','model','seed','position_i','position_j'])[['interaction_rms','normalized_rms','mean_abs_interaction']].mean().reset_index();pi['rank']=pi.groupby(['task','model','seed']).normalized_rms.rank(ascending=False,method='min');save(pi,'pair_per_seed');pis=grouped(pi,['task','model','position_i','position_j'],['interaction_rms','normalized_rms']);ranks=pi.assign(top3=pi['rank']<=3).groupby(['task','model','position_i','position_j']).top3.sum().reset_index();pis=pis.merge(ranks);save(pis,'pair_summary')
su=grouped(single,['task','position','residue'],['centered_prediction','normalized_effect']);su=su.merge(single.drop_duplicates(['task','position','residue'])[['task','position','residue','validation_n','observed_label_mean','observed_marginal_difference']]);save(su,'single_residue_summary')
profiles={t:su[su.task==t].sort_values(['position','residue']) for t in TASKS};sim=[]
for a in TASKS:
 for b in TASKS:
  mask=(profiles[a].validation_n.to_numpy()>=20)&(profiles[b].validation_n.to_numpy()>=20)
  sim.append(dict(task_a=a,task_b=b,residue_profile_spearman=spearmanr(profiles[a].normalized_effect_mean.to_numpy()[mask],profiles[b].normalized_effect_mean.to_numpy()[mask]).statistic,n_supported_position_residues=int(mask.sum())))
save(pd.DataFrame(sim),'phenotype_profile_similarity')
pp={t:psu[(psu.task==t)&(psu.model=='am_quadratic')].sort_values('position').normalized_delta_MSE_mean.to_numpy() for t in TASKS};save(pd.DataFrame([dict(task_a=a,task_b=b,position_importance_spearman=spearmanr(pp[a],pp[b]).statistic) for a in TASKS for b in TASKS]),'phenotype_position_similarity')
groups={'basic_KR':'KR','acidic_DE':'DE','polar_NQST':'NQST','hydrophobic_AVILMFWY':'AVILMFWY','glycine':'G','proline':'P','histidine':'H','cysteine':'C'};properties=[]
for (task,posi),g in su.groupby(['task','position']):
 for name,aas in groups.items():
  ss=g[g.residue.isin(list(aas))];w=ss.validation_n.to_numpy();properties.append(dict(task=task,position=posi,property_class=name,frequency_weighted_effect=float(np.average(ss.centered_prediction_mean,weights=w)) if w.sum() else np.nan,normalized_effect=float(np.average(ss.normalized_effect_mean,weights=w)) if w.sum() else np.nan,validation_n=int(w.sum())))
save(pd.DataFrame(properties),'residue_property_profiles')
ex=grid[grid.supported].copy();ex['abs_effect']=ex.model_interaction_mean.abs();examples=ex.sort_values('abs_effect',ascending=False).groupby('task',sort=False).head(8);save(examples,'strongest_supported_examples_both_signs')
toppos=psu[psu.model=='am_quadratic'].sort_values('normalized_delta_MSE_mean',ascending=False).groupby('task',sort=False).head(3);save(toppos,'top_positions');toppair=pis[pis.model=='am_quadratic'].sort_values('normalized_rms_mean',ascending=False).groupby('task',sort=False).head(3);save(toppair,'top_pairs')
summary=dict(checkpoints=len(details),max_validation_replay_RMSE_difference=float(details.rmse_replay_difference.max()),all_finite_metrics=bool(np.isfinite(ps.delta_MSE).all()),pair_grid_rows=len(grid),supported_pair_grid_rows=int(grid.supported.sum()),experimental_quartets=int(pd.DataFrame(quartets).n_experimental_rectangles.sum()),positive_seed_ci='descriptive n=5, not corrected; no significance claims',new_training=False,test_access=False)
(R/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print(json.dumps(summary));print(toppos[['task','position','normalized_delta_MSE_mean','top1','top3']].to_string(index=False));print(toppair[['task','position_i','position_j','normalized_rms_mean','top3']].to_string(index=False));print(pd.DataFrame(gridvalidation).to_string(index=False))
