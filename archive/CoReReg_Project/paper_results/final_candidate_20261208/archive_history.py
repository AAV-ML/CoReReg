"""Preserve all specified ablation evidence, including invalid/dead-capacity attempts."""
from pathlib import Path
import shutil,json
import numpy as np
import pandas as pd
import torch
from src.common import ROOT,sha,save,read
W=ROOT;P=W.parents[1];H=W/'historical_ablation';H.mkdir(exist_ok=True)
groups={
 'three_factor':('paper_stage1_factorial8_20261203','validation_per_seed.csv','Three factors: spectrum, AMFusion, compound quadratic+residual; three seeds.'),
 'activation_mechanism':('paper_stage2_mechanism_20261208','per_seed.csv','Activation controls without spectrum five seeds; spectral controls matched three seeds; retain original separate comparison scopes.'),
 'residual_gates':('backbone_controls5_20261202','validation_per_seed.csv','Historical full spectrum+AMFusion background, three seeds; not final no-spectrum model.'),
 'quadratic_factorial_initial':('quadratic_factorial5_20261203','validation_per_seed.csv','Includes dead ReLU capacity-control failure; do not treat initial E5 as effective matched capacity.'),
 'quadratic_factorial_repaired':('quadratic_factorial5_20261203/capacity_repair','all_attempts_per_seed.csv','Contains initial failed and repaired LeakyReLU E5. Both encoders retained, three seeds.')}
records=[];index=[];sections=['# 已有消融实验汇总','','只复用同条件证据，不重复训练。旧含谱编码背景的控制不冒充最终无谱模型的容量排除证据。开发集结果与正式测试表分开。','']
def cp(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():assert sha(source)==sha(dest)
    else:shutil.copy2(source,dest)
for name,(folder,table,scope) in groups.items():
    source=P/'experiments'/folder;out=H/name;out.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.csv','.json','.md','.py','.log']:cp(path,out/path.name)
    if name=='quadratic_factorial_repaired':
        for path in source.parent.glob('*.py'):cp(path,out/'source_code'/path.name)
    frame=pd.read_csv(source/table)
    for i,r in enumerate(frame.to_dict('records')):
        if 'source' in r:
            base=Path(r['source']);weight=base/'best.pt'
            if not weight.exists():weight=base/f"s{int(r['seed'])}"/'best.pt'
        else:weight=source/'runs'/str(r['kind'])/f"s{int(r['seed'])}"/'best.pt'
        assert weight.exists(),weight;digest=sha(weight);dest=H/'weights'/f'{digest}.pt';cp(weight,dest)
        for fn in ['history.csv','history.json','validation.json','result.json']:
            q=weight.parent/fn
            if q.exists():cp(q,H/'fit_records'/digest/fn)
        for q in [weight.parent.parent/'recipe.json',weight.parent.parent/'protocol.json']:
            if q.exists():cp(q,H/'fit_records'/digest/q.name)
        records.append(dict(group=name,scope=scope,row=i,seed=int(r['seed']),source=str(weight),archived=str(dest.relative_to(W)),sha256=digest,model=r.get('kind',r.get('bits')),**{k:r[k] for k in ['parameters','RMSE','MAE','R2','Pearson','Spearman'] if k in r}))
    report=source/'RESULTS.md'
    sections+=['## '+name,'',scope,'']
    if report.exists():sections.append(report.read_text(encoding='utf-8'))
    index.append(dict(group=name,source=str(source),scope=scope,rows=len(frame),table=str((out/table).relative_to(W))))
# Preserve old shared model/training code required to understand historical graphs.
bundle=P/'deliverables/AAV7_SpectralInteraction_FullPipeline_20261201'
for path in (bundle/'src').glob('*.py'):cp(path,H/'shared_source'/path.name)
cp(bundle/'config.json',H/'shared_source/config.json')
cp(P/'experiments/literature_backbone_20261202/training_engine.py',H/'shared_source/training_engine.py')
pd.DataFrame(records).to_csv(H/'checkpoint_manifest.csv',index=False);pd.DataFrame(index).to_csv(H/'index.csv',index=False)
(W/'ABLATION_TABLES.md').write_text('\n'.join(sections)+'\n',encoding='utf-8')
# Reuse all actual final-candidate mechanism data; re-extract coefficients from this package.
S=P/'experiments/paper_stage2_mechanism_20261208';M=W/'mechanism';M.mkdir(exist_ok=True)
for name in ['coefficients','amplitude_ratios','channel_amplitude_ratios','activation_curves','zero_interventions','coefficient_best_last_drift','training_stability']:
    d=pd.read_csv(S/f'{name}.csv');d=d[d.kind=='quadratic'].copy();d['model']='am_quadratic';d.to_csv(M/f'{name}.csv',index=False)
d=pd.read_csv(M/'coefficients.csv')
for seed in [17,43,44,45,46]:
    checkpoint=W/f'runs/production/am_quadratic/s{seed}/best.pt';c=torch.load(checkpoint,map_location='cpu',weights_only=False)
    for layer in [2,3]:
        actual=c['state'][f'core.backbone.base.blocks.{layer-1}.1.coefficient'].numpy();expected=d[(d.seed==seed)&(d.layer==layer)].sort_values('channel').coefficient.to_numpy()
        assert np.max(abs(actual-expected))<1e-15
with np.load(S/'preactivation_samples.npz') as z:
    np.savez_compressed(M/'preactivation_samples.npz',**{k:z[k] for k in z.files if k.startswith('quadratic_') or k=='training_row_id'})
save(M/'reuse_audit.json',dict(status='PASS',source=str(S),all_five_final_checkpoints_coefficient_parity=True,probe='fixed1024 original training sequences; no test inputs',source_files={p.name:sha(p) for p in M.iterdir() if p.suffix in ['.csv','.npz']}))
save(H/'archive_audit.json',dict(status='PASS',result_references=len(records),unique_checkpoints=len({r['sha256'] for r in records}),new_training=0,all_negative_attempts_retained=True))
print('HISTORICAL ABLATIONS ARCHIVED',len(records),'references; mechanism parity PASS')
