from pathlib import Path
import json
import pandas as pd
from src.common import *
W=ROOT;P=W.parents[1]
def register():
    assert read(W/'initialization_audit.json')['status']=='PASS'
    stage1=pd.read_csv(P/'experiments/paper_stage1_factorial8_20261203/validation_per_seed.csv')
    stage2=pd.read_csv(P/'experiments/paper_stage2_mechanism_20261208/per_seed.csv');reuse={}
    for name,row in [('tabm',1),('quadratic',4)]:
        for r in stage1[stage1.row==row].itertuples():reuse['production',name,int(r.seed)]=r.source
    for name,kind in [('am_tabm','original'),('am_residual','residual'),('am_quadratic','quadratic')]:
        for r in stage2[stage2.kind==kind].itertuples():reuse['production',name,int(r.seed)]=r.source
    for task in ['huang_ly6a','huang_ly6c1']:
        for s in SEEDS[:3]:reuse[task,'tabm',s]=str(P/f'experiments/canonical20_20261126/runs/{task}/000/s{s}')
    reuse['production','fit4function_lstm',17]=str(P/'experiments/full_fusion_benchmark_s17_20261111/production/lstm/s17')
    for s in [43,44,45]:reuse['production','fit4function_lstm',s]=str(P/f'experiments/data_new_fit4function_lstm/s{s}')
    plan=[dict(task=t,model=m,seed=s,reuse=reuse.get((t,m,s))) for t in ['production','huang_ly6a','huang_ly6c1'] for m in (TABM+NEURAL+TRADITIONAL if t=='production' else TABM) for s in SEEDS]
    params={m:sum(p.numel() for p in make(m).parameters()) for m in TABM+NEURAL}
    cfg=dict(date='2026-12-08',candidate='am_quadratic',plan=plan,seeds=SEEDS,parameters=params,
      architecture='One-hot 7x20 -> unchanged AMFusion -> channel-adaptive quadratic-residual TabM -> native32 mean regression; no spectrum.',
      training=dict(epochs=300,patience=30,min_delta=1e-5,batch=256,core_lr=.002,module_lr=.001,weight_decay=.0003,clip=1.,scheduler='ReduceLROnPlateau patience8 factor0.5',epoch0=True,training_seed_offset=1000,loss='per-native-head MSE',label='identity, no new scaling',selection='historical float32 validation RMSE'),
      baselines=dict(mlp='140-512-512-512-1, ReLU dropout0.1; AdamW0.002, remaining core training rules',cnn='Conv20->128->128 kernel3 pad1, flatten896->256->1, ReLU dropout0.1; same core training rules',
       fit4function_lstm='author architecture with historical hard-sigmoid gates140/20, Adam0.001 epsilon1e-7 batch500; PCG64 seed+1000, no scheduler/clip, max300 patience30 min_delta1e-5, no epoch0. Author architecture reproduction with project validation stopping; not original publication protocol.',
       ridge=dict(alpha=1.,fit_intercept=True,solver='cholesky',deterministic_fit_once=True),random_forest=dict(n_estimators=300,min_samples_leaf=2,max_features=1.,n_jobs=4),hist_gradient_boosting=dict(max_iter=300,learning_rate=.05,max_leaf_nodes=31,l2_regularization=.01,early_stopping=False)),
      comparison='All120 result cells reported. Ridge fitted once and predictions referenced for five nominal seeds; zero SD is deterministic, not five stochastic fits. No cross-seed ensemble.',
      generalization='Each Huang task retrained from scratch on archived24000/5000 split; no Production transfer weights. Same Huang study and historical reused tests, not zero-shot or new blind testing.',
      test_policy='No test metrics until all120 checkpoints/estimators sealed. Production30549 historical test; label arrays not parsed during registration/training. No tuning after test.',
      evaluation='float64 metrics from per-sample exported targets/predictions; checkpoint selection retains original float32 arithmetic. Five metrics and sample SD; paired deltas, no unsupported significance claims.',
      resources='One local GPU, four CPU threads; sequential fits; per-epoch resume checkpoints, 1800s resumable chunks. No paid compute.',
      environment=environment(),data={str(p.relative_to(W)):sha(p) for p in sorted((W/'data').rglob('*')) if p.is_file()},
      code={str(p.relative_to(W)):sha(p) for p in [W/'register.py',W/'train.py',*sorted((W/'src').glob('*.py'))]},
      reused_checkpoints={str(Path(v)/'best.pt'):sha(Path(v)/'best.pt') for v in reuse.values()},
      initialization_audit_sha256=sha(W/'initialization_audit.json'))
    cfg=json.loads(json.dumps(cfg))
    if (W/'protocol.json').exists():assert read(W/'protocol.json')==cfg
    else:
        save(W/'protocol.json',cfg);save(W/'registered_at.json',dict(time=now(),test_metrics_computed=False,fits_started=0))
        save(W/'FINAL_MODEL_CONFIG.json',dict(model=cfg['architecture'],parameters=params['am_quadratic'],alphabet=ALPHABET,length=7,channels=20,width=512,blocks=3,members=32,dropout=.1,quadratic='blocks2/3: ReLU(z)+a_channel*ReLU(z)^2; zero initial coefficients; skip connections',training=cfg['training'],seeds=SEEDS,protocol_sha256=sha(W/'protocol.json')))
    return cfg
