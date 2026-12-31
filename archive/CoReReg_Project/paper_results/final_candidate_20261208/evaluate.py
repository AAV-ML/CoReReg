"""One frozen evaluation pass after all models are sealed; no fitting or tuning."""
from pathlib import Path
import time,gc
import numpy as np
import pandas as pd
import torch,joblib
from src.common import *

def test_frame(task):
    dev,tr,va=development(task)
    if task=='production':
        with np.load(ROOT/'data/production/test.npz') as z:f=pd.DataFrame(dict(row_id=z['row_id'],AA=z['AA'],target=z['target']))
        assert len(f)==30549 and not set(f.row_id)&set(dev.original_id)
    else:
        folder=ROOT/'data'/task
        f=pd.read_csv(folder/'test_inputs.csv').merge(pd.read_csv(folder/'heldout_targets.csv'),on='row_id',how='left',validate='one_to_one',sort=False)
        assert len(f)==read(folder/'metadata.json')['counts']['test'] and not set(f.row_id)&set(dev.row_id)
    assert f.AA.is_unique and f.row_id.is_unique and not set(f.AA)&set(dev.AA) and np.isfinite(f.target).all()
    return f,dev

def benchmark(m,x,neural):
    if neural:
        with torch.inference_mode():
            for _ in range(5):m(x).reshape(len(x),-1).mean(1)
            torch.cuda.synchronize();times=[]
            for _ in range(20):
                start=time.perf_counter();m(x).reshape(len(x),-1).mean(1);torch.cuda.synchronize();times.append(time.perf_counter()-start)
    else:
        for _ in range(5):m.predict(x)
        times=[]
        for _ in range(20):
            start=time.perf_counter();m.predict(x);times.append(time.perf_counter()-start)
    return dict(inference_device='GPU' if neural else 'CPU',batch_n=len(x),warmups=5,repeats=20,median_ms=1000*float(np.median(times)),p25_ms=1000*float(np.quantile(times,.25)),p75_ms=1000*float(np.quantile(times,.75)),sequences_per_second=len(x)/float(np.median(times)))

def main():
    setup();assert read(ROOT/'training_complete.json')['status']=='COMPLETE'
    post=read(ROOT/'POSTPROCESS_PLAN.json');assert all(sha(ROOT/p)==h for p,h in post['code'].items())
    cfg=read(ROOT/'protocol.json');seal=read(ROOT/'checkpoint_seal.json');assert seal['cells']==120 and seal['protocol_sha256']==sha(ROOT/'protocol.json')
    assert all(sha(p)==h for p,h in seal['checkpoints'].items())
    assert all(sha(ROOT/p)==h for p,h in cfg['code'].items())
    assert all(sha(ROOT/p)==h for p,h in cfg['data'].items())
    ep=dict(candidate='am_quadratic',checkpoint_seal_sha256=sha(ROOT/'checkpoint_seal.json'),code_sha256=sha(Path(__file__)),metrics=METRICS,precision='float64 metric arithmetic on preserved targets and saved predictions',partition='historical_reused_test',no_test_selection=True,
        paired='matched-seed candidate against every comparator, plus nine prespecified two-factor contrasts on six TabM variants',errors='signed residual, abs and squared error; quantiles and strata defined from training-target quintiles',inference='512 fixed training inputs;5 warmups20 repeats; synchronous latency includes native head averaging; CPU/GPU separated',cross_seed_ensemble=False)
    if (ROOT/'evaluation_protocol.json').exists():assert read(ROOT/'evaluation_protocol.json')==ep
    else:save(ROOT/'evaluation_protocol.json',ep)
    records=[];cost=[]
    for task in ['production','huang_ly6a','huang_ly6c1']:
        access=ROOT/'evaluation'/task/'test_access.json'
        if not access.exists():save(access,dict(time=now(),historical_partition=True,checkpoint_seal_sha256=sha(ROOT/'checkpoint_seal.json')))
        f,dev=test_frame(task);y=f.target.to_numpy(np.float64);y.setflags(write=False)
        rows=pd.read_csv(ROOT/'validation_per_seed.csv');rows=rows[rows.task==task]
        for r in rows.itertuples():
            out=ROOT/'evaluation'/task/r.model/f's{r.seed}';out.mkdir(parents=True,exist_ok=True)
            if (out/'complete.json').exists():
                done=read(out/'complete.json');assert done['checkpoint_sha256']==sha(r.checkpoint)
                assert all(sha(out/p)==h for p,h in done['outputs'].items());records.append(read(out/'metrics.json'));cost.append(read(out/'complexity.json'));continue
            neural=r.model not in TRADITIONAL
            if neural:
                m=make(r.model).cuda().eval();c=torch.load(r.checkpoint,map_location='cpu',weights_only=False);m.load_state_dict(c['state'],strict=True)
                x=tokens(f,r.model);start=time.perf_counter();pred=predict(m,x,batch=500 if r.model=='fit4function_lstm' else 256);test_seconds=time.perf_counter()-start
                del x;c=None
                latency=benchmark(m,tokens(dev[dev['set']=='train'].iloc[:512],r.model),True)
            else:
                m=joblib.load(r.checkpoint);x=np.eye(20)[encode(f.AA)].reshape(len(f),140);start=time.perf_counter();pred=m.predict(x);test_seconds=time.perf_counter()-start
                del x;latency=benchmark(m,np.eye(20)[encode(dev.loc[dev['set']=='train','AA'].iloc[:512])].reshape(512,140),False)
            score=metrics(y,pred);residual=pred.astype(np.float64)-y
            np.savez_compressed(out/'predictions.npz',row_id=f.row_id.to_numpy(),AA=f.AA.to_numpy(dtype=str),target=y,prediction=pred)
            export=pd.DataFrame(dict(row_id=f.row_id,AA=f.AA,target=y,prediction=pred,residual=residual,absolute_error=abs(residual),squared_error=residual**2));export.to_csv(out/'predictions.csv.gz',index=False,float_format='%.17g')
            reread=pd.read_csv(out/'predictions.csv.gz',float_precision='round_trip');audit=metrics(reread.target.to_numpy(),reread.prediction.to_numpy());assert all(abs(audit[k]-score[k])<1e-10 for k in METRICS)
            result=dict(task=task,model=r.model,seed=int(r.seed),partition='historical_reused_test',n=len(y),**score)
            comp=dict(task=task,model=r.model,seed=int(r.seed),parameters=int(r.parameters) if pd.notna(r.parameters) else None,tree_nodes=int(r.tree_nodes) if hasattr(r,'tree_nodes') and pd.notna(r.tree_nodes) else None,
                training_seconds=float(r.training_seconds) if pd.notna(r.training_seconds) else None,training_time_note=r.time_note,training_reused=bool(r.reused),checkpoint_bytes=Path(r.checkpoint).stat().st_size,test_prediction_seconds=test_seconds,**latency)
            save(out/'metrics.json',result);save(out/'complexity.json',comp)
            save(out/'complete.json',dict(checkpoint_sha256=sha(r.checkpoint),evaluation_protocol_sha256=sha(ROOT/'evaluation_protocol.json'),outputs={n:sha(out/n) for n in ['predictions.npz','predictions.csv.gz','metrics.json','complexity.json']}))
            records.append(result);cost.append(comp);pd.DataFrame(records).to_csv(ROOT/'test_per_seed.csv',index=False);pd.DataFrame(cost).to_csv(ROOT/'complexity_per_seed.csv',index=False)
            print('TEST',task,r.model,r.seed,round(score['RMSE'],6),flush=True);del m;gc.collect();torch.cuda.empty_cache()
        pd.DataFrame(records).to_csv(ROOT/'test_per_seed.csv',index=False);pd.DataFrame(cost).to_csv(ROOT/'complexity_per_seed.csv',index=False)
    assert len(records)==120
    assert all(sha(p)==h for p,h in seal['checkpoints'].items()) and all(sha(ROOT/p)==h for p,h in cfg['code'].items())
    save(ROOT/'evaluation_complete.json',dict(status='COMPLETE',cells=120,checkpoints_unchanged=True,prediction_metric_roundtrip='PASS',cross_seed_ensembling=False,partition='historical_reused_test'))
    print('ALL120 TEST EVALUATIONS COMPLETE',flush=True)
if __name__=='__main__':main()
