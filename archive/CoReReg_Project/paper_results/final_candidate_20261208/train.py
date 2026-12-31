from pathlib import Path
import time,random,shutil
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from src.common import *
from src.model import load_legacy
from register import register

def fitted_time(out,result):
    for key in ['elapsed_seconds','train_s','seconds']:
        if key in result:return float(result[key]),'recorded historical wall time'
    cp=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
    if 'elapsed' in cp:return float(cp['elapsed']),'recorded last-checkpoint wall time'
    if 'resume' in cp:return float(cp['resume']['elapsed_seconds']),'recorded historical resume wall time'
    return None,'not recorded; not fabricated'

def import_existing(job,cfg):
    out=ROOT/'runs'/job['task']/job['model']/f"s{job['seed']}";out.mkdir(parents=True,exist_ok=True)
    if (out/'validation.json').exists():return read(out/'validation.json')
    src=Path(job['reuse']);cp=src/'best.pt';assert sha(cp)==cfg['reused_checkpoints'][str(cp)]
    payload=torch.load(cp,map_location='cpu',weights_only=False);m=make(job['model']).cuda()
    if job['model'] in TABM:load_legacy(m,payload['state'])
    else:m.load_state_dict(payload['state'],strict=True)
    f,tr,va=development(job['task']);x=tokens(f,job['model']);pred=predict(m,x,va,batch=500 if job['model']=='fit4function_lstm' else 256)
    if (src/'validation_mean.npy').exists():old=np.load(src/'validation_mean.npy')
    elif (src/'validation.npy').exists():old=np.load(src/'validation.npy')
    else:
        with np.load(src/'validation_predictions.npz') as z:old=z['prediction'].copy()
    assert np.max(abs(old-pred))<1e-5,(job,float(np.max(abs(old-pred))))
    hist=pd.read_csv(src/'history.csv') if (src/'history.csv').exists() else pd.DataFrame(read(src/'history.json'))
    ep=payload.get('epoch',payload.get('run',{}).get('epoch'));best=float('inf');selected=None
    for r in hist.to_dict('records'):
        if r['RMSE']<best-1e-5:best=r['RMSE'];selected=int(r['epoch'])
    assert ep==selected
    raw=read(src/('result.json' if (src/'result.json').exists() else 'validation.json'));elapsed,note=fitted_time(src,raw)
    save(out/'best.pt',dict(state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()},epoch=ep,job=job,protocol_sha256=sha(ROOT/'protocol.json'),reused_source=str(cp),source_sha256=sha(cp)))
    hist.to_csv(out/'history.csv',index=False)
    np.savez_compressed(out/'validation_predictions.npz',row_id=va,target=f.target.to_numpy(np.float64)[va],prediction=pred)
    r=dict(task=job['task'],model=job['model'],seed=job['seed'],epoch=ep,last_epoch=int(hist.epoch.iloc[-1]),parameters=cfg['parameters'][job['model']],reused=True,source=str(cp),last_source=str(src/'last.pt'),training_seconds=elapsed,time_note=note,checkpoint=str(out/'best.pt'),checkpoint_sha256=sha(out/'best.pt'),validation_replay_max_abs_error=float(abs(old-pred).max()),**metrics(f.target.to_numpy()[va],pred))
    save(out/'validation.json',r);print('REUSE',job['task'],job['model'],job['seed'],flush=True);return r

def fit_neural(job,cfg):
    out=ROOT/'runs'/job['task']/job['model']/f"s{job['seed']}";out.mkdir(parents=True,exist_ok=True)
    if (out/'validation.json').exists():return read(out/'validation.json')
    f,tr,va=development(job['task']);x=tokens(f,job['model']);y=f.target.to_numpy(np.float32);yt=torch.tensor(y,device='cuda')
    seed_all(job['seed']);m=make(job['model']).cuda();lstm=job['model']=='fit4function_lstm'
    opt=m.optimizer() if job['model'] in TABM else torch.optim.Adam(m.parameters(),lr=.001,eps=1e-7) if lstm else torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0003)
    sched=None if lstm else torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=8,factor=.5)
    seed_all(job['seed']+1000);rng=np.random.default_rng(job['seed']+1000);history=[];best=float('inf');stale=0;first=1 if lstm else 0;elapsed=0.
    ph=sha(ROOT/'protocol.json')
    if (out/'last.pt').exists():
        c=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert c['protocol_sha256']==ph and c['job']==job
        m.load_state_dict(c['state']);opt.load_state_dict(c['optimizer'])
        if sched:sched.load_state_dict(c['scheduler'])
        random.setstate(c['python_rng']);np.random.set_state(c['numpy_rng']);torch.set_rng_state(c['torch_rng']);torch.cuda.set_rng_state_all(c['cuda_rng']);rng.bit_generator.state=c['pcg_rng']
        history=c['history'];best=c['best'];stale=c['stale'];first=c['epoch']+1;elapsed=c['elapsed']
    if lstm:
        sx=x[tr[:500]].clone();sy=yt[tr[:500]].clone()
        for _ in range(2):opt.zero_grad(set_to_none=True);(m(sx)-sy).square().mean().backward()
        torch.cuda.synchronize();opt.zero_grad(set_to_none=True);graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):loss=(m(sx)-sy).square().mean();loss.backward()
    start=time.monotonic()
    for epoch in range(first,301):
        if stale>=30:break
        if time.monotonic()-start>1800:return None
        m.train();total=0.;seen=0
        if epoch:
            batches=rng.permutation(tr).reshape(-1,500) if lstm else np.array_split(np.random.permutation(tr),int(np.ceil(len(tr)/256)))
            for ii in batches:
                if lstm:sx.copy_(x[ii]);sy.copy_(yt[ii]);graph.replay();opt.step()
                else:
                    opt.zero_grad(set_to_none=True);p=m(x[ii]).reshape(len(ii),-1);loss=(p-yt[ii,None]).square().mean();assert torch.isfinite(loss)
                    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                total+=float(loss.detach())*len(ii);seen+=len(ii)
        pred=predict(m,x,va,batch=500 if lstm else 256);score=selection_metrics(y[va],pred)
        if epoch and sched:sched.step(score['RMSE'])
        history.append(dict(epoch=epoch,training_MSE=total/max(seen,1),**score))
        if score['RMSE']<best-1e-5:
            best=score['RMSE'];stale=0;save(out/'best.pt',dict(state=m.state_dict(),epoch=epoch,job=job,protocol_sha256=ph))
        else:stale+=1
        seconds=elapsed+time.monotonic()-start
        save(out/'last.pt',dict(state=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict() if sched else None,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),pcg_rng=rng.bit_generator.state,history=history,best=best,stale=stale,epoch=epoch,elapsed=seconds,job=job,protocol_sha256=ph))
        save(ROOT/'live.json',dict(**job,epoch=epoch,best_RMSE=best,elapsed=seconds,status='training'))
        if epoch%25==0:print('EPOCH',job['task'],job['model'],job['seed'],epoch,round(best,6),flush=True)
    cp=torch.load(out/'best.pt',map_location='cpu',weights_only=False);m.load_state_dict(cp['state']);pred=predict(m,x,va,batch=500 if lstm else 256)
    pd.DataFrame(history).to_csv(out/'history.csv',index=False);np.savez_compressed(out/'validation_predictions.npz',row_id=va,target=f.target.to_numpy(np.float64)[va],prediction=pred)
    r=dict(task=job['task'],model=job['model'],seed=job['seed'],epoch=cp['epoch'],last_epoch=history[-1]['epoch'],parameters=sum(p.numel() for p in m.parameters()),reused=False,training_seconds=elapsed+time.monotonic()-start,time_note='recorded sequential local wall time including validation and checkpoint IO',checkpoint=str(out/'best.pt'),checkpoint_sha256=sha(out/'best.pt'),**metrics(f.target.to_numpy()[va],pred))
    save(out/'validation.json',r);print('DONE',job['task'],job['model'],job['seed'],round(r['RMSE'],6),flush=True);return r

def fit_traditional(job,cfg):
    name=job['model'];out=ROOT/'runs'/job['task']/name/f"s{job['seed']}";out.mkdir(parents=True,exist_ok=True)
    if (out/'validation.json').exists():return read(out/'validation.json')
    if name=='ridge' and job['seed']!=17:
        first=ROOT/'runs/production/ridge/s17';r=read(first/'validation.json');shutil.copy2(first/'estimator.joblib',out/'estimator.joblib');shutil.copy2(first/'validation_predictions.npz',out/'validation_predictions.npz')
        r.update(seed=job['seed'],checkpoint=str(out/'estimator.joblib'),reused=True,deterministic_reference=True,source_seed=17,training_seconds=None,time_note='Deterministic fit reused; not another stochastic training run');save(out/'validation.json',r);return r
    f,tr,va=development(job['task']);x=np.eye(20,dtype=np.float64)[encode(f.AA)].reshape(len(f),140);y=f.target.to_numpy(np.float64)
    params=cfg['baselines'][name].copy();params.pop('deterministic_fit_once',None)
    if name!='ridge':params['random_state']=job['seed']
    m={'ridge':Ridge,'random_forest':RandomForestRegressor,'hist_gradient_boosting':HistGradientBoostingRegressor}[name](**params)
    start=time.perf_counter();m.fit(x[tr],y[tr]);seconds=time.perf_counter()-start;pred=m.predict(x[va]);joblib.dump(m,out/'estimator.joblib',compress=3)
    np.savez_compressed(out/'validation_predictions.npz',row_id=va,target=y[va],prediction=pred)
    nodes=int(sum(t.tree_.node_count for t in m.estimators_)) if name=='random_forest' else int(sum(len(t.nodes) for stage in m._predictors for t in stage)) if name=='hist_gradient_boosting' else None
    r=dict(task=job['task'],model=name,seed=job['seed'],epoch=None,last_epoch=None,parameters=141 if name=='ridge' else None,tree_nodes=nodes,reused=False,deterministic_reference=False,training_seconds=seconds,time_note='sequential CPU estimator.fit wall time; validation/checkpoint IO excluded',checkpoint=str(out/'estimator.joblib'),checkpoint_sha256=sha(out/'estimator.joblib'),**metrics(y[va],pred))
    save(out/'validation.json',r);print('DONE',job['task'],name,job['seed'],round(r['RMSE'],6),flush=True);return r

def main():
    setup()
    with Lock():
        cfg=register();records=[]
        # Replay all reusable fits before starting any missing training.
        order=sorted(cfg['plan'],key=lambda j:j['reuse'] is None)
        for job in order:
            print('START',job['task'],job['model'],job['seed'],flush=True)
            if job['reuse']:r=import_existing(job,cfg)
            elif job['model'] in TRADITIONAL:r=fit_traditional(job,cfg)
            else:
                r=None
                while r is None:r=fit_neural(job,cfg)
            assert sha(r['checkpoint'])==r['checkpoint_sha256'];records.append(r)
            pd.DataFrame(records).to_csv(ROOT/'validation_per_seed.csv',index=False);save(ROOT/'progress.json',dict(completed=len(records),total=len(order),last=job))
        assert len(records)==120
        assert all(sha(ROOT/p)==h for p,h in cfg['code'].items()) and all(sha(ROOT/p)==h for p,h in cfg['data'].items())
        assert all(sha(p)==h for p,h in cfg['reused_checkpoints'].items())
        save(ROOT/'checkpoint_seal.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),time=now(),checkpoints={r['checkpoint']:r['checkpoint_sha256'] for r in records},cells=120,selection='validation only',test_metrics_computed=False))
        save(ROOT/'training_complete.json',dict(status='COMPLETE',cells=120,historical_reuse=31,deterministic_ridge_references=4,new_fits=85,test_labels_evaluated=False))
        print('ALL120 TRAINING CELLS COMPLETE AND SEALED',flush=True)
if __name__=='__main__':main()
