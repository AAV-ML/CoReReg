"""One GPU job at a time. Resume at the next saved epoch; no test access."""
import argparse,traceback
from src.common import *
from src.model import load_legacy

def import_existing(job,cfg):
    out=jobdir(job);src=Path(job['reuse']);oldcp=src/'best.pt'
    assert sha(oldcp)==cfg['reused_checkpoints'][str(oldcp)]
    c=torch.load(oldcp,map_location='cpu',weights_only=False)
    m=make(job['model']).cuda()
    if job['model']=='fit4function_lstm':m.load_state_dict(c['state'],strict=True)
    else:load_legacy(m,c['state'])
    f,tr,va=development(job['task']);lstm=job['model']=='fit4function_lstm'
    pred=predict(m,tokens(f,job['model']),va,batch=500 if lstm else 256,lstm=lstm)
    old=np.load(src/'validation.npy') if lstm else np.load(src/'validation_predictions.npz')['prediction']
    assert np.max(abs(old-pred))<1e-5
    hist=pd.read_csv(src/'history.csv') if lstm else pd.DataFrame(read(src/'history.json'))
    raw=read(src/('result.json' if lstm else 'validation.json'))
    save(out/'best.pt',dict(state=m.state_dict(),epoch=c['epoch'],job=job,protocol_sha256=sha(ROOT/'protocol.json'),reuse_source=str(oldcp),reuse_source_sha256=sha(oldcp)))
    # Keep actual original resume payload; its own protocol governs continuation, not this wrapper.
    # Never relabel it as a newly trained last checkpoint.
    save(out/'reuse_manifest.json',dict(source=str(src),best_sha256=sha(oldcp),last_path=str(src/'last.pt'),last_sha256=sha(src/'last.pt'),protocol='historical, already completed',training_MSE_missing='training_MSE' not in hist))
    hist.to_csv(out/'history.csv',index=False)
    np.savez_compressed(out/'validation_predictions.npz',row_id=f.row_id.to_numpy()[va],target=f.target.to_numpy()[va],prediction=pred)
    r=dict(task=job['task'],model=job['model'],seed=job['seed'],epoch=c['epoch'],last_epoch=int(hist.epoch.iloc[-1]),parameters=cfg['parameters'][job['model']],reused=True,
        training_seconds=float(raw['elapsed_seconds']),time_note='historical sequential training elapsed; validation/checkpoint IO included; not remeasured',
        source=str(oldcp),checkpoint=str(out/'best.pt'),checkpoint_sha256=sha(out/'best.pt'),protocol_sha256=sha(ROOT/'protocol.json'),
        selection_RMSE=selection(f.target.to_numpy()[va],pred,lstm)['RMSE'],**metrics(f.target.to_numpy()[va],pred))
    save(out/'validation.json',r)
    print('REUSED',job,flush=True)

def fit(job,cfg):
    out=jobdir(job);f,tr,va=development(job['task']);x=tokens(f,job['model'])
    y=f.target.to_numpy(np.float32);yt=torch.tensor(y,device='cuda');lstm=job['model']=='fit4function_lstm'
    production=job['task']=='Production'
    seed_all(job['seed']);m=make(job['model']).cuda()
    assert sum(p.numel() for p in m.parameters())==cfg['parameters'][job['model']]
    opt=torch.optim.Adam(m.parameters(),lr=.001,eps=1e-7) if lstm else m.optimizer()
    sched=None if lstm else torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=8,factor=.5)
    seed_all(job['seed']+1000);rng=np.random.default_rng(job['seed']+1000)
    hist=[];best=float('inf');stale=0;first=1 if lstm else 0;elapsed=0.;ph=sha(ROOT/'protocol.json')
    if (out/'last.pt').exists():
        c=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert c['protocol_sha256']==ph and c['job']==job
        m.load_state_dict(c['state']);opt.load_state_dict(c['optimizer'])
        if sched:sched.load_state_dict(c['scheduler'])
        random.setstate(c['python_rng']);np.random.set_state(c['numpy_rng']);torch.set_rng_state(c['torch_rng']);torch.cuda.set_rng_state_all(c['cuda_rng']);rng.bit_generator.state=c['pcg_rng']
        hist=c['history'];best=c['best'];stale=c['stale'];first=c['epoch']+1;elapsed=c['elapsed']
        print('RESUME epoch',first,'elapsed',elapsed,flush=True)
    if lstm:
        sx=x[tr[:500]].clone();sy=yt[tr[:500]].clone();mask=torch.ones(500,device='cuda')
        for _ in range(2):opt.zero_grad(set_to_none=True);(m(sx)-sy).square().mean().backward()
        torch.cuda.synchronize();opt.zero_grad(set_to_none=True);graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss=(m(sx)-sy).square().mean() if production else ((m(sx)-sy).square()*mask).sum()/mask.sum();loss.backward()
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for epoch in range(first,301):
        if stale>=30:break
        if time.monotonic()-start>cfg['resources']['resumable_chunk_seconds']:
            print('RESUMABLE_CHUNK',job,'next epoch',epoch,flush=True);return 75
        m.train();total=0.;seen=0;epoch_start=time.monotonic()
        if epoch:
            order=rng.permutation(tr) if lstm else np.random.permutation(tr)
            batches=[order[i:i+500] for i in range(0,len(order),500)] if lstm else np.array_split(order,int(np.ceil(len(tr)/256)))
            for ii in batches:
                if lstm:
                    n=len(ii);sx[:n].copy_(x[ii]);sy[:n].copy_(yt[ii]);mask.zero_();mask[:n].fill_(1.)
                    graph.replay();assert torch.isfinite(loss);opt.step()
                else:
                    opt.zero_grad(set_to_none=True);loss=(m(x[ii])-yt[ii,None]).square().mean();assert torch.isfinite(loss)
                    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                total+=float(loss.detach())*len(ii);seen+=len(ii)
        pred=predict(m,x,va,batch=500 if lstm else 256,lstm=lstm)
        score=selection(f.target.to_numpy()[va] if lstm and not production else y[va],pred,lstm and not production)
        if sched and epoch:sched.step(score['RMSE'])
        hist.append(dict(epoch=epoch,trained_rows=seen,training_MSE=total/seen if seen else None,epoch_seconds=time.monotonic()-epoch_start,**score))
        if score['RMSE']<best-1e-5:
            best=score['RMSE'];stale=0;save(out/'best.pt',dict(state=m.state_dict(),epoch=epoch,job=job,protocol_sha256=ph))
        else:stale+=1
        seconds=elapsed+time.monotonic()-start
        save(out/'last.pt',dict(state=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict() if sched else None,
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),pcg_rng=rng.bit_generator.state,
            history=hist,best=best,stale=stale,epoch=epoch,elapsed=seconds,job=job,protocol_sha256=ph))
        pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
        save(ROOT/'live.json',dict(**job,epoch=epoch,stale=stale,best_validation_RMSE=best,elapsed_seconds=seconds,pid=os.getpid(),time=now()))
        if epoch%25==0:print('EPOCH',epoch,'RMSE',round(best,6),'stale',stale,'seconds',round(seconds,1),flush=True)
    c=torch.load(out/'best.pt',map_location='cpu',weights_only=False);m.load_state_dict(c['state'])
    pred=predict(m,x,va,batch=500 if lstm else 256,lstm=lstm)
    selected=None;running=float('inf')
    for r in hist:
        if r['RMSE']<running-1e-5:running=r['RMSE'];selected=r['epoch']
    assert selected==c['epoch']
    np.savez_compressed(out/'validation_predictions.npz',row_id=f.row_id.to_numpy()[va],target=f.target.to_numpy()[va],prediction=pred)
    r=dict(task=job['task'],model=job['model'],seed=job['seed'],epoch=c['epoch'],last_epoch=hist[-1]['epoch'],parameters=cfg['parameters'][job['model']],reused=False,
        training_seconds=elapsed+time.monotonic()-start,time_note='sequential GPU wall time, validation and checkpoint IO included',peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        stop_reason='patience30' if stale>=30 else 'max_epochs300',checkpoint=str(out/'best.pt'),checkpoint_sha256=sha(out/'best.pt'),protocol_sha256=ph,
        selection_RMSE=selection(f.target.to_numpy()[va] if lstm and not production else y[va],pred,lstm and not production)['RMSE'],**metrics(f.target.to_numpy()[va],pred))
    save(out/'validation.json',r);print('COMPLETE',job,'validation',r['RMSE'],flush=True);return 0

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True);args=parser.parse_args()
    setup();cfg=read(ROOT/'protocol.json');check_frozen(cfg);job=cfg['plan'][args.index];out=jobdir(job);out.mkdir(parents=True,exist_ok=True)
    if (out/'validation.json').exists():
        r=read(out/'validation.json');assert sha(r['checkpoint'])==r['checkpoint_sha256'];assert r['protocol_sha256']==sha(ROOT/'protocol.json')
        print('VERIFIED_COMPLETE_SKIP',job,flush=True);return 0
    save(out/'config.json',dict(job=job,protocol_sha256=sha(ROOT/'protocol.json'),training=cfg['training']['LSTM' if job['model']=='fit4function_lstm' else 'TabM'],parameters=cfg['parameters'][job['model']],data_hashes={k:v for k,v in cfg['data'].items() if '/'+job['task']+'/' in k.replace('\\','/')}))
    try:
        if job['reuse']:import_existing(job,cfg);return 0
        return fit(job,cfg)
    except Exception:
        record=dict(time=now(),job=job,traceback=traceback.format_exc())
        with (out/'exceptions.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        raise
if __name__=='__main__':raise SystemExit(main())
