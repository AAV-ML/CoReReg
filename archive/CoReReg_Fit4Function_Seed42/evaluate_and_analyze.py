"""Evaluate all35 sealed checkpoints once; retain every result and paired statistic."""
import itertools
from scipy.stats import t as student_t
from src.common import *

def markdown(df):
    def fmt(v):
        if pd.isna(v):return '—'
        return f'{v:.6f}' if isinstance(v,float) else str(v).replace('|','/')
    return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |']+
        ['| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])

def evaluate(cfg):
    seal=read(ROOT/'checkpoint_seal.json');assert seal['cells']==35 and seal['protocol_sha256']==sha(ROOT/'protocol.json')
    assert len(seal['records'])==35
    for r in seal['records']:assert sha(r['checkpoint'])==r['checkpoint_sha256']
    out=ROOT/'evaluation';out.mkdir(exist_ok=True);rows=[];checks=[];eff=[]
    if not (ROOT/'test_access.json').exists():save(ROOT/'test_access.json',dict(time=now(),seal_sha256=sha(ROOT/'checkpoint_seal.json'),all35_sealed=True,historical_exposure_disclosed=True))
    for task in TASKS:
        d=ROOT/'data'/task;frame=pd.read_csv(d/'test_inputs.csv');labels=pd.read_csv(d/'heldout_targets.csv')
        assert np.array_equal(frame.row_id,labels.row_id);y=labels.target.to_numpy(float)
        dest=out/task;dest.mkdir(exist_ok=True);predpath=dest/'predictions.npz'
        done=dest/'complete.json'
        if done.exists():
            verified=read(done);assert sha(predpath)==verified['prediction_sha256'];assert verified['seal_sha256']==sha(ROOT/'checkpoint_seal.json')
            z=dict(np.load(predpath,allow_pickle=False));eff.extend(verified['efficiency'])
        else:
            z=dict(row_id=frame.row_id.to_numpy(),AA=frame.AA.to_numpy(dtype=str),target=y);tasktimes=[]
            for model in MODELS:
                x=tokens(frame,model);lstm=model=='fit4function_lstm'
                for seed in SEEDS:
                    rec=next(r for r in seal['records'] if r['task']==task and r['model']==model and r['seed']==seed)
                    c=torch.load(rec['checkpoint'],map_location='cpu',weights_only=False);m=make(model).cuda();m.load_state_dict(c['state'],strict=True)
                    # Warm-up is inference only, after sealing and test access registration.
                    predict(m,x,np.arange(min(500 if lstm else 256,len(x))),batch=500 if lstm else 256,lstm=lstm and task!='Production')
                    torch.cuda.synchronize();start=time.perf_counter()
                    pred=predict(m,x,batch=500 if lstm else 256,lstm=lstm and task!='Production')
                    torch.cuda.synchronize();seconds=time.perf_counter()-start
                    z[f'{model}_s{seed}']=pred.astype(np.float64)
                    tasktimes.append(dict(task=task,model=model,seed=seed,n_test=len(y),inference_seconds=seconds,samples_per_second=len(y)/seconds,
                        timing_definition='warmed inference including tensor-to-CPU prediction transfer; model load/tokenization excluded; single timing observation'))
                    del m
            np.savez_compressed(predpath,**z)
            pd.DataFrame(z).to_csv(dest/'predictions.csv',index=False)
            eff.extend(tasktimes)
            save(done,dict(seal_sha256=sha(ROOT/'checkpoint_seal.json'),prediction_sha256=sha(predpath),efficiency=tasktimes,time=now()))
        assert np.array_equal(z['row_id'],frame.row_id) and np.array_equal(z['target'],y)
        for model in MODELS:
            for seed in SEEDS:
                p=z[f'{model}_s{seed}'];scores=metrics(y,p)
                rows.append(dict(task=task,model=model,seed=seed,n_test=len(y),parameters=cfg['parameters'][model],**scores))
                checks.append(dict(task=task,model=model,seed=seed,prediction_finite=bool(np.isfinite(p).all()),n_test=len(p)))
        print('EVALUATED',task,flush=True)
    results=pd.DataFrame(rows);assert len(results)==35
    results.to_csv(ROOT/'test_per_seed.csv',index=False)
    pd.DataFrame(eff).to_csv(ROOT/'inference_per_seed.csv',index=False)
    pd.DataFrame(checks).to_csv(ROOT/'prediction_checks.csv',index=False)
    save(ROOT/'evaluation_complete.json',dict(time=now(),cells=35,seal_sha256=sha(ROOT/'checkpoint_seal.json'),test_per_seed_sha256=sha(ROOT/'test_per_seed.csv')))
    return results

def analyze(results,cfg):
    results.to_csv(ROOT/'seed42_results.csv',index=False)
    paired=[]
    for task in TASKS:
        rows=results[results.task==task].set_index('model')
        for model in MODELS[:-1]:
            r=dict(task=task,baseline=model,candidate='am_quadratic',seed=42)
            for metric in METRICS:r[metric+'_improvement']=float(rows.loc[model,metric]-rows.loc['am_quadratic',metric])*(1 if metric in ['RMSE','MAE'] else -1)
            paired.append(r)
    pd.DataFrame(paired).to_csv(ROOT/'paired_seed42.csv',index=False)
    validation=pd.read_csv(ROOT/'validation_per_seed.csv')
    validation.merge(pd.read_csv(ROOT/'inference_per_seed.csv'),on=['task','model','seed']).to_csv(ROOT/'complexity_per_seed.csv',index=False)
    histories=[]
    for job in cfg['plan']:
        h=pd.read_csv(jobdir(job)/'history.csv');h['task']=job['task'];h['model']=job['model'];h['seed']=42;histories.append(h)
    pd.concat(histories,ignore_index=True).to_csv(ROOT/'training_curves.csv',index=False)
    report='# 七表型种子42补充实验\n\n35组已完成；结构、划分及超参数沿用冻结协议。原五种子结果未修改。本批是知晓既有测试结果后追加的种子，不属于原预先确定的五种子确认集。单种子不计算样本标准差、95%置信区间或显著性检验。正改善量表示CoReReg更好；包括负结果。\n\n'+markdown(results)+'\n\n## 同种子配对差值\n\n'+markdown(pd.DataFrame(paired))
    (ROOT/'FINAL_REPORT.md').write_text(report,encoding='utf-8')
    save(ROOT/'analysis_complete.json',dict(cells=35,time=now(),all_results_reported=True,single_seed_no_inferential_statistics=True))
    entry='\n\n## 七表型种子42补充实验完成\n35组全部完成，结果见CoReReg_Fit4Function_Seed42/FINAL_REPORT.md；未修改原五种子结果。\n'
    for name in ['RESEARCH_STATE.md','EXPERIMENTS.md']:
        with (PROJECT/name).open('a',encoding='utf-8') as f:f.write(entry)

if __name__=='__main__':
    setup();cfg=read(ROOT/'protocol.json');check_frozen(cfg);analyze(evaluate(cfg),cfg)
