"""Evaluate all150 sealed checkpoints once; retain every result and paired statistic."""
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
    seal=read(ROOT/'checkpoint_seal.json');assert seal['cells']==150 and seal['protocol_sha256']==sha(ROOT/'protocol.json')
    assert len(seal['records'])==150
    for r in seal['records']:assert sha(r['checkpoint'])==r['checkpoint_sha256']
    out=ROOT/'evaluation';out.mkdir(exist_ok=True);rows=[];checks=[];eff=[]
    if not (ROOT/'test_access.json').exists():save(ROOT/'test_access.json',dict(time=now(),seal_sha256=sha(ROOT/'checkpoint_seal.json'),all150_sealed=True,historical_exposure_disclosed=True))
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
                    predict(m,x,np.arange(min(500 if lstm else 256,len(x))),batch=500 if lstm else 256,lstm=lstm)
                    torch.cuda.synchronize();start=time.perf_counter()
                    pred=predict(m,x,batch=500 if lstm else 256,lstm=lstm)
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
    results=pd.DataFrame(rows);assert len(results)==150
    results.to_csv(ROOT/'test_per_seed.csv',index=False)
    pd.DataFrame(eff).to_csv(ROOT/'inference_per_seed.csv',index=False)
    pd.DataFrame(checks).to_csv(ROOT/'prediction_checks.csv',index=False)
    save(ROOT/'evaluation_complete.json',dict(time=now(),cells=150,seal_sha256=sha(ROOT/'checkpoint_seal.json'),test_per_seed_sha256=sha(ROOT/'test_per_seed.csv')))
    return results

def holm(p):
    p=np.asarray(p,float);idx=np.argsort(p);v=np.maximum.accumulate(p[idx]*(len(p)-np.arange(len(p))))
    out=np.empty(len(p));out[idx]=np.minimum(v,1.);return out

def analyze(results,cfg):
    stats=ROOT/'statistics';stats.mkdir(exist_ok=True);plot=ROOT/'plot_data';plot.mkdir(exist_ok=True)
    summaries=[]
    for (task,model),g in results.groupby(['task','model'],sort=False):
        assert sorted(g.seed)==SEEDS
        row=dict(task=task,model=model,n_seeds=5,parameters=int(g.parameters.iloc[0]))
        for m in METRICS:row.update({m+'_mean':g[m].mean(),m+'_sample_sd':g[m].std(ddof=1)})
        summaries.append(row)
    summary=pd.DataFrame(summaries);summary.to_csv(ROOT/'test_summary.csv',index=False)
    paired=[];perseed=[];signs=np.array(list(itertools.product([-1.,1.],repeat=5)))
    for task in TASKS:
        final=results.loc[(results.task==task)&(results.model=='am_quadratic')].set_index('seed').loc[SEEDS]
        for base in MODELS[:-1]:
            other=results.loc[(results.task==task)&(results.model==base)].set_index('seed').loc[SEEDS]
            for metric in METRICS:
                d=(other[metric]-final[metric] if metric in ['RMSE','MAE'] else final[metric]-other[metric]).to_numpy()
                mean=float(d.mean());sd=float(d.std(ddof=1));se=sd/np.sqrt(5);ci=student_t.ppf(.975,4)*se
                t=mean/se if se else (0. if mean==0 else np.copysign(np.inf,mean))
                p=float(2*student_t.sf(abs(t),4));null=(signs*d).mean(axis=1)
                exact=float(np.mean(abs(null)>=abs(mean)-1e-14))
                row=dict(task=task,baseline=base,candidate='am_quadratic',metric=metric,n_pairs=5,improvement_mean=mean,
                    improvement_sample_sd=sd,ci95_low=mean-ci,ci95_high=mean+ci,paired_t=t,paired_t_p=p,exact_signflip_p=exact,
                    candidate_wins=int((d>0).sum()),ties=int((d==0).sum()),family='primary24_RMSE' if metric=='RMSE' else 'secondary96',
                    interpretation='positive means candidate better; fixed-split training-seed uncertainty; CI not multiplicity-adjusted')
                paired.append(row)
                for seed,value in zip(SEEDS,d):perseed.append(dict(task=task,baseline=base,seed=seed,metric=metric,improvement=float(value)))
    p=pd.DataFrame(paired)
    for family,indices in p.groupby('family').groups.items():
        p.loc[indices,'paired_t_p_Holm']=holm(p.loc[indices,'paired_t_p'])
        p.loc[indices,'exact_signflip_p_Holm']=holm(p.loc[indices,'exact_signflip_p'])
    p.to_csv(stats/'paired_comparisons.csv',index=False);pd.DataFrame(perseed).to_csv(stats/'paired_per_seed.csv',index=False)
    p.loc[p.metric=='RMSE'].to_csv(stats/'primary_RMSE_comparisons.csv',index=False)
    # Genuine figure source data; never average predictions across seeds into a new model.
    errors=[];ecdf=[];hist=[];samplepaired=[]
    for task in TASKS:
        z=np.load(ROOT/'evaluation'/task/'predictions.npz',allow_pickle=False);y=z['target']
        emax=max(float(abs(z[f'{m}_s{s}']-y).max()) for m in MODELS for s in SEEDS)
        edges=np.linspace(-emax,emax,101)
        for model in MODELS:
            for seed in SEEDS:
                e=z[f'{model}_s{seed}']-y;ab=abs(e)
                errors.append(dict(task=task,model=model,seed=seed,n=len(e),mean_error=float(e.mean()),error_sample_sd=float(e.std(ddof=1)),
                    absolute_error_p50=float(np.quantile(ab,.5)),absolute_error_p90=float(np.quantile(ab,.9)),absolute_error_p95=float(np.quantile(ab,.95)),absolute_error_p99=float(np.quantile(ab,.99)),max_absolute_error=float(ab.max())))
                for q in np.linspace(0,1,101):ecdf.append(dict(task=task,model=model,seed=seed,probability=float(q),absolute_error=float(np.quantile(ab,q))))
                bins,_=np.histogram(e,edges)
                for i,n in enumerate(bins):hist.append(dict(task=task,model=model,seed=seed,left=edges[i],right=edges[i+1],count=int(n)))
        wide={'row_id':z['row_id'],'AA':z['AA'],'target':y}
        for base in MODELS[:-1]:
            d=np.stack([abs(z[f'{base}_s{s}']-y)-abs(z[f'am_quadratic_s{s}']-y) for s in SEEDS])
            wide[base+'_minus_final_MAE_over_seeds']=d.mean(0)
            samplepaired.append(dict(task=task,baseline=base,n=len(y),fraction_samples_with_lower_seed_mean_absolute_error=float((d.mean(0)>0).mean()),
                note='descriptive only; average per-seed errors, not ensemble predictions; samples are not biological replicates'))
        pd.DataFrame(wide).to_csv(plot/f'{task}_paired_sample_errors.csv',index=False)
    pd.DataFrame(errors).to_csv(plot/'error_distribution.csv',index=False);pd.DataFrame(ecdf).to_csv(plot/'absolute_error_quantiles.csv',index=False)
    pd.DataFrame(hist).to_csv(plot/'signed_error_histograms.csv',index=False);pd.DataFrame(samplepaired).to_csv(plot/'sample_error_comparisons.csv',index=False)
    validation=pd.read_csv(ROOT/'validation_per_seed.csv');complexity=validation[['task','model','seed','parameters','reused','epoch','last_epoch','training_seconds','time_note']].merge(pd.read_csv(ROOT/'inference_per_seed.csv'),on=['task','model','seed'])
    complexity.to_csv(ROOT/'complexity_per_seed.csv',index=False)
    comp=[];stability=[];histories=[]
    for (task,model),g in complexity.groupby(['task','model'],sort=False):
        r=dict(task=task,model=model,parameters=int(g.parameters.iloc[0]),n_seeds=5,reused_fits=int(g.reused.sum()))
        for m in ['training_seconds','inference_seconds','epoch','last_epoch']:r.update({m+'_mean':g[m].mean(),m+'_sample_sd':g[m].std(ddof=1)})
        comp.append(r)
    for job in cfg['plan']:
        h=pd.read_csv(jobdir(job)/'history.csv');h.insert(0,'seed',job['seed']);h.insert(0,'model',job['model']);h.insert(0,'task',job['task']);histories.append(h)
        stability.append(dict(task=job['task'],model=job['model'],seed=job['seed'],nonfinite_validation=int((~np.isfinite(h.RMSE)).sum()),
            epochs_recorded=len(h),training_loss_available='training_MSE' in h,training_loss_observations=int(h.training_MSE.notna().sum()) if 'training_MSE' in h else 0,
            historical_missing_loss_not_imputed=True))
    pd.DataFrame(comp).to_csv(ROOT/'complexity_summary.csv',index=False)
    pd.concat(histories,ignore_index=True).to_csv(plot/'all_training_curves.csv',index=False)
    pd.DataFrame(stability).to_csv(ROOT/'training_stability.csv',index=False)
    summary.to_csv(plot/'performance_means_sd.csv',index=False)
    p.to_csv(plot/'paired_effects_CI.csv',index=False)
    # All comparisons presented, including adverse signs and imprecise confidence intervals.
    tables=[]
    for task in TASKS:
        g=summary.loc[summary.task==task].set_index('model').loc[MODELS]
        pretty=pd.DataFrame({'model':MODELS})
        for metric in METRICS:pretty[metric]=[f'{r[metric+"_mean"]:.6f} ± {r[metric+"_sample_sd"]:.6f}' for _,r in g.iterrows()]
        tables.append('## '+task+'\n\n'+markdown(pretty))
    comparisons=p.loc[p.metric=='RMSE',['task','baseline','improvement_mean','ci95_low','ci95_high','candidate_wins','paired_t_p_Holm','exact_signflip_p_Holm']]
    npositive=int((comparisons.improvement_mean>0).sum());nnegative=int((comparisons.improvement_mean<0).sum())
    report=f'''# CoReReg Fit4Function 六表型正式实验报告

150单元全部完成；20个完全同条件历史检查点通过审查后复用，130个新增训练。模型结构、配置、划分及统计计划在训练开始前冻结；测试在全部检查点封存后统一评价。完整记录包括不改善的结果。

最终模型：One-hot 7×20 → AMFusion → 通道自适应二次残差TabM → 单标量预测，766,310参数。原Production全部成果保持原样，Huang历史资料保留但不作为本轮正文主要任务。

任务独立训练，无已训练权重跨任务迁移。五项功能任务复用历史B族划分；Production2按同一SHA256规则固定。标签为作者公开log2富集值，逐任务去除非有限标签，不再次变换。六任务同源且共享序列，不能视为六个独立外部研究。五项测试集有历史使用；Production2属于已公开且预先检查过的数据上的新固定划分，不称为前瞻盲测。

{chr(10).join(tables)}

## 预注册配对RMSE比较

正改善=对照RMSE−最终RMSE。24项比较中均值改善为正{npositive}项、负{nnegative}项，其余为零。不得由改善项推断全部表型均有优势。

{markdown(comparisons)}

五个种子共用一个数据划分。95% t置信区间基于五个配对种子差值（df=4），假设差值独立且近似正态；刻画固定数据下优化随机性，不能解释为跨文库或生物学群体置信度。区间未校正多重比较。配对t与穷举32种符号翻转检验均为双侧；后者需零假设下独立对称符号可交换。主RMSE24项及其余指标96项分别做Holm校正。n=5时双侧精确符号翻转p最小0.0625，不能据此宣称0.05水平的统计显著优势。所有检验及每个种子差值均已输出，不只报告有利p值。

LSTM是原文140/20结构移植、历史hard-sigmoid门和项目验证早停；不是原作者原检查点或官方发表得分的复现。沿用功能任务LSTM float64验证指标；TabM系列保留历史float32选点，所有正式报告指标统一从float64标签/保存预测计算。不同家族优化配置沿用各自既定设置，未为本轮重新调参。

训练耗时来自各拟合日志（含验证与检查点IO）；复用项保留历史测量，不能当作当前会话实测时间。推理时间为热身后单次测量，含结果转CPU，不含模型加载和编码；不是严格重复硬件性能基准。参数/耗时逐种子及汇总见complexity_per_seed.csv、complexity_summary.csv。历史LSTM未保存训练MSE，曲线留缺，不补造。

数据清单data_manifest.csv；主表test_per_seed.csv/test_summary.csv；配置protocol.json；完整配对statistics/；预测evaluation/；绘图源数据plot_data/；状态及异常queue_status.json、各worker.log/exceptions.jsonl。大模型权重位于runs/<task>/<model>/s<seed>/best.pt，新增训练另有last.pt；复用项记录原last.pt路径与哈希。
'''
    (ROOT/'FINAL_REPORT.md').write_text(report,encoding='utf-8')
    save(ROOT/'analysis_complete.json',dict(time=now(),test_cells=150,metric_cells=750,paired_comparisons=120,primary_comparisons=24,all_results_reported=True))
    files={str(q.relative_to(ROOT)):sha(q) for q in ROOT.rglob('*') if q.is_file() and q.suffix in ['.csv','.json','.md','.py','.npz'] and q.name not in ['DELIVERY_MANIFEST.json','queue_status.json','live.json','worker_pid.json']}
    save(ROOT/'DELIVERY_MANIFEST.json',dict(time=now(),files=files,checkpoint_seal_sha256=sha(ROOT/'checkpoint_seal.json')))
    # Append completion rather than silently replacing historical scope/results.
    entry='\n\n## Fit4Function 六表型正式实验完成\n150单元（20复用/130新增）已完成并封存；所有测试及统计见CoReReg_Fit4Function_Final/FINAL_REPORT.md。保留所有负面结果，原Production/Huang未修改。\n'
    for name in ['RESEARCH_STATE.md','EXPERIMENTS.md','PAPER_NOTES.md']:
        with (PROJECT/name).open('a',encoding='utf-8') as f:f.write(entry)

def main():
    setup();cfg=read(ROOT/'protocol.json');check_frozen(cfg);results=evaluate(cfg);analyze(results,cfg)
    print('ALL150 EVALUATED AND ANALYZED',flush=True)
if __name__=='__main__':main()
