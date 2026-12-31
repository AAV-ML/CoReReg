"""All planned test comparisons and error summaries; no model fitting."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from src.common import *

LABELS={'tabm':'TabM','residual':'残差TabM','quadratic':'二次残差TabM','am_tabm':'AMFusion＋TabM','am_residual':'AMFusion＋残差TabM','am_quadratic':'AMFusion＋二次残差TabM（最终候选）','ridge':'Ridge','random_forest':'随机森林','hist_gradient_boosting':'HistGradientBoosting','mlp':'MLP','cnn':'CNN','fit4function_lstm':'Fit4Function两层LSTM架构复现'}
CONTRASTS=[('residual','tabm'),('quadratic','residual'),('quadratic','tabm'),('am_residual','am_tabm'),('am_quadratic','am_residual'),('am_quadratic','am_tabm'),('am_tabm','tabm'),('am_residual','residual'),('am_quadratic','quadratic')]
def summaries(d,keys,columns):
    rows=[]
    for key,g in d.groupby(keys,sort=False):
        key=key if isinstance(key,tuple) else (key,);r=dict(zip(keys,key));r['n']=len(g)
        for c in columns:r[c+'_mean']=float(g[c].mean());r[c+'_sd']=float(g[c].std(ddof=1));r[c+'_n']=int(g[c].notna().sum())
        rows.append(r)
    return pd.DataFrame(rows)
def fmt(mean,sd):return f'{mean:.6f} ± {sd:.6f}' if pd.notna(sd) else f'{mean:.6f} ± —' if pd.notna(mean) else '—'
def table(d,title):
    lines=['# '+title,'','均值 ± 样本标准差（ddof=1）；五个训练种子共享同一划分。Ridge为一次确定性拟合的引用，不能作为五次随机重复。所有测试均为历史复用划分。','',
      '|任务|方法|n|RMSE|MAE|R²|Pearson|Spearman|','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in d.to_dict('records'):lines.append('|'+ '|'.join([r['task'],LABELS[r['model']],str(r['n'])]+[fmt(r[c+'_mean'],r[c+'_sd']) for c in METRICS])+'|')
    return '\n'.join(lines)+'\n'
def main():
    assert read(ROOT/'evaluation_complete.json')['status']=='COMPLETE'
    protocol=dict(candidate='am_quadratic',contrasts=CONTRASTS,metric_gain='comparator-candidate for RMSE/MAE, candidate-comparator for other metrics',strata='training-target quintiles, outer bounds +/-infinity',ecdf='401 points from0 to largest observed absolute error, all models/seeds, no clipping',hypothesis_tests='none',code_sha256=sha(Path(__file__)))
    if (ROOT/'analysis_protocol.json').exists():assert read(ROOT/'analysis_protocol.json')==protocol
    else:save(ROOT/'analysis_protocol.json',protocol)
    d=pd.read_csv(ROOT/'test_per_seed.csv');assert len(d)==120 and not d.duplicated(['task','model','seed']).any()
    summary=summaries(d,['task','model'],METRICS);summary.to_csv(ROOT/'test_summary.csv',index=False)
    (ROOT/'MAIN_RESULTS.md').write_text(table(summary[summary.task=='production'],'Production正式主结果表'),encoding='utf-8')
    (ROOT/'GENERALIZATION_RESULTS.md').write_text(table(summary[summary.task!='production'],'Huang跨任务重训评价表')+'\n这些任务使用归档项目划分，并非作者原论文测试划分；不与原论文不同样本上的相关系数直接排名。每个任务从头训练，不属于零样本迁移。Ly6a/Ly6c1来自同一研究，不计作两项独立研究。\n',encoding='utf-8')
    pairs=[];distributions=[];strata=[];cdfs=[];checks=[];row_checks=[]
    for task,g in d.groupby('task',sort=False):
        predictions={};y=ids=aa=None
        for r in g.itertuples():
            with np.load(ROOT/f'evaluation/{task}/{r.model}/s{r.seed}/predictions.npz') as z:
                if y is None:y=z['target'].copy();ids=z['row_id'].copy();aa=z['AA'].copy()
                assert np.array_equal(y,z['target']) and np.array_equal(ids,z['row_id']) and np.array_equal(aa,z['AA'])
                pred=z['prediction'].astype(np.float64)
            sc=metrics(y,pred);assert all(abs(sc[c]-getattr(r,c))<1e-10 for c in METRICS)
            predictions[r.model,int(r.seed)]=pred;checks.append(dict(task=task,model=r.model,seed=int(r.seed),pass_metric_recomputation=True))
        dev,tr,va=development(task);bounds=np.concatenate(([-np.inf],np.quantile(dev.target.to_numpy()[tr],[.2,.4,.6,.8]),[np.inf]))
        assert np.all(np.diff(bounds)>0);bands=np.searchsorted(bounds[1:-1],y,side='right')
        save(ROOT/f'evaluation/{task}/error_strata_protocol.json',dict(training_quantiles=[.2,.4,.6,.8],internal_bounds=bounds[1:-1].tolist(),outer_bounds=['-infinity','+infinity'],definition='training labels only'))
        largest=max(float(abs(p-y).max()) for p in predictions.values());grid=np.linspace(0,largest,401)
        for (model,seed),pred in predictions.items():
            err=pred-y;ab=np.abs(err);record=dict(task=task,model=model,seed=seed,n=len(y),bias=float(err.mean()),residual_sd=float(err.std(ddof=1)),max_absolute_error=float(ab.max()))
            for q in [.01,.05,.25,.5,.75,.95,.99]:record[f'residual_q{int(q*100):02d}']=float(np.quantile(err,q))
            for q in [.5,.9,.95,.99]:record[f'absolute_q{int(q*100):02d}']=float(np.quantile(ab,q))
            distributions.append(record);ecdf=np.searchsorted(np.sort(ab),grid,side='right')/len(ab)
            cdfs.extend(dict(task=task,model=model,seed=seed,absolute_error=float(v),fraction=float(c)) for v,c in zip(grid,ecdf))
            for b in range(5):
                mask=bands==b;strata.append(dict(task=task,model=model,seed=seed,training_target_quintile=b+1,n=int(mask.sum()),bias=float(err[mask].mean()),**metrics(y[mask],pred[mask])))
        methods=list(g.model.unique());all_comparisons=[('primary_candidate','am_quadratic',m) for m in methods if m!='am_quadratic']+[('tabm_factorial',a,b) for a,b in CONTRASTS]
        indexed=g.set_index(['model','seed'])
        for scope,candidate,comparator in all_comparisons:
            for seed in SEEDS:
                ca=indexed.loc[candidate,seed];co=indexed.loc[comparator,seed];pc=predictions[candidate,seed];pr=predictions[comparator,seed]
                gain_abs=abs(pr-y)-abs(pc-y);gain_squared=(pr-y)**2-(pc-y)**2
                row=dict(task=task,scope=scope,candidate=candidate,comparator=comparator,seed=seed,n_samples=len(y),mean_absolute_error_gain=float(gain_abs.mean()),mean_squared_error_gain=float(gain_squared.mean()),fraction_samples_lower_absolute_error=float((gain_abs>0).mean()))
                for metric in METRICS:row[metric+'_gain']=float(co[metric]-ca[metric] if metric in ['RMSE','MAE'] else ca[metric]-co[metric])
                pairs.append(row)
                if scope=='primary_candidate':
                    out=ROOT/f'paired_samples/{task}/{comparator}_s{seed}.npz';out.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(out,row_id=ids,absolute_error_gain=gain_abs,squared_error_gain=gain_squared)
        row_checks.append(dict(task=task,n=len(y),same_order_all_models=True,model_seed_cells=len(predictions)))
        print('ERROR ANALYSIS',task,flush=True)
    pd.DataFrame(distributions).to_csv(ROOT/'error_distribution_per_seed.csv',index=False);pd.DataFrame(strata).to_csv(ROOT/'error_by_training_label_quintile.csv',index=False);pd.DataFrame(cdfs).to_csv(ROOT/'error_ecdf.csv',index=False)
    pair=pd.DataFrame(pairs);pair.to_csv(ROOT/'paired_per_seed.csv',index=False);ps=summaries(pair,['task','scope','candidate','comparator'],[c+'_gain' for c in METRICS])
    for index,r in ps.iterrows():
        subset=pair[(pair.task==r.task)&(pair.scope==r.scope)&(pair.candidate==r.candidate)&(pair.comparator==r.comparator)]
        for c in METRICS:ps.loc[index,c+'_wins']=int((subset[c+'_gain']>0).sum())
    ps.to_csv(ROOT/'paired_summary.csv',index=False)
    lines=['# 全部配对结果','','正值表示候选改善；比较相同训练种子和相同测试样本，不作显著性宣称。','', '|任务|范围|候选|对照|RMSE改善均值±SD|改善种子数|MAE改善均值±SD|','|---|---|---|---|---:|---:|---:|']
    for r in ps.itertuples():lines.append(f'|{r.task}|{r.scope}|{LABELS[r.candidate]}|{LABELS[r.comparator]}|{fmt(r.RMSE_gain_mean,r.RMSE_gain_sd)}|{int(r.RMSE_wins)}/{r.n}|{fmt(r.MAE_gain_mean,r.MAE_gain_sd)}|')
    (ROOT/'PAIRED_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    costs=pd.read_csv(ROOT/'complexity_per_seed.csv');cs=summaries(costs,['task','model'],['parameters','tree_nodes','training_seconds','median_ms','sequences_per_second','checkpoint_bytes']);cs.to_csv(ROOT/'complexity_summary.csv',index=False)
    lines=['# 复杂度与时间','','训练时间：神经网络含验证与检查点写入；传统算法为fit调用时间。历史时间保留原记录，不能据不同批次/硬件负载给出严格训练加速比。推理在本批训练结束后统一测量，固定512条训练输入，5次预热、20次重复，先取每个模型种子中位数，再汇总种子均值±样本SD。CPU/GPU分开解释。树节点数不是可训练神经参数数。','',
       '|任务|方法|参数/系数|树节点|实测训练时间n|训练秒均值±SD|设备|512条推理毫秒均值±SD|','|---|---|---:|---:|---:|---:|---|---:|']
    for r in cs.itertuples():lines.append(f'|{r.task}|{LABELS[r.model]}|{int(r.parameters_mean) if pd.notna(r.parameters_mean) else "—"}|{round(r.tree_nodes_mean,1) if pd.notna(r.tree_nodes_mean) else "—"}|{r.training_seconds_n}|{fmt(r.training_seconds_mean,r.training_seconds_sd)}|{"CPU" if r.model in TRADITIONAL else "GPU"}|{fmt(r.median_ms_mean,r.median_ms_sd)}|')
    (ROOT/'COMPLEXITY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    val=pd.read_csv(ROOT/'validation_per_seed.csv');stability=[];histories=[]
    for r in val.itertuples():
        file=ROOT/f'runs/{r.task}/{r.model}/s{r.seed}/history.csv'
        if not file.exists():continue
        h=pd.read_csv(file);h['task']=r.task;h['model']=r.model;h['seed']=r.seed;histories.append(h)
        loss=next((c for c in ['training_MSE','loss'] if c in h),None)
        stability.append(dict(task=r.task,model=r.model,seed=int(r.seed),best_epoch=int(r.epoch),last_epoch=int(r.last_epoch),finite_validation=bool(np.isfinite(h[METRICS]).all().all()),training_loss_recorded=bool(loss),finite_training_loss=bool(np.isfinite(h.loc[h.epoch>0,loss]).all()) if loss else None,selected_validation_RMSE=float(h.loc[h.epoch==r.epoch,'RMSE'].iloc[0]),minimum_recorded_validation_RMSE=float(h.RMSE.min()),last_minus_min_RMSE=float(h.RMSE.iloc[-1]-h.RMSE.min()),training_reused=bool(r.reused)))
    pd.DataFrame(stability).to_csv(ROOT/'training_stability.csv',index=False);pd.concat(histories,ignore_index=True).to_csv(ROOT/'all_training_histories.csv',index=False)
    save(ROOT/'analysis_audit.json',dict(status='PASS',metric_checks=checks,alignment_checks=row_checks,all120_cells_reported=True,statistical_significance_claims=False,test_guided_model_changes=False))
    save(ROOT/'analysis_complete.json',dict(status='COMPLETE_PENDING_FIGURES_AND_REVIEW',cells=120,paired_rows=len(pair),paired_sample_files=len(list((ROOT/'paired_samples').rglob('*.npz')))))
    print('ALL TABLES AND PAIRED ANALYSES COMPLETE',flush=True)
if __name__=='__main__':main()
