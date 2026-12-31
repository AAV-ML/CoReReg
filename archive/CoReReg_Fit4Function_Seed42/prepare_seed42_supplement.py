"""Freeze a user-requested seed42 supplement without altering previous results."""
from pathlib import Path
import json,shutil,hashlib,datetime,ast
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
S=P/'CoReReg_Fit4Function_Final'
H=P/'CoReReg_Project/paper_results/final_candidate_20261208'
W=P/'CoReReg_Fit4Function_Seed42'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
assert not W.exists(),'Do not overwrite a registered supplement'
cfg=read(S/'protocol.json')
for k,v in cfg['code'].items():assert sha(S/k)==v,k
for k,v in cfg['data'].items():assert sha(S/k)==v,k
W.mkdir();shutil.copytree(S/'src',W/'src',ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree(S/'data',W/'data')
cfg['tasks']=['Production']+cfg['tasks'];cfg['seeds']=[42]
cfg['plan']=[dict(task=t,model=m,seed=42,reuse=None) for t in cfg['tasks'] for m in cfg['models']]
cfg['date']='2026-12-13';cfg['parent_protocol_sha256']=sha(S/'protocol.json')
cfg['production_parent_protocol_sha256']=sha(H/'protocol.json')
cfg['statistics']={'scope':'Seed42 supplemental replication, requested after historical five-seed tests were known.', 'report':'All35 individual results and paired descriptive deltas; no SD, confidence interval or significance test from n=1. Do not replace or silently merge historical five-seed results.'}
cfg['reused_checkpoints']={};cfg.pop('reuse_audit_sha256',None)
cfg['reuse_audit']={'decision':'No same-condition seed42 checkpoint found in formal frozen packages; earlier seed42 models are incompatible historical architectures/protocols.'}
cfg['production_exception']='Keep original Production float32 validation selection for all models and original LSTM unmasked full500 batches; other six tasks retain historical float64 LSTM selection and masked last batch. Inference batching follows respective original task implementations.'
d=W/'data/Production';d.mkdir()
f=pd.read_csv(H/'data/production/development.csv').rename(columns={'original_id':'row_id'})
assert f['set'].value_counts().to_dict()=={'train':24000,'validation':5000}
f.to_csv(d/'development.csv',index=False)
z=np.load(H/'data/production/test.npz')
pd.DataFrame({'row_id':z['row_id'],'AA':z['AA']}).to_csv(d/'test_inputs.csv',index=False)
pd.DataFrame({'row_id':z['row_id'],'target':z['target']}).to_csv(d/'heldout_targets.csv',index=False)
assert len(z['AA'])==30549 and not set(f.AA)&set(z['AA'])
assert len(set(f.AA))==29000 and len(set(z['AA']))==30549
save(d/'source.json',{'development':str(H/'data/production/development.csv'),'development_sha256':sha(H/'data/production/development.csv'),'test':str(H/'data/production/test.npz'),'test_sha256':sha(H/'data/production/test.npz'),'rule':'Exact existing ordered partitions; only container schema converted, no label transformation.'})
common=(W/'src/common.py').read_text(encoding='utf-8').replace("TASKS=['Production2'","TASKS=['Production','Production2'").replace('SEEDS=[17,43,44,45,46]','SEEDS=[42]')
(W/'src/common.py').write_text(common,encoding='utf-8')
worker=(S/'worker.py').read_text(encoding='utf-8')
worker=worker.replace("seed_all(job['seed']);m=make(job['model']).cuda()","production=job['task']=='Production'\n    seed_all(job['seed']);m=make(job['model']).cuda()")
worker=worker.replace('loss=((m(sx)-sy).square()*mask).sum()/mask.sum();loss.backward()','loss=(m(sx)-sy).square().mean() if production else ((m(sx)-sy).square()*mask).sum()/mask.sum();loss.backward()')
worker=worker.replace("score=selection(f.target.to_numpy()[va] if lstm else y[va],pred,lstm)","score=selection(f.target.to_numpy()[va] if lstm and not production else y[va],pred,lstm and not production)")
worker=worker.replace("selection_RMSE=selection(f.target.to_numpy()[va] if lstm else y[va],pred,lstm)['RMSE']","selection_RMSE=selection(f.target.to_numpy()[va] if lstm and not production else y[va],pred,lstm and not production)['RMSE']")
(W/'worker.py').write_text(worker,encoding='utf-8')
queue=(S/'run_queue.py').read_text(encoding='utf-8').replace('150','35')
(W/'run_queue.py').write_text(queue,encoding='utf-8')
old=(S/'evaluate_and_analyze.py').read_text(encoding='utf-8')
ev=old[:old.index('\ndef holm(')].replace('150','35')
# Production originally uses array_split for its LSTM inference as well.
ev=ev.replace("batch=500 if lstm else 256,lstm=lstm)","batch=500 if lstm else 256,lstm=lstm and task!='Production')")
ev+='''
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
    report='# 七表型种子42补充实验\\n\\n35组已完成；结构、划分及超参数沿用冻结协议。原五种子结果未修改。本批是知晓既有测试结果后追加的种子，不属于原预先确定的五种子确认集。单种子不计算样本标准差、95%置信区间或显著性检验。正改善量表示CoReReg更好；包括负结果。\\n\\n'+markdown(results)+'\\n\\n## 同种子配对差值\\n\\n'+markdown(pd.DataFrame(paired))
    (ROOT/'FINAL_REPORT.md').write_text(report,encoding='utf-8')
    save(ROOT/'analysis_complete.json',dict(cells=35,time=now(),all_results_reported=True,single_seed_no_inferential_statistics=True))
    entry='\\n\\n## 七表型种子42补充实验完成\\n35组全部完成，结果见CoReReg_Fit4Function_Seed42/FINAL_REPORT.md；未修改原五种子结果。\\n'
    for name in ['RESEARCH_STATE.md','EXPERIMENTS.md']:
        with (PROJECT/name).open('a',encoding='utf-8') as f:f.write(entry)

if __name__=='__main__':
    setup();cfg=read(ROOT/'protocol.json');check_frozen(cfg);analyze(evaluate(cfg),cfg)
'''
(W/'evaluate_and_analyze.py').write_text(ev,encoding='utf-8')
shutil.copy2(Path(__file__),W/'prepare_seed42_supplement.py')
for p in W.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
for name in ['model.py','fit4function.py']:assert sha(W/'src'/name)==sha(S/'src'/name)
cfg['code']={str(p.relative_to(W)):sha(p) for p in W.rglob('*.py')}
cfg['data']={str(p.relative_to(W)):sha(p) for p in (W/'data').rglob('*') if p.is_file()}
save(W/'protocol.json',cfg)
save(W/'registered_at.json',{'protocol_sha256':sha(W/'protocol.json'),'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'test_evaluated':False})
(W/'README.md').write_text('# CoReReg 七表型种子42补充实验\n\n7任务×5模型，共35组。单GPU串行、逐轮检查点、断点恢复。全部验证选点封存后自动测试。原五种子结果和论文不覆盖。协议见protocol.json，进度见queue_status.json和live.json，完成后见FINAL_REPORT.md。单种子只描述结果，不计算跨种子SD/CI/p值。Production沿用24000/5000/30549划分，其余六项沿用原80/10/10固定划分。\n',encoding='utf-8')
print(W,sha(W/'protocol.json'))
