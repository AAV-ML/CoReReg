"""Prepare fixed splits, verify potential reuse on validation data, freeze all150 cells."""
import shutil,ast,importlib.util
from src.common import *
from src.model import load_legacy

EXP=PROJECT/'CoReReg_Project/experiments'
PRIOR=PROJECT/'CoReReg_Project/paper_results/final_candidate_20261208'
AUDIT=PROJECT/'CoReReg_Fit4Function_Data_Audit'

def source_module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def class_ast(path,names):
    tree=ast.parse(Path(path).read_text(encoding='utf-8'))
    return {x.name:ast.dump(x,include_attributes=False) for x in tree.body if isinstance(x,ast.ClassDef) and x.name in names}
def main():
    setup()
    if (ROOT/'protocol.json').exists():
        cfg=read(ROOT/'protocol.json');check_frozen(cfg);print('EXISTING PROTOCOL VERIFIED');return
    assert not list((ROOT/'runs').glob('*/*/*/last.pt')),'Cannot register after training starts'
    source=AUDIT/'01_sources/fit4function_library_screens.csv'
    assert sha(source)=='29e509dc8a6c412c9b6d1ca90e537062273c1667b32973ff12b4ba92f6506351'
    f=pd.read_csv(source);assert f.AA.is_unique;encode(f.AA)
    manifest=[]
    for task in TASKS:
        dest=ROOT/'data'/task;dest.mkdir(parents=True,exist_ok=True)
        if task!='Production2':
            src=EXP/'fit4function_811_s17_20261113/tasks'/task
            expected=read(EXP/'fit4function_811_s17_20261113/data_protocol.json')['tasks'][task]['hashes']
            for n,h in expected.items():assert sha(src/n)==h;shutil.copy2(src/n,dest/n)
        else:
            q=f.loc[np.isfinite(f[task]),['AA',task]].rename(columns={task:'target'}).reset_index(names='row_id')
            q['split_key']=q.AA.map(lambda aa:hashlib.sha256(('f4f-811-s17:'+task+':'+aa).encode()).hexdigest())
            q=q.sort_values(['split_key','AA']).reset_index(drop=True);nt=int(.8*len(q));nv=int(.1*len(q))
            q['set']='test';q.loc[:nt-1,'set']='train';q.loc[nt:nt+nv-1,'set']='validation'
            q.iloc[:nt+nv][['row_id','AA','target','set']].to_csv(dest/'development.csv',index=False)
            q.iloc[nt+nv:][['row_id','AA']].to_csv(dest/'test_inputs.csv',index=False)
            q.iloc[nt+nv:][['row_id','target']].to_csv(dest/'heldout_targets.csv',index=False)
            q[['row_id','AA','set','split_key']].to_csv(dest/'split_manifest.csv',index=False)
        m=pd.read_csv(dest/'split_manifest.csv');dev,tr,va=development(task)
        assert m.AA.is_unique and set(m.AA)==set(f.loc[np.isfinite(f[task]),'AA'])
        assert np.array_equal(dev.AA,f.loc[dev.row_id,'AA'])
        assert np.max(abs(dev.target.to_numpy()-f.loc[dev.row_id,task].to_numpy()))<1e-12
        nt=len(tr);nv=len(va);ne=int((m['set']=='test').sum());assert (nt,nv)==(int(.8*len(m)),int(.1*len(m)))
        manifest.append(dict(task=task,total=len(m),train=nt,validation=nv,test=ne,source_sha256=sha(source),target='identity of author log2 enrichment',split='B: SHA256 f4f-811-s17:<task>:<AA>',new_split=task=='Production2'))
    pd.DataFrame(manifest).to_csv(ROOT/'data_manifest.csv',index=False)
    # The architecture files are byte-identical to the frozen final candidate.
    for name in ['model.py','fit4function.py']:assert sha(ROOT/'src'/name)==sha(PRIOR/'src'/name)
    assert class_ast(ROOT/'src/fit4function.py',['Recurrent','Model'])==class_ast(EXP/'data_new_fit4function_lstm/lstm.py',['Recurrent','Model'])
    legacy=source_module('legacy_canonical20_audit',PROJECT/'CoReReg_Project/deliverables/AAV7_SpectralInteraction_FullPipeline_20261201/src/initialization_compat.py')
    init=[]
    for seed in SEEDS:
        seed_all(seed);a=legacy.CoReReg20('000',512);seed_all(seed);b=make('tabm')
        assert a.core.state_dict().keys()==b.core.state_dict().keys()
        assert all(torch.equal(v,b.core.state_dict()[k]) for k,v in a.core.state_dict().items())
        probe=torch.arange(49).reshape(7,7)%20;a.eval();b.eval()
        with torch.no_grad():assert torch.equal(a(probe),b(probe))
        init.append(dict(seed=seed,TabM_state_initialization_identical=True,prediction_identical=True,
            legacy_unused_encoders='variant000 disables ipf/bcc/am; excluded from optimizer and forward, safely omitted from frozen plain TabM'))
    params={name:sum(p.numel() for p in make(name).parameters()) for name in MODELS};assert params['am_quadratic']==766310
    reuse={};reuse_checks=[];support={}
    spectral=EXP/'spectral_external5_20261201';old=EXP/'fit4function_811_s17_20261113'
    scfg=read(spectral/'protocol.json');lcfg=read(old/'protocol.json')
    # Verify saved implementation/config/data, then replay saved validation with the frozen implementation.
    for path,h in scfg['code'].items():assert sha(path)==h;support[path]=h
    for path,h in lcfg['code_sha256'].items():assert sha(path)==h;support[path]=h
    assert (scfg['epochs'],scfg['patience'],scfg['min_delta'],scfg['batch'])==(300,30,1e-5,256)
    assert scfg['optimizer']=='AdamW core .002 modules .001 wd .0003 gradient clip1'
    assert (lcfg['max_epochs'],lcfg['patience'],lcfg['min_delta'])==(300,30,1e-5)
    for task in TASKS[1:]:
        for file,h in scfg['data'][task]['files'].items():assert sha(ROOT/'data'/task/file)==h
        dev,tr,va=development(task)
        for model,seeds in [('tabm',SEEDS[:3]),('fit4function_lstm',[17])]:
            for seed in seeds:
                is_lstm=model=='fit4function_lstm'
                src=old/task/'lstm'/f's{seed}' if is_lstm else spectral/'runs'/task/'tabm'/f's{seed}'
                cfgpath=old/'protocol.json' if is_lstm else spectral/'protocol.json'
                cp=torch.load(src/'best.pt',map_location='cpu',weights_only=False)
                original_cfg=cp.get('protocol',cp.get('protocol_sha256'));assert original_cfg==sha(cfgpath)
                records=read(old/'checkpoint_seal.json' if is_lstm else spectral/'checkpoint_seal.json')['records']
                rec=next(r for r in records if r['task']==task and r['model']==('lstm' if is_lstm else 'tabm') and int(r.get('seed',17))==seed)
                expected=rec.get('sha256',rec.get('checkpoint_sha256'));assert sha(src/'best.pt')==expected
                m=make(model).cuda()
                if is_lstm:m.load_state_dict(cp['state'],strict=True)
                else:load_legacy(m,cp['state'])
                pred=predict(m,tokens(dev,model),va,batch=500 if is_lstm else 256,lstm=is_lstm)
                saved=np.load(src/'validation.npy') if is_lstm else np.load(src/'validation_predictions.npz')['prediction']
                err=float(np.max(abs(pred-saved)));assert err<1e-5,(task,model,seed,err)
                history=pd.read_csv(src/'history.csv') if is_lstm else pd.DataFrame(read(src/'history.json'))
                best=float('inf');ep=None
                for row in history.to_dict('records'):
                    if row['RMSE']<best-1e-5:best=row['RMSE'];ep=int(row['epoch'])
                assert ep==cp['epoch']
                score=selection(dev.target.to_numpy()[va],pred,is_lstm)
                assert abs(score['RMSE']-best)<1e-6
                reuse[(task,model,seed)]=str(src)
                reuse_checks.append(dict(task=task,model=model,seed=seed,source=str(src),checkpoint_sha256=expected,
                    validation_replay_max_abs_error=err,selected_epoch=ep,selection_RMSE=best,
                    same_data=True,same_model=True,same_training_configuration=True,source_protocol_sha256=sha(cfgpath)))
                del m
    save(ROOT/'reuse_audit.json',dict(status='PASS',records=reuse_checks,verified_source_hashes=support,initialization=init,
        notes='LSTM functional-task historical float64 validation metric; TabM float32 selection. Existing final model source files byte-identical. No test prediction loaded.'))
    plan=[dict(task=t,model=m,seed=s,reuse=reuse.get((t,m,s))) for t in TASKS for m in MODELS for s in SEEDS]
    files=[p for p in ROOT.glob('*.py')]+list((ROOT/'src').glob('*.py'))
    cfg=dict(date='2026-12-12',candidate='am_quadratic',tasks=TASKS,models=MODELS,seeds=SEEDS,plan=plan,total_cells=150,
        parameters=params,architecture=read(PRIOR/'FINAL_MODEL_CONFIG.json')['model'],
        training=dict(TabM=dict(max_epochs=300,patience=30,min_delta=1e-5,batch=256,core_lr=.002,module_lr=.001,weight_decay=.0003,clip=1.,scheduler='ReduceLROnPlateau patience8 factor0.5',epoch0=True,seed_offset=1000,per_member_MSE=True,selection='float32 RMSE'),
            LSTM=dict(hidden=[140,20],activation='legacy hard_sigmoid gates',max_epochs=300,patience=30,min_delta=1e-5,batch=500,optimizer='Adam',lr=.001,epsilon=1e-7,scheduler=None,clip=None,epoch0=False,shuffle='PCG64 seed+1000',leftover='pad to500; zero-mask; divide by valid count',selection='float64 original CSV targets, historical functional-task rule')),
        label='Use finite author log2-enrichment values unchanged; float32 training targets, float64 formal evaluation',
        independence='Each task/model/seed independently initialized, no trained weight transfer; reuse only same task/seed/config.',
        test_policy='No formal test metrics/predictions opened until all150 validation-selected checkpoints sealed. Five old functional splits have historical exposure. Production2 newly fixed split within already inspected public data, not prospective validation.',
        statistics=dict(primary='paired seed RMSE improvement of final versus each of4 baselines,6 tasks:24 comparisons',
            secondary='same comparisons for MAE,R2,Pearson,Spearman:96 comparisons',
            direction='positive means final better: baseline-final for errors, final-baseline for R2/correlations',
            summary='five training seeds, mean/sample SD ddof1; one fixed split per task',
            CI='two-sided unadjusted95% paired Student t CI df4; normal iid seed-difference assumption; describes optimization variation conditional on split',
            tests='two-sided paired t and exhaustive32 sign-flip permutations of paired seed deltas; exchangeable independent symmetric signs under null; exact two-sided p minimum.0625 for n5',
            multiplicity='Holm separately within primary24 and secondary96 families, for each test type; no pooling across dependent phenotypes',
            limitations='Five seeds are not five independent biological datasets; no population-level uncertainty or unsupported significance claims'),
        resources=dict(gpu='one existing local GPU, serial',cpu_threads=4,paid_compute=False,resumable_chunk_seconds=1800,max_worker_wall_seconds=2400,max_failed_attempts_per_job=3),
        environment=environment(),reuse_audit_sha256=sha(ROOT/'reuse_audit.json'),
        code={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)},
        data={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'data').rglob('*.csv'))},
        reused_checkpoints={str(Path(r['source'])/'best.pt'):r['checkpoint_sha256'] for r in reuse_checks})
    save(ROOT/'protocol.json',cfg)
    save(ROOT/'registered_at.json',dict(time=now(),protocol_sha256=sha(ROOT/'protocol.json'),training_started=False,test_metrics_computed=False,cells=150,reuse_cells=len(reuse_checks)))
    save(ROOT/'FINAL_MODEL_CONFIG.json',read(PRIOR/'FINAL_MODEL_CONFIG.json'))
    print('FROZEN150',params,'REUSE',len(reuse_checks),flush=True)
if __name__=='__main__':main()
