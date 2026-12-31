from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;V=R/'CoReReg_Biological_Interpretation';O=R/'CoReReg_Biological_Test_Confirmation'
for d in ['source','protocol','results','figures','runs']:(O/d).mkdir(parents=True,exist_ok=True)
s=(V/'source/analyze.py').read_text(encoding='utf8')
s=s.replace('No training, optimizer or test access.','User-authorized test confirmation; no training or optimizer.')
start=s.index('def data(t):');end=s.index('\ndef load(',start)
s=s[:start]+'''def data(t):
 p=ROOT/('CoReReg_Project/paper_results/final_candidate_20261208/data/production/development.csv' if t=='Production' else f'CoReReg_Fit4Function_Final/data/{t}/development.csv')
 d=pd.read_csv(p);tr=d[d['set']=='train']
 if t=='Production':
  tp=p.parent/'test.npz';z=np.load(tp);v=pd.DataFrame({'AA':z['AA'],'target':z['target']});files=[tp]
 else:
  ti=p.parent/'test_inputs.csv';tt=p.parent/'heldout_targets.csv';v=pd.read_csv(ti).merge(pd.read_csv(tt),on='row_id',validate='one_to_one',sort=False);files=[ti,tt]
 assert v.AA.is_unique and not set(v.AA)&set(d.AA)
 dump(OUT/'protocol'/f'{t}_data.json',dict(test_n=len(v),development_sha256=sha(p),test_files={str(q):sha(q) for q in files},train_label_sd=float(tr.target.std(ddof=1))))
 return v,float(tr.target.std(ddof=1)),p

def archived(t,m,s):
 root=paths(t,m,s).parents[3];tt='production' if t=='Production' and s!=42 else t
 path=root/'evaluation'/tt/m/f's{s}'/'predictions.npz' if t=='Production' and s!=42 else root/'evaluation'/tt/'predictions.npz'
 z=np.load(path);return z['target'],z['prediction' if t=='Production' and s!=42 else f'{m}_s{s}']
''' +s[end:]
s=s.replace('independent_test_access=False','independent_test_access=True,analysis_partition="test",reference_partition="validation",historical_exposure="Production test previously used; other tasks historical use documented in data audit"')
s=s.replace("'within fixed validation subset; same permutations for seeds/models'","'within fixed test subset; same permutations for seeds/models'")
s=s.replace("'RMS over both validation donor perturbations, normalized by train-label SD'","'RMS calculated separately over 512 backgrounds per donor; average two donor RMS, then five seeds; normalized by unchanged train-label SD'")
s=s.replace("'largest five-seed CoReReg interaction RMS, exploratory'","'14 position pairs copied from validation analysis before test inference; no re-selection'")
s=s.replace("'empirical validation frequencies'","'frozen original validation frequencies; same centering reference'")
s=s.replace("'weighted double centering using validation marginal residue frequencies'","'weighted double centering using frozen original validation frequencies'")
s=s.replace("'selected grids are exploratory'","'candidate grids selected on validation only; no test-driven reselection'")
s=s.replace("freq=np.stack([np.bincount(tok[:,i],minlength=20)/n for i in range(7)])","freq=np.load(ROOT/'CoReReg_Biological_Interpretation/runs'/t/'am_quadratic/s42/single_residue_pdp.npz')['frequencies']")
s=s.replace('n_validation=n','n_test=n')
s=s.replace("base=predict(m,x);baseMSE=", "base=predict(m,x);ay,ap=archived(t,model,seed);assert np.allclose(ay,v.target.to_numpy(),rtol=0,atol=1e-10);assert np.max(np.abs(ap-base))<1e-4;archive_rmse=float(np.sqrt(np.mean((ay-ap)**2)));baseMSE=")
s=s.replace("out/'validation_predictions.npz'","out/'test_predictions.npz'")
s=s.replace('baseline_validation_RMSE','baseline_test_RMSE').replace("archived_validation_RMSE=valid['RMSE']","archived_test_RMSE=archive_rmse,prediction_replay_max_difference=float(np.max(np.abs(ap-base)))").replace("abs(np.sqrt(baseMSE)-valid['RMSE'])","abs(np.sqrt(baseMSE)-archive_rmse)")
start=s.index(' primary=pd.concat(');end=s.index('\n for seed in SEEDS:',start)
s=s[:start]+" frozen=json.loads((ROOT/'CoReReg_Biological_Interpretation/protocol'/f'{t}_selected_pairs.json').read_text());top=[tuple(p) for p in frozen['pairs']];dump(OUT/'protocol'/f'{t}_selected_pairs.json',dict(method=protocol['residue_pair_grid']['selection'],pairs=frozen['pairs']))"+s[end:]
(O/'source/analyze.py').write_text(s,encoding='utf8')
u=(V/'source/summarize.py').read_text(encoding='utf8');start=u.index('def data(task):');end=u.index('\ndetails=[]',start)
u=u[:start]+'''def data(task):
 if task=='Production':
  z=np.load(ROOT/'CoReReg_Project/paper_results/final_candidate_20261208/data/production/test.npz');return pd.DataFrame({'AA':z['AA'],'target':z['target']})
 p=ROOT/'CoReReg_Fit4Function_Final/data'/task;return pd.read_csv(p/'test_inputs.csv').merge(pd.read_csv(p/'heldout_targets.csv'),on='row_id',validate='one_to_one',sort=False)
'''+u[end:]
u=u.replace('validation_n','test_n').replace('observational excess retains confounding by other positions; exploratory grid selected on interaction score','observational excess retains background confounding; grid preselected on validation, frozen validation centering').replace('test_access=False','test_access=True')
(O/'source/summarize.py').write_text(u,encoding='utf8')
candidates={p.stem:json.loads(p.read_text()) for p in (V/'protocol').glob('*selected_pairs.json')}
examples=[['THLE_bind',5,7,'P','D'],['THLE_bind',5,7,'P','N'],['THLE_bind',5,7,'P','G'],['HepG2_bind',4,7,'D','R'],['HepG2_tr',2,3,'K','D'],['Liver',3,4,'E','W'],['Production',3,4,'D','I']]
freeze=dict(seeds=[42,43,44,45,46],models=['tabm','am_tabm','am_quadratic'],candidates=candidates,named_examples=examples,new_training=False,hyperparameter_changes=False,centering='frozen validation frequency weights',statistical_scope='descriptive replication; no significance selection or new candidates',comparisons=['7-position ranking Spearman and top1/top3 retention','21-pair ranking Spearman','all 5600 fixed residue-pair signs and magnitudes','same seven named examples including prior disagreements','140-coordinate residue profile agreement and observed support >=20','attention/PFI alignment and inference-only bypass'],validation_source_hashes={str(p.relative_to(V)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list((V/'source').glob('*.py'))+list((V/'protocol').glob('*selected_pairs.json'))})
(O/'protocol/pre_test_freeze.json').write_text(json.dumps(freeze,indent=2,ensure_ascii=False),encoding='utf8')
print(O)
