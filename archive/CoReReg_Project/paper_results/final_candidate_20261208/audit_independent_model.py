from pathlib import Path
import importlib.util,json,random
import numpy as np
import torch
W=Path(__file__).resolve().parent;P=W.parents[1]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
new=module('standalone_final',W/'src/model.py');old=module('stage2_reference',P/'experiments/paper_stage2_mechanism_20261208/models.py')
torch.set_num_threads(2);results=[]
x=torch.tensor(new.encode(['ACDEFGH','YYYYYYY','AAAAAAA','HDFRGVW']))
for s in [17,43,44,45,46]:
    for am in [False,True]:
        for b in ['original','residual','quadratic']:
            torch.manual_seed(s);a=new.RegressionModel(am,b).eval()
            torch.manual_seed(s);bits='0'+str(int(am))+str(int(b!='original'));r=old.old.Model(bits).eval()
            if b=='residual':
                for block in r.core.backbone.base.blocks[1:]:block[1]=torch.nn.ReLU()
            assert a.state_dict().keys()==r.state_dict().keys()
            assert all(torch.equal(v,r.state_dict()[k]) for k,v in a.state_dict().items()),(s,am,b)
            with torch.no_grad():assert torch.equal(a(x),r(x))
            results.append(dict(seed=s,amfusion=am,backbone=b,parameters=sum(p.numel() for p in a.parameters()),exact_state_and_prediction=True))
npz=np.load(W/'provenance/fit4function/reference_parity_fixture.npz');print('F4F fixture keys',list(npz.keys()))
(W/'initialization_audit.json').write_text(json.dumps(dict(status='PASS',checks=results,test_labels_read=False),indent=2),encoding='utf-8')
print('INDEPENDENT MODEL PARITY PASS: all six structures, five seeds')
