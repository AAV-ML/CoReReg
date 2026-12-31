"""Optional from-scratch reproduction into a NEW output directory; never auto-run."""
import argparse,os,shutil
from pathlib import Path
import train
from src.common import ROOT,read,setup,sha
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,choices=[17,43,44,45,46],required=True);p.add_argument('--from-scratch',action='store_true',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
out=a.output.resolve();assert out!=ROOT.resolve() and ROOT.resolve() not in out.parents,'Use a separate output directory, outside this frozen package'
if out.exists() and any(out.iterdir()) and not a.resume:raise FileExistsError('Existing output; use --resume for its interrupted run')
out.mkdir(parents=True,exist_ok=True)
if (out/'protocol.json').exists():assert sha(out/'protocol.json')==sha(ROOT/'protocol.json')
else:shutil.copy2(ROOT/'protocol.json',out/'protocol.json')
lock=out/'.running.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
try:
    setup();train.ROOT=out;job=dict(task='production',model='am_quadratic',seed=a.seed,reuse=None);result=None
    while result is None:result=train.fit_neural(job,read(ROOT/'protocol.json'))
    print(result)
finally:lock.unlink()
