"""CPU-only structure check; no fitting and no access to study data."""
import torch
from coreg.model import RegressionModel, encode
torch.set_num_threads(2)
m=RegressionModel().eval()
n=sum(p.numel() for p in m.parameters())
assert n==766310,n
with torch.inference_mode():y=m(torch.tensor(encode(['AAAAAAA','ACDEFGH'])))
assert y.shape==(2,32) and torch.isfinite(y).all()
print({'parameters':n,'native_output_shape':list(y.shape),'status':'PASS'})
