"""CPU display of D1 raw traces. Read only the six model definitions, no training entry points."""
from pathlib import Path
import hashlib,ast,sys,os,json
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
V=Path(__file__).resolve().parent
E=V.parent;S=E.parent/'PowerLine-Curve-Detection';P=E/'p0_transfer_20261226'
D=E/'mixed_domains_v2_20261226/D1_long_anchor/seed0'
sys.path.insert(0,str(S))
from local_graph import trace_maps
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
torch.set_num_threads(5)
torch.manual_seed(0)
f=S/'light_hr_frontend_run.py'
names={'gn_conv','make_head','SemanticGatedFusion','AnisotropicStripRefine','ConvNeXtTinyHRDetector','ThinLineHRNetDetector'}
src=ast.parse(f.read_text(encoding='utf-8-sig'))
defs=[n for n in src.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
assert len(defs)==len(names)
exec(compile(ast.Module(body=defs,type_ignores=[]),str(f),'exec'))
model=ThinLineHRNetDetector(pretrained=False)
weight=sha(D/'final.pt')
assert weight==read(D/'train_summary.json')['final_weight_sha256']
model.load_state_dict(torch.load(D/'final.pt',map_location='cpu',weights_only=True))
model.eval().to(memory_format=torch.channels_last)
raw=V/'raw';raw.mkdir(exist_ok=True)
with torch.inference_mode():
    for i,r in enumerate(read(P/'ttmanifest.json')['val']):
        k=r['key']
        a=np.load(P/'ttcache'/(k+'.npy'))
        x=torch.from_numpy(a[:,:,:3].copy()).permute(2,0,1)[None].float()/255
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        o=model(F.pad(x,(0,0,0,26)).contiguous(memory_format=torch.channels_last))
        maps={t:(z[0,:,:486].sigmoid() if t=='heat' else z[0,:,:486]).numpy() for t,z in o.items()}
        ps,_=trace_maps(maps,.35,12.)
        np.savez(raw/(k+'.npz'),*[np.asarray(p) for p in ps])
        if i%20==0:print(i,k,len(ps),flush=True)
(raw/'meta.json').write_text(json.dumps(dict(source=sha(f),graph=sha(S/'local_graph.py'),weight=weight,seed=0)))

