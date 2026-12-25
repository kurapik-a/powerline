from b0_freeze import set_seed,read
from local_focus import cloud
from local_model import LocalDetector,predict_maps
from local_data import load_documents,sample_line
from local_graph import trace_maps,length
from data import ROOT
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from PIL import Image
import torch,numpy as np,csv
base=ROOT/'experiments/fullmask_reviewed_v1'
out=ROOT/'experiments/b0full_diagnosis_v1'
docs,_=load_documents()
def near(points):
    return cKDTree(points).query(q)[0]<=4 if len(points) else np.zeros(len(q),bool)
rows=[]
for s in range(3):
    set_seed(s)
    m=LocalDetector(False)
    m.load_state_dict(torch.load(base/f'seed{s}/full_mask/fine_phase2.pt',map_location='cpu',weights_only=True))
    m.cuda().eval()
    for doc in docs['val']:
        if not doc['instances']:continue
        maps=predict_maps(m,np.array(Image.open(doc['image_path']).convert('RGB')))
        p=maps['heat'][0];d=maps['direction'];theta=.5*np.arctan2(d[1],d[0]);yy,xx=np.mgrid[:p.shape[0],:p.shape[1]]
        nx,ny=-np.sin(theta),np.cos(theta)
        ridge=p>=.35
        for sign in [1,-1]:ridge &= p>=map_coordinates(p,[yy+sign*ny,xx+sign*nx],order=1,mode='nearest')
        fr=[(i,j,sample_line(f['polyline_xy'],1)[0]) for i,a in enumerate(doc['instances']) for j,f in enumerate(a['fragments'])]
        q=np.concatenate([x[2] for x in fr])
        lost=~near(cloud(trace_maps(maps)[0]))
        loose=near(cloud(trace_maps(maps,min_length=0)[0]))
        pos=near(np.argwhere(p>=.35)[:,::-1])
        rid=near(np.argwhere(ridge)[:,::-1])
        pre=near(cloud(trace_maps(dict(maps,offset=np.zeros_like(maps['offset'])),min_length=0)[0]))
        groups={'weak':lost&~loose&~pos,'ridge_absent':lost&~loose&pos&~rid,'no_path':lost&~loose&pos&rid&~pre,'shift':lost&~loose&pos&rid&pre,'length':lost&loose}
        b=0
        for i,j,z in fr:
            e=b+len(z)
            rows.append(dict(seed=s,image=doc['image_id'],i=i,j=j,short=length(z)<120,**{k:v[b:e].sum() for k,v in groups.items()}))
            b=e
    print(s,flush=True)
with (out/'trace.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
