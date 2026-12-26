from pathlib import Path
import json,csv,hashlib
from PIL import Image
import numpy as np
from scipy.fft import dctn
import pandas as pd
out=Path(__file__).resolve().parent
root=out.parents[1]
a=root/'transmission_line_dataset_v1_20261024'
m=json.loads((a/'audit/manifest.json').read_text(encoding='utf-8-sig'))
hashes={r['image_hash'] for r in m}
p=sorted((root/'img').rglob('*.jpg'))
old=[a/'VOCdevkit/VOC2007/JPEGImages'/(r['id']+'.jpg') for r in m if r['split'] in ['train','val']]
def feature(f):
    with Image.open(f) as im:
        size=im.size
        digest=hashlib.sha256(im.convert('RGB').tobytes()+str(size).encode()).hexdigest() if f in p else None
        gray=np.array(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),float)
    t=dctn(gray,norm='ortho')[:8,:8].ravel()[1:]
    v=gray.ravel()-gray.mean()
    return size,digest,t>np.median(t),v/max(1e-6,np.linalg.norm(v)),gray.std()
allfiles=p+old
sizes,digest,bits,vec,sd=zip(*(feature(f) for f in allfiles))
ratio=np.array([w/h for w,h in sizes]);bits=np.stack(bits);vec=np.stack(vec);sd=np.array(sd)
parent=list(range(len(p)))
def group(i):
    while i!=parent[i]:i=parent[i]
    return i
rows=[];pairs=[]
for i,f in enumerate(p):
    ham=np.sum(bits!=bits[i],axis=1);sim=vec@vec[i]
    idx=np.where((ham<=8)&(sim>=.93)&(sd>=6)&(sd[i]>=6)&(np.abs(ratio-ratio[i])<=.025))[0]
    for j in range(i):
        if digest[j]==digest[i] or j in idx or (p[j].parent==f.parent and f.parent.name!='img'):
            parent[group(i)]=group(j)
        if j in idx:pairs.append((p[j].parent.name,f.parent.name))
    rows.append(dict(file=str(f.relative_to(root)),width=sizes[i][0],height=sizes[i][1],pixel_sha256=digest[i],
                     duplicate_of=next((str(p[j].relative_to(root)) for j in range(i) if digest[j]==digest[i]),''),
                     exact_overlap=digest[i] in hashes,near_train_val='|'.join(allfiles[j].stem for j in idx if j>=len(p))))
for i,r in enumerate(rows):r['preliminary_group']=group(i)+1
df=pd.DataFrame(rows)
df.to_csv(out/'img_inventory.csv',index=False,encoding='utf-8-sig')
print(len(p),df.pixel_sha256.nunique(),df.exact_overlap.sum(),(df.near_train_val!='').sum(),len(old))
print(df[df.duplicate_of!=''][['file','duplicate_of']])
print(sorted(set((x,y) for x,y in pairs if x!=y)))
print(df.groupby('preliminary_group').size())
x=pd.concat([pd.read_csv(f) for f in (out.parent/'short_cross_20261226').glob('L4?_anchor.csv')]).query('reg=="val"')
v=pd.DataFrame([r for r in m if r['split']=='val'])
z=x.groupby('image')[['instance4_gt','instance4_pred','instance4_tp']].mean()
z['pooled_f1']=200*z.instance4_tp/(z.instance4_gt+z.instance4_pred)
def metric(t):
    r=t.groupby('seed').sum(numeric_only=True)
    return 200*r.instance4_tp/(r.instance4_gt+r.instance4_pred)
z['leave_one_out_f1']=[metric(x[x.image!=i]).mean() for i in z.index]
z['leave_one_out_change']=z.leave_one_out_f1-metric(x).mean()
z.join(v.set_index('id')[['branches','interior_endpoints']]).sort_values('leave_one_out_change',ascending=False).to_csv(out/'val22_influence.csv',encoding='utf-8-sig')
