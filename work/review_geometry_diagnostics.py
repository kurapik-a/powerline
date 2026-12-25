from pathlib import Path
import json,numpy as np
ROOT=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024');REV=ROOT/'review100';OUT=ROOT/'audit/user_review_20261024';ss=json.loads((REV/'selection.json').read_text(encoding='utf-8'))
def cross(a,b,c):return float(np.cross(b-a,c-a))
def intersect(a,b,c,d):return cross(a,b,c)*cross(a,b,d)<-1e-6 and cross(c,d,a)*cross(c,d,b)<-1e-6
flags=[]
for s in ss:
    doc=json.loads((REV/'annotations'/(s['id']+'.json')).read_text(encoding='utf-8'))
    if doc['review_status']!='reviewed':continue
    for c in doc['curves']:
        p=np.array(c['centerline'],float);diff=np.diff(p,axis=0);lens=np.linalg.norm(diff,axis=1);cos=np.sum(diff[:-1]*diff[1:],axis=1)/np.maximum(lens[:-1]*lens[1:],1e-8);sharp=np.flatnonzero((cos<-.5)&(np.minimum(lens[:-1],lens[1:])>3))
        crossings=[(i,j) for i in range(len(p)-1) for j in range(i+2,len(p)-1) if intersect(p[i],p[i+1],p[j],p[j+1])]
        if len(sharp) or crossings:flags.append({'index':s['index'],'id':s['id'],'candidate_id':c['candidate_id'],'instance_id':c['physical_instance_id'],'sharp_vertices':[(int(k+1),p[k+1].tolist()) for k in sharp],'self_intersections':crossings})
(OUT/'geometry_review_flags.json').write_text(json.dumps(flags,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(flags,ensure_ascii=True,indent=2))
