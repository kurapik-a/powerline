from pathlib import Path
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import numpy as np,json,collections,hashlib,shutil,datetime,csv

ROOT=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024');REV=ROOT/'review100';VOC=ROOT/'VOCdevkit/VOC2007';OUT=ROOT/'audit/user_review_20261024';PROP=REV/'prefill_proposals';PROP.mkdir(exist_ok=True)
ss=json.loads((REV/'selection.json').read_text(encoding='utf-8'))
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sample(p,step=5):
    p=np.asarray(p,float);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];t=np.linspace(0,arc[-1],max(2,int(arc[-1]/step)+1));return np.column_stack([np.interp(t,arc,p[:,k]) for k in range(2)])
def features(id):
    a=np.asarray(Image.open(VOC/'JPEGImages'/(id+'.jpg')).convert('L').resize((64,48)),float);g=ndi.gaussian_gradient_magnitude(a,1)
    def norm(x):x=x.ravel();x=x-x.mean();return x/max(np.linalg.norm(x),1e-8)
    return norm(a),norm(g)
templates=[]
for s in ss:
    d=read(REV/'annotations'/(s['id']+'.json'))
    if d['review_status']!='reviewed' or not d['curves']:continue
    points=[];inst=[];dirs=[]
    for c in d['curves']:
        p=sample(c['centerline']);p/=np.array([d['width']-1,d['height']-1]);v=p[-1]-p[0];v/=max(np.linalg.norm(v),1e-9)
        points.extend(p);inst.extend([str(c['physical_instance_id'])]*len(p));dirs.extend([v]*len(p))
    point=np.array(points);templates.append({'s':s,'d':d,'points':point,'inst':np.array(inst),'directions':np.array(dirs),'tree':cKDTree(point),'features':features(s['id'])})
summary=[];hashes={}
for s in ss:
    if s['index']<74:continue
    p=REV/'annotations'/(s['id']+'.json');raw=p.read_bytes();d=json.loads(raw);init=read(REV/'initial_annotations'/(s['id']+'.json'))
    if d.get('last_saved_at') or d['review_status']=='reviewed' or any(c.get('physical_instance_id') not in [None,''] for c in d['curves']) or any(c['centerline']!=ic['centerline'] for c,ic in zip(d['curves'],init['curves'])) or len(d['curves'])!=len(init['curves']):
        summary.append({'index':s['index'],'id':s['id'],'skipped':'existing_user_work'});continue
    hashes[s['id']]=hashlib.sha256(raw).hexdigest();f=features(s['id']);aspect=(d['width']-1)/(d['height']-1)
    possible=[t for t in templates if abs((t['d']['width']-1)/(t['d']['height']-1)-aspect)<.04]
    if not possible:possible=templates
    possible=sorted(possible,key=lambda t:-(.65*float(f[1]@t['features'][1])+.35*float(f[0]@t['features'][0])))
    allpoints=np.vstack([sample(c['centerline'])/np.array([d['width']-1,d['height']-1]) for c in d['curves']]) if d['curves'] else np.empty((0,2))
    for t in possible:
        dist,_=t['tree'].query(allpoints);t['target_score']=.25*float(f[1]@t['features'][1])+.1*float(f[0]@t['features'][0])+.65*float(np.mean(np.exp(-(dist/.012)**2))) if len(dist) else 0
    template=max(possible,key=lambda t:t['target_score']);n=len(d['curves']);parent=list(range(n));endused=set();connections=[];diag=np.hypot(d['width'],d['height'])
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    # Rejoin only tiny gaps with mutually facing tangents; no global gap filling.
    paths=[np.asarray(c['centerline'],float) for c in d['curves']]
    for i in range(n):
        for j in range(i):
            for ei in [0,-1]:
                for ej in [0,-1]:
                    a=paths[i][ei];b=paths[j][ej];gap=b-a;distance=np.linalg.norm(gap)
                    if not .01<distance<=max(3,diag*.006):continue
                    va=a-paths[i][min(2,len(paths[i])-1) if ei==0 else max(0,len(paths[i])-3)];vb=b-paths[j][min(2,len(paths[j])-1) if ej==0 else max(0,len(paths[j])-3)];va/=max(np.linalg.norm(va),1e-8);vb/=max(np.linalg.norm(vb),1e-8);unit=gap/distance
                    if va@unit>.75 and vb@(-unit)>.75 and va@(-vb)>.9:connections.append((distance,i,j,ei,ej))
    for distance,i,j,ei,ej in sorted(connections):
        if (i,ei) in endused or (j,ej) in endused or find(i)==find(j):continue
        parent[find(i)]=find(j);endused|={(i,ei),(j,ej)}
    groups=collections.defaultdict(list)
    for i in range(n):groups[find(i)].append(i)
    temp_match={};groupinfo={}
    for g,ix in groups.items():
        point=np.vstack([sample(paths[i])/np.array([d['width']-1,d['height']-1]) for i in ix]);dist,near=template['tree'].query(point);votes=collections.Counter(template['inst'][near]);best,vcount=votes.most_common(1)[0];purity=vcount/len(near);median=float(np.median(dist));confidence='high' if median<.004 and purity>.92 else 'medium' if median<.012 and purity>.7 else 'low';groupinfo[g]={'template_instance':str(best),'median_distance_normalized':median,'match_purity':purity,'confidence':confidence};temp_match[g]=best if confidence!='low' else None
    if template['target_score']<.5:
        for g in groups:
            temp_match[g]=None;groupinfo[g]['confidence']='low'
    # Preserve template identities only when evidence supports them; new groups get new numbers.
    ordered=sorted(groups,key=lambda g:float(np.mean(np.vstack([paths[i] for i in groups[g]])[:,0])));used={str(v) for v in temp_match.values() if v is not None};nextid=1
    for g in ordered:
        if temp_match[g] is None:
            while str(nextid) in used:nextid+=1
            temp_match[g]=str(nextid);used.add(str(nextid))
        for i in groups[g]:
            c=d['curves'][i];c['physical_instance_id']=str(temp_match[g]);c['status']='needs_review';c['prefill_suggestion']={'source_sample_index':template['s']['index'],'source_image_id':template['s']['id'],'confidence':groupinfo[g]['confidence'],'suggested_status':'accepted','requires_human_confirmation':True,'method':'reviewed_template_nearest_path_and_local_endpoint_continuity','match_purity':round(groupinfo[g]['match_purity'],3),'median_distance_normalized':round(groupinfo[g]['median_distance_normalized'],6)}
    # Mark only short, transverse branches close to a longer path as pruning suggestions.
    for i,c in enumerate(d['curves']):
        c['prefill_suggestion']['suggested_action']='keep_and_check'
        length=float(np.linalg.norm(np.diff(paths[i],axis=0),axis=1).sum())
        if not c.get('topology_ambiguous') or length>diag*.06:continue
        direction=paths[i][-1]-paths[i][0];direction/=max(np.linalg.norm(direction),1e-8);mid=paths[i][len(paths[i])//2]
        for j,other in enumerate(d['curves']):
            if i==j:continue
            olength=float(np.linalg.norm(np.diff(paths[j],axis=0),axis=1).sum())
            if olength<diag*.2:continue
            pp=sample(paths[j],2);nearest=int(np.linalg.norm(pp-mid,axis=1).argmin());distance=np.linalg.norm(pp[nearest]-mid)
            odirection=pp[min(len(pp)-1,nearest+3)]-pp[max(0,nearest-3)];odirection/=max(np.linalg.norm(odirection),1e-8)
            if distance<diag*.012 and abs(direction@odirection)<.55:
                c['prefill_suggestion']['suggested_action']='inspect_short_branch';break
    d['prefill']={'created_at':datetime.datetime.now().astimezone().isoformat(),'source':'human_reviewed_1_to_72','source_sample_index':template['s']['index'],'source_image_id':template['s']['id'],'template_similarity_score':round(template['target_score'],4),'status':'suggested_not_verified','geometry_modified':False,'note':'数字实例编号已预填。逐图检查后可一键确认本图；低置信度和粘连处优先检查。'}
    d['review_status']='unreviewed';d['complete_instance_annotation']=False;d['training_ready']=False
    dump(PROP/(s['id']+'.json'),d);summary.append({'index':s['index'],'id':s['id'],'source_sample_index':template['s']['index'],'source_score':round(template['target_score'],3),'curves':n,'instance_ids':len(set(c['physical_instance_id'] for c in d['curves'])),'high_confidence':sum(c['prefill_suggestion']['confidence']=='high' for c in d['curves']),'medium_confidence':sum(c['prefill_suggestion']['confidence']=='medium' for c in d['curves']),'low_confidence':sum(c['prefill_suggestion']['confidence']=='low' for c in d['curves']),'short_branch_suggestions':sum(c['prefill_suggestion']['suggested_action']=='inspect_short_branch' for c in d['curves'])})
dump(OUT/'prefill_proposal_summary.json',summary);dump(OUT/'prefill_expected_hashes.json',hashes)
print(json.dumps(summary,ensure_ascii=True,indent=2))
