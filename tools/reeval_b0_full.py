"""Paired offline B0-Full scoring, val only. Never runs inference or training."""
import csv, hashlib, json, sqlite3, sys, shutil, argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'PowerLine-Curve-Detection'
sys.path.insert(0, str(SRC))
import integrity as ig
from local_focus import cloud, summarize
from local_graph import length

EXP = ROOT/'experiments'
BASE = EXP/'fullmask_reviewed_v1'
M2 = EXP/'m2_goldv1_20261025_v3'
REV = ROOT/'review_records_v1'
special = ('1854_', '148_', '1716_', '1722_')
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def snapshot():
    db=sqlite3.connect((REV/'reviews.sqlite3').as_uri()+'?mode=ro',uri=True)
    db.execute('BEGIN')
    def latest(t):
        return {k:json.loads(b) for k,b in db.execute('SELECT k,body FROM '+t+' ORDER BY rowid')}
    journal,edits=latest('journal'),latest('edits')
    db.close()
    return journal,edits

def freeze(out):
    ids=sorted((M2/'val.txt').read_text(encoding='utf-8-sig').split())
    assert len(ids)==len(set(ids))==22
    official=ROOT/'transmission_line_dataset_v1_20261024/VOCdevkit/VOC2007/ImageSets/Segmentation/val.txt'
    assert set(ids)<=set(official.read_text(encoding='utf-8-sig').split())
    hashes=read(M2/'artifact_sha256.json')
    journal,edits=snapshot()
    previous={x['image']:x for x in rows(EXP/'wire_clean_20261219/fine86.csv') if x['split']=='val'}
    manifest=[];sources={}
    for i in ids:
        key='fine-'+i
        rec=journal[key];edit=edits.get(key,{})
        src=M2/'labels_train_val'/(i+'.json')
        assert sha(src)==hashes['labels_train_val/'+src.name]==rec['sha']
        assert rec['status']=='通过' and rec['labelVersion']==edit.get('id'),i
        now=REV/edit['file'] if edit else src
        if edit:
            assert now.resolve().is_relative_to((REV/'revisions/fine/val'/i).resolve())
            assert edit['source_sha256']==sha(src)
        row=dict(image=i,split='val',confirmed=rec['updated'],status=rec['status'],
                 revision=edit.get('id','original'),special=int(i.startswith(special)),
                 changed_since_precheck=int(sha(now)!=previous[i]['sha']))
        for label,p in [('old',src),('new',now)]:
            doc=read(p)
            assert doc['split']=='val' and doc['image_id']==i and not doc['unknown_or_ignored_regions']
            if label=='old':shape=(doc['width'],doc['height'])
            assert shape==(doc['width'],doc['height'])
            assert len({a['instance_id'] for a in doc['instances']})==len(doc['instances'])
            for a in doc['instances']:
                assert a['fragments']
                for f in a['fragments']:
                    q=np.asarray(f['polyline_xy'])
                    assert len(q)>1 and np.isfinite(q).all() and (q>=0).all() and (q<shape).all()
            sources[p]=sha(p)
            row[label+'_path']=str(p.relative_to(ROOT))
            row[label+'_sha']=sources[p]
            row[label+'_instances']=len(doc['instances'])
            row[label+'_fragments']=sum(len(a['fragments']) for a in doc['instances'])
        for s in range(3):
            folder=BASE/f'seed{s}/full_mask/val/predictions'
            pred=folder/(i+'.json')
            sources[pred]=sha(pred);row['seed'+str(s)+'_sha']=sources[pred]
        manifest.append(row)
    assert sum(r['special'] for r in manifest)==4
    for s in range(3):
        assert {p.stem for p in (BASE/f'seed{s}/full_mask/val/predictions').glob('*.json')}==set(ids)
    for v in ['old','new']:
        (out/v).mkdir(parents=True)
        for r in manifest:
            path=out/v/(r['image']+'.json')
            shutil.copyfile(ROOT/r[v+'_path'],path)
            assert sha(path)==r[v+'_sha']
    write(out/'manifest.csv',manifest)
    return manifest,sources

def score_image(d,paths):
    p=cloud(paths)
    tree=cKDTree(p) if len(p) else None
    gt=ig.gt(d)
    g=np.concatenate([q for _,_,q in gt]) if gt else np.empty((0,2))
    ds=cKDTree(g).query(p)[0] if len(g) else np.full(len(p),np.inf)
    fragments=[];inst=[];regions={}
    for i,j,q in gt:
        dist=tree.query(q)[0] if tree else np.full(len(q),np.inf)
        fragments.append(dict(instance=i,fragment=j,length_px=length(q),points=len(q),
                              covered2=int(sum(dist<=2)),covered4=int(sum(dist<=4))))
        if d['image_id']=='20240519_063014_2_0_2_1':
            x,y=q.T
            region=((x<80)&(y>430))|((x>330)&(y>365))|((x>165)&(y>540))|((x>218)&(y>470))
            for name,mask in [('building',region),('outside',~region)]:
                regions[name+'_n']=regions.get(name+'_n',0)+int(mask.sum())
                regions[name+'_hit']=regions.get(name+'_hit',0)+int((dist[mask]<=4).sum())
    for i in range(len(d['instances'])):
        a=[f for f in fragments if f['instance']==i]
        inst.append(sum(f['covered4'] for f in a)/sum(f['points'] for f in a))
    data=dict(image_id=d['image_id'],pred_points=len(p),gt_points=len(g),paths=len(paths),
              instance_coverage4=inst,fragments=fragments)
    for t in [2,4]:
        data['pred_correct'+str(t)]=int((ds<=t).sum())
        data['gt_covered'+str(t)]=sum(f['covered'+str(t)] for f in fragments)
    return data,regions

def extra(data):
    a=summarize(data)
    short=[f for x in data for f in x['fragments'] if f['length_px']<120]
    a['short_near_total_misses']=sum(f['covered4']/f['points']<.1 for f in short)
    a['short_majority_misses']=sum(f['covered4']/f['points']<.5 for f in short)
    a['short_recall2']=sum(f['covered2'] for f in short)/max(1,a['short_points'])
    return a

def integrity_summary(s):
    im=[x for x in ig.images if x['seed']==s]
    f=[x for x in ig.fragments if x['seed']==s]
    e=np.array([x['error'] for x in ig.endpoints if x['seed']==s])
    assert len(im)==19
    a={k:sum(r[k] for r in im) for k in list(im[0])[2:]}
    a.update(seed=s,whole=sum(r['best']>=.9 for r in f),multi=sum(r['multi']>=2 for r in f),
             gap=sum(r['gap']>=8 for r in f),dup=sum(r['duplicate']>=12 for r in f),
             hit=sum(e<=4),matched=len(e),median=np.median(e),p90=np.percentile(e,90))
    a.update(fragments=len(f),complete_rate=a['complete']/a['instances'],end_rate=a['hit']/(2*len(f)),
             unmatched=2*len(f)-len(e),multi_rate=a['multi']/len(f),gap_rate=a['gap']/len(f),
             whole_rate=a['whole']/len(f),dup_rate=a['dup']/len(f),branch_rate=a['branches']/a['paths'])
    return a

def compare(out,manifest):
    hist=rows(EXP/'integrity_v1/summary.csv')
    point=[];images=[];pieces=[];integrity=[];subgroups=[]
    for v in ('old','new'):
        ig.fragments=[];ig.images=[];ig.endpoints=[];ig.branches=[]
        docs=[read(out/v/(r['image']+'.json')) for r in manifest]
        for s in range(3):
            folder=BASE/f'seed{s}/full_mask/val'
            historic={r['image_id']:r for r in read(folder/'rows.json')}
            data=[];arc=0.;regions={}
            for doc in docs:
                i=doc['image_id'];paths=ig.pred(doc,s)
                row,reg=score_image(doc,paths)
                data.append(row);regions.update(reg)
                if v=='old':
                    original=historic[i]
                    for k,val in row.items():
                        if k!='fragments':assert val==original[k],(i,k,val,original[k])
                    assert len(row['fragments'])==len(original['fragments'])
                    for a,b in zip(row['fragments'],original['fragments']):
                        assert all(b[k]==x for k,x in a.items()),(i,a,b)
                if not doc['instances']:arc+=sum(length(np.asarray(p)) for p in paths)
                elif '032001' not in i:ig.evaluate(doc,s)
                images.append(dict(version=v,seed=s,image=i,**extra([row])))
                for f in row['fragments']:
                    ins=doc['instances'][f['instance']]
                    pieces.append(dict(version=v,seed=s,image=i,id=ins['instance_id'],
                          fragment_id=ins['fragments'][f['fragment']]['fragment_id'],**f,
                          recall4=f['covered4']/f['points'],short=int(f['length_px']<120)))
            a=extra(data);a['empty_arc_length_px']=arc
            b=integrity_summary(s)
            if v=='old':
                for fn in ('summary.json','focused_metrics.json'):
                    for k,val in read(folder/fn).items():
                        if isinstance(val,(int,float)):assert abs(a[k]-val)<1e-8,(s,k,a[k],val)
                for k,val in hist[s].items():assert abs(b[k]-float(val))<1e-8,(s,k,b[k],val)
            point.append(dict(version=v,seed=s,**a,**regions))
            integrity.append(dict(version=v,**b))
            for group,cond in [('1854',lambda i:i.startswith('1854_')),('except1854',lambda i:not i.startswith('1854_')),
                               ('four',lambda i:i.startswith(special)),('others',lambda i:not i.startswith(special))]:
                subgroups.append(dict(version=v,seed=s,group=group,**extra([r for r in data if cond(r['image_id'])])))
            print(v,s,a['short_fragments'],a['short_points'],a['short_recall4'],a['f1_4'],b['complete_rate'],b['end_rate'])
        for name in ('fragments','images','endpoints','branches'):
            arr=getattr(ig,name)
            if arr:write(out/(v+'_integrity_'+name+'.csv'),arr)
    for name,arr in [('detection',point),('integrity',integrity),('per_image',images),('per_fragment',pieces),('groups',subgroups)]:
        write(out/(name+'.csv'),arr)
    for old,new in zip(point[:3],point[3:]):
        for k in ('pred_points','paths','empty_false_paths','empty_arc_length_px'):
            assert old[k]==new[k]
    paired=[]
    for table,arr in [('detection',point),('integrity',integrity)]:
        for key in list(arr[0]):
            if key in ('seed','version'):continue
            x,y=np.array([r[key] for r in arr],dtype=float).reshape(2,3)
            paired.append(dict(table=table,metric=key,old_mean=x.mean(),old_sd=x.std(ddof=1),
                            new_mean=y.mean(),new_sd=y.std(ddof=1),delta_mean=(y-x).mean(),
                            delta_sd=(y-x).std(ddof=1),**{f'delta_seed{s}':y[s]-x[s] for s in range(3)}))
    write(out/'paired.csv',paired)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='b0_full_reeval_20261224')
    name=parser.parse_args().name
    assert name.isidentifier() and name.startswith('b0_full_reeval_')
    if not __debug__:raise RuntimeError('Assertions required')
    out=EXP/name
    out.mkdir(exist_ok=False)
    manifest,sources=freeze(out)
    compare(out,manifest)
    assert all(sha(p)==digest for p,digest in sources.items())
    journal,edits=snapshot()
    for r in manifest:
        key='fine-'+r['image']
        assert journal[key]['status']=='通过' and journal[key]['updated']==r['confirmed']
        assert edits.get(key,{}).get('id','original')==r['revision']
    for file in [Path(__file__),*(SRC/(f+'.py') for f in ('integrity','local_data','local_focus','local_graph'))]:
        shutil.copyfile(file,out/file.name)
    (out/'verified.json').write_text(json.dumps(dict(val=22,seeds=[0,1,2],predictions=66,
        old_detection_reproduced=True,old_integrity_reproduced=True,unchanged_sources=len(sources),
        hashes={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}),indent=2),encoding='utf-8')
    print('VERIFIED',out)
