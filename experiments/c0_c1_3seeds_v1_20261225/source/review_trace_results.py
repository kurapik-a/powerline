"""Read-only replay of B0-Full outputs and manual crop histories."""
from trace_v2_eval import make_formal_tracer, load_b0full_model, verify_frozen_integrity, OUT
from trace_v2_verify import evaluate_integrity_single
from local_focus import cloud
from local_model import predict_maps
from integrity import gt, base, ROOT, csv, np, json, load_documents, cKDTree, Image

dest=ROOT/'experiments/trace_review_v1'
dest.mkdir(exist_ok=True)
def save(name,rows):
    with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def compare(docs):
    from collections import Counter
    verify_frozen_integrity()
    with (OUT/'val_per_seed.csv').open(encoding='utf-8-sig') as f:
        ref=list(csv.DictReader(f))
    changes=[];wall=[]
    for s in range(3):
        model=load_b0full_model(s)
        scores={k:Counter() for k in ['M0_base','M2_high_stitch']}
        for d in docs['val']:
            name=d['image_id']
            if not d['instances'] or '032001' in name: continue
            maps=predict_maps(model,np.array(Image.open(d['image_path']).convert('RGB')))
            flags=[]
            for k,c in scores.items():
                paths,_=make_formal_tracer(k)(maps)
                im,fr,ep=evaluate_integrity_single(d,paths,s)
                c.update(dict(complete=im['complete'],multi=sum(r['multi']>=2 for r in fr),
                              dup=sum(r['duplicate']>=12 for r in fr),ep_hit=sum(x<=4 for x in ep),branches=im['branches']))
                flags.append(set(range(im['instances']))-{r['i'] for r in fr if r['best']<.9})
                if '063014' in name:
                    hit=cKDTree(cloud(paths)).query(gt(d)[0][2])[0]<=4
                    wall.append(dict(seed=s,mode=k,lower_140=hit[450:590].sum(),bend_78=hit[590:668].sum()))
            a,b=flags
            for i in sorted(a^b):
                changes.append(dict(seed=s,image=name,index=i,instance_id=d['instances'][i]['instance_id'],M0=int(i in a),M2=int(i in b)))
        for k,c in scores.items():
            r=next(r for r in ref if r['mode']==k and int(r['seed'])==s)
            assert all(int(r[h])==n for h,n in c.items())
    save('changes',changes);save('wall',wall)
    print('Verified M0 and M2. Gains/losses:',sum(r['M2'] for r in changes),sum(r['M0'] for r in changes))

def audit(docs):
    rows=[]
    for s in range(3):
        histories=[json.loads(line) for line in (base/f'seed{s}/full_mask/fine_history.jsonl').read_text().splitlines()]
        for d in docs['train']:
            if d['image_id'] not in ('20240519_033015_2_0_2_1','20240519_040014_2_0_2_1'):continue
            g=gt(d)[0][2]
            crops=[r['crop'] for h in histories for r in h['inputs'] if r['image_id']==d['image_id']]
            assert len(crops)==200 and crops[:100]==crops[100:]
            for z in [256,384,512]:
                both=0
                for x,y,w,h in crops:
                    x=np.clip(x+128-z//2,0,d['width']-z);y=np.clip(y+128-z//2,0,d['height']-z)
                    ok=(g[:,0]>=x)&(g[:,0]<x+z)&(g[:,1]>=y)&(g[:,1]<y+z)
                    both+=int(sum(ok&(g[:,1]<300))>=40 and sum(ok&(g[:,1]>450))>=40)
                rows.append(dict(seed=s,image=d['image_id'],size=z,presentations=len(crops),both=both))
    save('crops',rows)
    for z in [256,384,512]:print(z,sum(r['both'] for r in rows if r['size']==z))
if __name__=='__main__':
    docs=load_documents()[0];audit(docs);compare(docs)
