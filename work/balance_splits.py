from prepare_dataset import DEST,SEED,dump,csvwrite
import numpy as np,json,collections
manifest=json.loads((DEST/'audit/manifest.json').read_text(encoding='utf-8'));groups=collections.defaultdict(list)
for r in manifest:groups[r['group_id']].append(r)
groups=sorted(groups.values(),key=lambda g:(-len(g),g[0]['id']));rng=np.random.default_rng(SEED);N=len(manifest);target=np.array([.7,.15,.15])*N;counts=np.zeros(3,dtype=int);names=['train','val','test']
for g in groups:
    costs=[]
    for sp in range(3):
        c=counts.copy();c[sp]+=len(g);costs.append(float(np.sum((c-target)**2/target))+float(rng.uniform(0,1e-8)))
    k=int(np.argmin(costs));counts[k]+=len(g)
    for r in g:r['split']=names[k]
byid={r['id']:r for r in manifest};voc=DEST/'VOCdevkit/VOC2007'
for name in names+['trainval']:
    ids=[r['id'] for r in manifest if r['split']==name or (name=='trainval' and r['split'] in ['train','val'])]
    (voc/'ImageSets/Segmentation'/(name+'.txt')).write_text('\n'.join(ids)+'\n',encoding='utf-8')
dump(DEST/'audit/manifest.json',manifest)
csvwrite(DEST/'audit/split_manifest.csv',[{k:r[k] for k in ['id','split','group_id','mask_conflict','appearance_cluster']} for r in manifest])
selected=json.loads((DEST/'review100/selection.json').read_text(encoding='utf-8'))
for s in selected:s['split']=byid[s['id']]['split']
dump(DEST/'review100/selection.json',selected);csvwrite(DEST/'review100/selection.csv',selected)
summary=json.loads((DEST/'audit/preparation_summary.json').read_text(encoding='utf-8'));summary['actual_split_counts']=dict(zip(names,map(int,counts)));summary['selection_split_counts']=dict(collections.Counter(s['split'] for s in selected));summary['split_assignment']='Largest groups first, normalized squared count deviation, seeded random tie-breaking; approximate 70/15/15.'
dump(DEST/'audit/preparation_summary.json',summary)
assert all(len({r['split'] for r in g})==1 for g in groups)
print(summary['actual_split_counts'],summary['selection_split_counts'])
