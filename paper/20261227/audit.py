"""Offline-only checks for the 2026-12-27 internal outline. No training modules."""
from pathlib import Path
import csv, re, json, hashlib, statistics, os
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import torch
root=Path(__file__).resolve().parent
project=root.parents[1]
ex=project/'experiments'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
out=[]
for i in range(3):
    d=ex/'mixed_domains_v2_20261226/D1_long_anchor'/f'seed{i}'
    assert sha(d/'final.pt')==json.loads((d/'train_summary.json').read_text())['final_weight_sha256']
    s=torch.load(d/'final.pt',weights_only=True,map_location='cpu')
    for mod,n in zip(['sgf_half','sgf_full','strip_half','strip_full'],[4656,1176,8736,1952]):
        total=sum(t.numel() for k,t in s.items() if k.startswith(mod+'.') and 'mask_' not in k)
        assert n==total
        tag=mod+('.gamma' if 'strip' in mod else '.gate_conv.weight')
        out.append([i,mod,total,tag,round(float(s[tag].abs().mean()),7)])
with (root/'weights.csv').open('w',encoding='utf8',newline='') as f:
    csv.writer(f).writerows([['seed','module','registered_parameters','sample_tensor','mean_abs'],*out])
d=ex/'pre_unseal_benchmarks_20261227'
def table(filename):
    with (d/filename).open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if r['arm']=='D1_long_anchor']
rows=table('d1_ttpla_assoc_per_seed.csv')
for rec in table('d1_vs_d4b_ttpla_assoc_summary.csv'):
    for k in ['mean_instances_per_img','segmAP','bboxAP','skel_f1_4']:
        data=[]
        for seed in range(3):
            t={r['mode']:float(r[k]) for r in rows if r['seed']==str(seed) and r['split']==rec['split']}
            t['delta_anc_minus_raw']=t['anchored']-t['raw_trace']
            data.append(t[rec['mode']])
        for agg,name in [(statistics.mean,'mean'),(statistics.stdev,'std')]:
            assert abs(agg(data)-float(rec[k+'_'+name]))<.00011
sources={}
for md in root.glob('*.md'):
    for path in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf8')):
        if path.startswith('https:'):continue
        f=(root/path).resolve()
        assert f.is_file(),f
        sources[f.relative_to(project).as_posix()]=sha(f)
(root/'source_manifest.json').write_text(json.dumps({'status':'internal draft, author review pending','local_sha256':sources},ensure_ascii=False,indent=2),encoding='utf8')
print('Checked files:',len(sources),'and D1 paired metrics')

