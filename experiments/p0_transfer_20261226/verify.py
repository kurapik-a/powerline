import json,hashlib,csv,ast
from pathlib import Path
O=Path(__file__).resolve().parent
R=O.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(f):return list(csv.DictReader((O/f).open(encoding='utf-8-sig')))
for p in O.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
for s in range(3):
    base,v2=[read(O/f'{a}{s}.json') for a in ['base','v2']]
    assert base['folds']==v2['folds'] and len(set(sum(v2['folds'],[])))==64
    for a,q in [('base',base),('v2',v2)]:
        assert sha(Path(q['path']))==q['weight'] and sha(O/f'cache/{a}{s}/fit.pkl')==q['fit']
        assert len(list((O/f'cache/final_{a}{s}').glob('*.pkl')))==90
        assert len(rows(f'ada_{a}{s}_result.csv'))==101
fit=read(O/'ttfit.json')
logs=[json.loads(r) for r in (O/'ttfit.jsonl').read_text().splitlines()]
assert len(logs)==362 and sum(x['skip'] for x in logs)==0
assert sha(O/'transfer.pt')==fit['final'] and fit['manifest']==sha(O/'ttmanifest.json')
m=read(O/'ttmanifest.json')
assert [len(m[k]) for k in ['train','val','test']]==[905,109,220]
for a,b in [('train','test'),('train','val'),('val','test')]:
    assert not {r['sha'] for r in m[a]}&{r['sha'] for r in m[b]}
for s,k in [('val',109),('test',220)]:
    pairs=[rows(f'tt_{s}_{name}.csv') for name in ['init','transfer']]
    assert len(set(r['id'] for r in pairs[0]))==k
    assert [(r['id'],r['bright'],r['dark'],r['n_gt_skel']) for r in pairs[0]]==[(r['id'],r['bright'],r['dark'],r['n_gt_skel']) for r in pairs[1]]
assert len(rows('old_edges_repaired.csv'))==626
assert len(rows('per_seed.csv'))==468
files=[p for p in O.iterdir() if p.is_file() and p.name not in ['checksums.json','complete.json']]
files.extend((R/'_external_datasets'/('ttpla_'+s)/('annotations.json' if s=='test' else 'records.json')) for s in ['train','val','test'])
files.extend(R/f for f in ['PowerLine-Curve-Detection/bv_physcat_v3_graph.py','experiments/short_cross_20261226/paired.py','experiments/ext_val15_prep_20261226/ext_val11_manifest.json','experiments/ext_val15_prep_20261226/eval_ext_val15.py','experiments/fair_assoc_20261226/metrics.py','experiments/c2f_corridor_img61_20261226/run_c2f61.py','experiments/ttpla_zeroshot_20261226/eval_ttpla_zeroshot.py'])
(O/'checksums.json').write_text(json.dumps({str(p.relative_to(R)):sha(p) for p in files},ensure_ascii=False,indent=1),encoding='utf8')
info=dict(commit='a6ac76d',weight_pairs=3,cases=540,policies=13,ext_replay_links=313,ttpla_split=[905,109,220],transfer_steps=362,skips=0,checksums=len(files),sha256=sha(O/'checksums.json'),private_test14='sealed')
(O/'complete.json').write_text(json.dumps(info,indent=1))
print(info)
