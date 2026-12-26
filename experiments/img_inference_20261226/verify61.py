from pathlib import Path
import csv,hashlib,json
from PIL import Image
o=Path(__file__).resolve().parent
r=o.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
inv=o.parent/'img_audit_20261226/img_inventory.csv'
rows=[a for a in csv.DictReader(inv.open(encoding='utf-8-sig')) if not a['duplicate_of']]
assert len(rows)==61 and len(set(a['pixel_sha256'] for a in rows))==61
head=o.parent/'fair_assoc_20261226/L40/train.pkl'
for name in ['B0','C0','L4']:
    d=json.loads((o/f'{name}.json').read_text(encoding='utf8'))
    assert d['weights']==sha(Path(d['path'])) and d['head']==sha(head) and d['inventory']==sha(inv)
files=[inv,head]
for folder in [o,r/'PowerLine-Curve-Detection',o.parent/'short_cross_20261226',o.parent/'assoc_rescue_20261226',o.parent/'fair_assoc_20261226']:
    files.extend(folder.glob('*.py'))
for ext in ['*.csv','*.html','*.js','*.cjs','*.md','*.jpg','B0.json','C0.json','L4.json','grids/*.jpg','pred/*.json','data/*.js','rgb/*.png']:
    files.extend(o.glob(ext))
for i,a in enumerate(rows,1):
    key=f'{i:02}'
    files.append(r/a['file'])
    im=Image.open(o/f'rgb/{key}.png')
    assert hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()==a['pixel_sha256']
    Image.open(o/f'grids/{key}.jpg').load()
    script=(o/f'data/{key}.js').read_text()
    assert script.startswith(f'show({i},')
    rec=json.loads(script.split(',',1)[1][:-1])
    for j,tag in enumerate(['native','864']):
        size=list(im.size) if j==0 else [round(t*864/max(im.size)) for t in im.size]
        for k,m in enumerate(['B0','C0','L4','A']):
            raw=json.loads((o/f"pred/{key}_{tag}_{'L4' if m=='A' else m}.json").read_text())
            assert rec[j*4+k]==dict(raw[m],size=size) and size==raw['size']
assert len(list((o/'pred').glob('*.json')))==366
assert len(list(csv.DictReader((o/'probe.csv').open())))==96
hashes={str(p.relative_to(r)):sha(p) for p in files}
(o/'checksums.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=1),encoding='utf8')
info=dict(unique=61,seed=0,forward=366,panels=488,grids=61,hashes=len(hashes),sha256=sha(o/'checksums.json'))
(o/'complete.json').write_text(json.dumps(info,indent=2))
print(info)
