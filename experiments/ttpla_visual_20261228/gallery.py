from pathlib import Path
from PIL import Image
import hashlib,json
v=Path(__file__).resolve().parent
rows=json.loads((v/'index.json').read_text(encoding='utf8'))
assert len(rows)==109 and sum(r['gt']>0 for r in rows)==107
html=(v/'gallery.in').read_text(encoding='utf8').replace('__DATA__',json.dumps(rows))
(v/'index.html').write_text(html,encoding='utf8')
h=hashlib.sha256()
for r in rows:
    for kind in ['rgb','gt','maskmap','seg','mask','yolact','d1','seg_panel','compare_panel']:
        f=v/'views'/r['key']/(kind+'.jpg')
        with Image.open(f) as im:
            im.load()
            assert im.width==(1776 if kind.endswith('_panel') else 864)
        h.update(f.read_bytes())
result=json.loads((v/'audit.json').read_text())
result.update(gallery_sha=hashlib.sha256((v/'index.html').read_bytes()).hexdigest(),views_sha=h.hexdigest(),views=len(rows)*9)
(v/'complete.json').write_text(json.dumps(result,indent=2))
print(result['views'],result['totals'])
