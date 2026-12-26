from pathlib import Path
from PIL import Image
import csv,hashlib
o=Path(__file__).resolve().parent
(o/'rgb').mkdir(exist_ok=True)
rows=[r for r in csv.DictReader((o.parent/'img_audit_20261226/img_inventory.csv').open(encoding='utf-8-sig')) if not r['duplicate_of']]
for i,r in enumerate(rows,1):
    im=Image.open(o.parents[1]/r['file']).convert('RGB')
    assert hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()==r['pixel_sha256']
    im.save(o/f'rgb/{i:02}.png',compress_level=1)

