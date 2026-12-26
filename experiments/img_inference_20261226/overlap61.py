"""Directional overlap between two predictions, not accuracy."""
from pathlib import Path
import numpy as np,cv2,json,csv
o=Path(__file__).resolve().parent
def mask(d,size):
    m=np.zeros(size[::-1],np.uint8)
    for g in d['groups']:
        for p in g:
            pts=np.rint((np.array(p)+.5)*size/d['size']-.5).astype(np.int32)
            cv2.polylines(m,[pts],False,1)
    return m.astype(bool)
def within(a,b):
    if not b.any():return 0
    return int(np.sum(a & (cv2.distanceTransform((~b).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)<=4)))
rows=[]
for i in range(1,62):
    rec=json.loads((o/f'data/{i:02}.js').read_text().split(',',1)[1][:-1])
    for j,m in enumerate(['B0','C0','L4','A']):
        a,b=[mask(d,rec[4]['size']) for d in [rec[j],rec[j+4]]]
        rows.append([i,'field' if i<=40 else 'close',m,int(a.sum()),int(b.sum()),within(a,b),within(b,a)])
with (o/'overlap.csv').open('w',newline='') as f:
    csv.writer(f).writerows([['id','category','model','native_pixels','scaled_pixels','native_near_scaled','scaled_near_native'],*rows])
for cat in ['field','close']:
    for m in ['B0','C0','L4','A']:
        a,b,ab,ba=np.sum([r[3:] for r in rows if r[1:3]==[cat,m]],axis=0)
        print(cat,m,round(100*ab/a,1),round(100*ba/b,1))

