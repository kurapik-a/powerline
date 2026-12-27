from pathlib import Path
import json,hashlib,cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
from skimage.morphology import skeletonize
from PIL import Image
O=Path(__file__).resolve().parent
R=O.parents[1];C=O/'ttcache'
cv2.setNumThreads(1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def index():
    table={}
    for split in ('train','val','test'):
        z=R/'_external_datasets'/('ttpla_'+split)
        for rec in json.loads((z/('annotations.json' if split=='test' else 'records.json')).read_text()):
            path=z/'images'/rec['file_name'] if split=='test' else z/f"{rec['image_id']:05d}.jpg"
            key=Path(rec.get('orig_file_name',rec['file_name'])).stem
            assert key not in table
            table[key]=dict(rec,path=str(path.relative_to(R)),key=key,mirror=split)
    assert len(table)==1242
    out={s:[table[Path(t).stem] for t in (O/(s+'.txt')).read_text().splitlines()] for s in ['train','val','test']}
    assert [len(v) for v in out.values()]==[905,109,220]
    assert len({a['key'] for v in out.values() for a in v})==1234
    return out
def prep(r):
    p=R/r['path'];h=sha(p)
    assert h==r.get('sha256',h)
    im=Image.open(p).convert('RGB')
    assert im.size==(3840,2160)
    rgb=np.array(im.resize((864,486),Image.Resampling.BICUBIC))
    mask=np.zeros((486,864),np.uint8);void=mask.copy()
    for cat,poly in zip(r['annotations']['category_id'],r['annotations']['segmentation']):
        if cat in [1,5] and len(poly)>=6:
            cv2.fillPoly(mask if cat==1 else void,[np.rint(np.array(poly).reshape(-1,2)*.225).astype(np.int32)],1)
    sk=skeletonize(mask>0).astype(np.uint8)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('float32')
    diff=gray-cv2.blur(gray,(15,15))
    z=diff[(sk>0)&(void==0)]
    np.save(C/(r['key']+'.npy'),np.dstack([rgb,mask,void,sk]))
    return dict(key=r['key'],mirror=r['mirror'],sha=h,bright=int((z>5).sum()),dark=int((z< -5).sum()),all=len(z))
if __name__=='__main__':
    C.mkdir(exist_ok=True)
    data=index()
    out={}
    with ThreadPoolExecutor(4) as pool:
        for s,rs in data.items():
            out[s]=list(pool.map(prep,rs))
            print(s,len(rs),[sum(x[k] for x in out[s]) for k in ['bright','dark','all']],flush=True)
    for a,b in [('train','test'),('train','val'),('test','val')]:
        assert not {r['sha'] for r in out[a]}&{r['sha'] for r in out[b]}
    (O/'ttmanifest.json').write_text(json.dumps(out,indent=1))
