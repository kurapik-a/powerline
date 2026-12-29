"""Serial GPU inference with concurrent CPU-only, lossless threshold sweeps."""
import grid as g
import sys,time,subprocess,hashlib,datetime
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def freeze():
    arms={}
    for a in g.ARMS:
        best=g.select(a)
        assert best is not None
        first=g.read(g.L/a/'grid_02.json')
        old=dict(g.choose(first,'f1'))
        ib=g.choose(first,'iou')
        old.update(iou_score=ib['score'],iou_pixel=ib['pixel'],max_iou=ib['iou'])
        for r in [old,best]:
            r['weight']=sha(g.path(a,r['epoch']))
        arms[a]=dict(short=old,selected=best,curve=sha(g.L/a/'curve.csv'),grid=sha(g.L/a/'grid.csv'))
    files=['实验方案.md','extend.py','predict.py','grid.py','validate.py','locked.py','plan.json']
    att=dict(arms=arms,source={k:sha(g.L/k) for k in files},manifest=sha(g.P/'ttmanifest.json'),
             parent=sha(g.B/'checksums.json'),seed=0)
    f=g.L/'freeze.json'
    if f.exists():
        check=g.read(f);check.pop('created')
        assert att==check
    else:
        att['created']=datetime.datetime.now().astimezone().isoformat()
        g.dump(f,att)
    print('locked',sha(f),flush=True)

def run():
    assert all((g.L/a/'train.json').exists() for a in g.ARMS)
    proc=None if '--cached' in sys.argv else subprocess.Popen([sys.executable,'-u',str(g.L/'predict.py')])
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=7) as pool:
        for a in g.ARMS:
            for ep in g.EPOCHS:
                f=g.tag(a,ep)/'ready.json'
                while not f.exists():
                    if proc is not None and proc.poll() is not None and not f.exists():raise RuntimeError((a,ep,proc.returncode))
                    if time.monotonic()-start>1200:raise TimeoutError(f)
                    time.sleep(1)
                check=g.read(f)
                assert check['weight']==sha(g.path(a,ep)) and check['source']==sha(g.L/'predict.py')
                assert check['grid']==[list(p) for p in g.points(a)]
                if not (g.L/a/f'grid_{ep:02}.json').exists():g.scan(pool,a,ep)
                g.select(a)
    if proc is not None:assert proc.wait()==0
    freeze()

if __name__=='__main__':run()

