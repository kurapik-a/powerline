"""Local review journal. All dataset routes use allowlisted train/val assets only."""
import argparse, csv, hashlib, io, json, os, secrets, sqlite3, threading, webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen
from PIL import Image
import revisions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'transmission_line_dataset_v1_20261024'
VOC = DATA / 'VOCdevkit/VOC2007'
EXP = ROOT / 'experiments'
M2 = EXP / 'm2_goldv1_20261025_v3'
BASE = EXP / 'fullmask_reviewed_v1'
SAVE = ROOT / 'review_records_v1'
STATUS = ['未复核','通过','需修订','待确认']
TOKEN = secrets.token_hex(24)
LOCK = threading.RLock()

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def ids(p,n):
    a=p.read_text(encoding='utf-8-sig').split()
    if len(set(a))!=n or len(a)!=n or any(not i.replace('_','').isalnum() for i in a):
        raise ValueError(f'清单异常 {p}')
    return set(a)

def check(ok,msg):
    if not ok: raise ValueError(msg)

def catalog():
    splits=VOC/'ImageSets/Segmentation'
    tr=ids(splits/'train.txt',1492)
    va=ids(splits/'val.txt',320)
    t=ids(M2/'train.txt',64)
    v=ids(M2/'val.txt',22)
    check(t<=tr and v<=va and not tr&va,'划分不符')
    frozen=read(BASE/'manifest.json')
    pool={r['image_id']:r for r in frozen['pool']}
    check(set(pool)==tr and len(frozen['pool'])==1492 and set(frozen['control_ids'])==t,'B0-Full 清单不符')
    checks=read(M2/'artifact_sha256.json')
    hist=EXP/'fullmask_20261109'
    audit={r['image_id']:r for r in read(hist/'audit_rows.json')}
    alt={r['image_id']:ROOT/r['alternative'] for r in read(hist/'conflict_mask_comparison.json')['rows']}
    items={}; files={}
    priorities=['20240519_063014_2_0_2_1','20240518_183215_2_0_2_1','20240519_033015_2_0_2_1','20240519_040014_2_0_2_1']
    def order(i):return (priorities.index(i) if i in priorities else 5,i)
    def mask_order(i):
        r=pool[i]
        return (0 if r['mask_conflict'] and not r['reviewed'] else 1 if r['empty'] else 2 if r['reviewed'] else 3 if audit[i]['foreground_fraction']>.1 else 4,i)
    for phase,seq in [('fine',sorted(v,key=order)+sorted(t,key=order)),('mask',sorted(tr,key=mask_order))]:
        for n,i in enumerate(seq,1):
            key=phase+'-'+i
            rgb=VOC/'JPEGImages'/(i+'.jpg')
            a=VOC/'SegmentationClass'/(i+'.png')
            assets={'rgb':rgb}
            item=dict(key=key,id=i,phase=phase,no=n,split='val' if i in v else 'train',tags=[])
            if phase=='fine':
                rel='labels_train_val/'+i+'.json'
                p=M2/rel
                check(digest(p.read_bytes())==checks[rel],f'精标校验失败 {i}')
                d=read(p)
                check(d['split']==item['split'] and d['image_id']==i,'精标与清单不符')
                item.update(lines=[dict(id=str(ins['instance_id']),parts=[dict(id=f['fragment_id'],xy=f['polyline_xy']) for f in ins['fragments']]) for ins in d['instances']])
                if not item['lines']:item['tags'].append('精标为空')
                item['source']=rel
                item['sha']=checks[rel]
                if i in v:
                    pred=BASE/'seed0/full_mask/val/predictions'/(i+'.json')
                    if pred.is_file():assets['pred']=pred
            else:
                r=pool[i]
                choice=r['reviewed'] or 'A'
                item['choice']=choice
                if r['mask_conflict']:
                    b=alt[i]
                    check(b.resolve().parent==(DATA/'annotation_conflicts'/i).resolve() and b.suffix=='.png',i)
                    assets['other']=a if choice=='B' else b
                    item['tags'].append('已选 '+choice if r['reviewed'] else '历史冲突')
                if r['empty']:item['tags'].append('已确认空图')
                if audit[i]['foreground_fraction']>.1:item['tags'].append('前景占比高')
                p=alt[i] if choice=='B' else a
                check(p.name==Path(r['mask_path']).name and rgb.name==Path(r['image_path']).name,i)
                item['source']=str(p.relative_to(DATA))
                item['sha']=r['mask_sha256']
                if 'other' in assets:item['otherSha']=digest(assets['other'].read_bytes())
            assets['mask']=alt[i] if i in tr and pool[i]['reviewed']=='B' else a
            if phase=='mask':check(assets['mask']==p,i)
            item['rgbSha']=pool[i]['image_sha256'] if i in tr else digest(rgb.read_bytes())
            item['maskSha']=pool[i]['mask_sha256'] if i in tr else digest(a.read_bytes())
            item['assets']=list(assets)
            items[key]=item;files[key]=assets
    return items,files

def asset(key,name):
    item=ITEMS[key]
    if name=='edited':
        info=latest(key)
        p=DIR/info['file']
        if item['phase']=='fine':
            return json.dumps(revisions.as_lines(read(p))).encode(),'application/json'
    else:p=FILES[key][name]
    raw=p.read_bytes()
    if name=='pred':return raw,'application/json'
    if name!='edited':check(digest(raw)==item[name+'Sha'],'文件已改变，请核对版本')
    if name=='rgb':return raw,'image/jpeg'
    with Image.open(io.BytesIO(raw)) as im:
        check(im.mode in ('L','P','1') and all(c in (0,1,255) for _,c in im.getcolors()),'Mask 格式异常')
        alpha=Image.frombytes('L',im.size,im.tobytes()).point(lambda x:255 if x else 0) if im.mode!='1' else im.convert('L')
        pic=Image.new('RGBA',im.size,(0,245,201,255))
        pic.putalpha(alpha)
        buf=io.BytesIO();pic.save(buf,format='PNG')
        return buf.getvalue(),'image/png'

def init(folder):
    global DB, DIR
    DIR=folder;DIR.mkdir(exist_ok=True)
    DB=sqlite3.connect(DIR/'reviews.sqlite3',check_same_thread=False)
    DB.execute('CREATE TABLE IF NOT EXISTS journal (rev INTEGER PRIMARY KEY AUTOINCREMENT, k TEXT, body TEXT)')
    DB.execute('CREATE INDEX IF NOT EXISTS by_key ON journal(k,rev)')
    DB.execute('CREATE TABLE IF NOT EXISTS edits (seq INTEGER PRIMARY KEY, k TEXT, body TEXT)')
    DB.execute('CREATE INDEX IF NOT EXISTS edit_key ON edits(k,seq)')
    DB.commit()

def latest(key):
    row=DB.execute('SELECT body FROM edits WHERE k=? ORDER BY seq DESC LIMIT 1',(key,)).fetchone()
    return json.loads(row[0]) if row else {}

def revised():
    return {k:json.loads(b) for k,b in DB.execute('SELECT k,body FROM edits WHERE seq IN (SELECT max(seq) FROM edits GROUP BY k)')}

def edit(data):
    k=data['key'];item=ITEMS[k]
    check(data['parent']==latest(k).get('id'),'另一个窗口已修订，请重新加载')
    previous=state().get(k,{})
    check(previous.get('rev',0)==data['rev'],'该图片的复核记录已更新，请刷新')
    check(data['sha']==item['sha'],'原件版本不一致')
    source=M2/item['source'] if item['phase']=='fine' else FILES[k]['mask']
    check(digest(source.read_bytes())==item['sha'],'原件校验不符')
    doc=read(source) if item['phase']=='fine' else None
    info=revisions.create(DIR,item,FILES[k],doc,data)
    with DB:
        DB.execute('INSERT INTO edits(k,body) VALUES (?,?)',(k,json.dumps(info)))
        body=dict(status='未复核',tags=[],note='',lineNotes={},pins=[],choice='')
        body.update(previous)
        body.pop('rev',None)
        body.update(status='未复核',sha=item['sha'],updated=info['created'],labelVersion=info['id'])
        rev=DB.execute('INSERT INTO journal(k,body) VALUES (?,?)',(k,json.dumps(body,ensure_ascii=False))).lastrowid
    return dict(edit=info,record=dict(body,rev=rev))

def state():
    return {k:dict(json.loads(b),rev=r) for r,k,b in DB.execute('SELECT rev,k,body FROM journal WHERE rev IN (SELECT max(rev) FROM journal GROUP BY k) ORDER BY rev')}

def record(data):
    k=data['key'];item=ITEMS[k]
    last=DB.execute('SELECT max(rev) FROM journal WHERE k=?',(k,)).fetchone()[0] or 0
    check(last==data['rev'],'有其他窗口已保存，请先复制备注再刷新')
    check(data['sha']==item['sha'],'标签版本不一致')
    body={f:data[f] for f in ('status','note','tags','pins','lineNotes','choice')}
    check(body['status'] in STATUS and isinstance(body['note'],str) and len(body['note'])<=5000,'记录不完整')
    check(body['choice'] in (['','A','B','均需修订','无法确定'] if 'other' in item['assets'] else ['']),'无效版本')
    check(isinstance(body['tags'],list) and all(isinstance(x,str) and len(x)<50 for x in body['tags']),'问题类型异常')
    check(isinstance(body['pins'],list) and len(body['pins'])<=100 and all(len(p)==2 and all(type(x)==int and 0<=x<10000 for x in p) for p in body['pins']),'标记异常')
    check(isinstance(body['lineNotes'],dict) and all(i.isdigit() and len(i)<=12 and isinstance(v,str) and len(v)<=2000 for i,v in body['lineNotes'].items()),'实例记录异常')
    check(data.get('labelVersion')==latest(k).get('id'),'标签版本已更新，请刷新')
    body['labelVersion']=data.get('labelVersion')
    body.update(sha=item['sha'],updated=datetime.now().astimezone().isoformat(timespec='seconds'))
    with DB:
        rev=DB.execute('INSERT INTO journal(k,body) VALUES (?,?)',(k,json.dumps(body,ensure_ascii=False))).lastrowid
    return dict(body,rev=rev)

def export():
    folder=DIR/'exports'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    records=state()
    rows=[]
    for k,item in ITEMS.items():
        row={x:y for x,y in item.items() if x not in ('lines','assets','tags','choice')}
        row.update(sourceTags=item['tags'],baseline=item.get('choice',''),status=STATUS[0])
        row.update(records.get(k,{}))
        row['revisionFile']=latest(k).get('file','')
        rows.append(row)
    (folder/'全部记录.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    keys='phase no split id status tags note lineNotes pins baseline choice sourceTags updated rev source sha revisionFile'.split()
    for name,subset in [('全部记录',rows),('需跟进',[r for r in rows if r['status'] in STATUS[2:]])]:
        with (folder/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow('阶段 序号 划分 图像ID 状态 问题 说明 逐根意见 坐标 基线版本 建议版本 历史信息 时间 修订号 来源 哈希 修订文件'.split())
            def cell(x):
                if type(x) in (dict,list):return json.dumps(x,ensure_ascii=False)
                return "'"+x if isinstance(x,str) and x.lstrip().startswith(('=','+','-','@')) else x
            for r in subset:w.writerow([cell(r.get(k,'')) for k in keys])
    return str(folder)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,obj,kind='application/json',code=200):
        raw=obj if isinstance(obj,bytes) else json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(code);self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    def do_GET(self):
        if self.headers.get('Host')!=self.server.addr:return self.send_error(403)
        try:
            if self.path=='/':return self.send((HERE/'index.html').read_bytes(),'text/html; charset=utf-8')
            if self.path=='/editor.js':return self.send((HERE/'editor.js').read_bytes(),'text/javascript; charset=utf-8')
            if self.path=='/health':return self.send({'project':str(ROOT),'app':'unified-v1','sandbox':DIR!=SAVE})
            if self.path=='/data':
                with LOCK:return self.send(dict(items=list(ITEMS.values()),records=state(),edits=revised(),token=TOKEN,dir=str(DIR)))
            if self.path.startswith('/asset/'):
                _,_,key,name=self.path.split('/')
                return self.send(*asset(key,name))
            self.send_error(404)
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as e:self.send({'error':str(e)},code=404)
    def do_POST(self):
        if (self.headers.get('Host')!=self.server.addr or self.headers.get('X-Review')!=TOKEN or
            self.headers.get('Origin')!='http://'+self.server.addr):return self.send_error(403)
        try:
            n=int(self.headers['Content-Length']);check(0<n<(4000000 if self.path=='/edit' else 200000),'请求过大')
            data=json.loads(self.rfile.read(n))
            with LOCK:
                if self.path=='/record':return self.send(record(data))
                if self.path=='/edit':return self.send(edit(data))
                if self.path=='/export':return self.send(dict(folder=export()))
            self.send_error(404)
        except Exception as e:self.send(dict(error=str(e)),code=409)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--open',action='store_true')
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--sandbox',action='store_true')
    args=ap.parse_args()
    port=3187 if args.sandbox else 3186
    url=f'http://127.0.0.1:{port}/'
    if args.open:
        try:
            with urlopen(url+'health',timeout=1) as res:health=json.load(res)
        except OSError:health=None
        if health==dict(project=str(ROOT),app='unified-v1',sandbox=args.sandbox):
            webbrowser.open(url);raise SystemExit
    ITEMS,FILES=catalog()
    if args.check:
        for key,files in FILES.items():
            dim=None
            for name in files:
                raw,_=asset(key,name)
                if name=='pred':json.loads(raw);continue
                im=Image.open(io.BytesIO(raw));im.load()
                if dim is None:dim=im.size
                check(im.size==dim,key)
        print('OK',len(ITEMS),sum(len(x) for x in FILES.values()));raise SystemExit
    http=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    http.addr=f'127.0.0.1:{port}'
    if args.sandbox:
        (ROOT/'work').mkdir(exist_ok=True)
        init(ROOT/'work'/('review_qa_'+secrets.token_hex(5)))
    else:init(SAVE)
    print(url,flush=True)
    if args.open:webbrowser.open(url)
    http.serve_forever()
