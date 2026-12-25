from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from urllib.parse import urlparse,parse_qs
import json,argparse,datetime,shutil,webbrowser,threading,math
from curve_core import refit_document

def run(root,port,open_browser=False):
    root=Path(root).resolve();review=root/'review100';samples=json.loads((review/'selection.json').read_text(encoding='utf-8'));ids={r['id'] for r in samples}
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*a,**k):super().__init__(*a,directory=str(root),**k)
        def log_message(self,*a):pass
        def send_json(self,status,obj):
            data=json.dumps(obj,ensure_ascii=False).encode('utf-8');self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            p=urlparse(self.path)
            if p.path=='/api/samples':
                result=[]
                for s in samples:
                    doc=json.loads((review/'annotations'/(s['id']+'.json')).read_text(encoding='utf-8'));result.append(s|{'review_status':doc['review_status'],'training_ready':doc['training_ready']})
                return self.send_json(200,result)
            if p.path=='/api/annotation':
                id=parse_qs(p.query).get('id',[''])[0]
                if id not in ids:return self.send_json(404,{'error':'Unknown image ID'})
                return self.send_json(200,json.loads((review/'annotations'/(id+'.json')).read_text(encoding='utf-8')))
            if p.path=='/':self.path='/review100/reviewer.html'
            return super().do_GET()
        def do_POST(self):
            try:
                origin=self.headers.get('Origin')
                if origin and origin!=f'http://{self.headers.get("Host")}':raise ValueError('Cross-origin request rejected')
                if self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('JSON required')
                length=int(self.headers.get('Content-Length',0))
                if not 0<length<8000000:raise ValueError('Invalid request size')
                doc=json.loads(self.rfile.read(length));id=doc.get('image_id')
                if id not in ids:raise ValueError('Unknown image ID')
                base=json.loads((review/'annotations'/(id+'.json')).read_text(encoding='utf-8'))
                curves=doc.get('curves',[])
                if not isinstance(curves,list) or len(curves)>300:raise ValueError('Invalid curves')
                seen=set()
                for c in curves:
                    if not isinstance(c.get('candidate_id'),str) or c['candidate_id'] in seen:raise ValueError('Candidate IDs must be unique')
                    seen.add(c['candidate_id']);points=c.get('centerline')
                    if not isinstance(points,list) or not 2<=len(points)<=10000:raise ValueError('Each curve needs at least two points')
                    for pt in points:
                        if len(pt)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in pt):raise ValueError('Non-finite coordinate')
                        if not 0<=pt[0]<=base['width']-1 or not 0<=pt[1]<=base['height']-1:raise ValueError('Coordinate outside image')
                    inst=c.get('physical_instance_id')
                    if inst is not None and not isinstance(inst,(str,int)):raise ValueError('Invalid instance ID')
                    if c.get('status') not in ['needs_review','accepted','corrected']:c['status']='needs_review'
                base['curves']=curves;base['notes']=str(doc.get('notes',''))[:10000];base['complete_instance_annotation']=bool(doc.get('complete_instance_annotation',False))
                base['review_status']='reviewed' if doc.get('review_status')=='reviewed' else 'unreviewed'
                base=refit_document(base)
                base['training_ready']=bool(base['review_status']=='reviewed' and base['complete_instance_annotation'] and all(c.get('physical_instance_id') not in [None,''] and c.get('status') in ['accepted','corrected'] for c in curves))
                if self.path=='/api/refit':return self.send_json(200,base)
                if self.path!='/api/save':return self.send_json(404,{'error':'Unknown endpoint'})
                stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');backup=review/'backups'/id;backup.mkdir(parents=True,exist_ok=True);shutil.copy2(review/'annotations'/(id+'.json'),backup/(stamp+'.json'))
                base['last_saved_at']=datetime.datetime.now().astimezone().isoformat()
                def write(folder,data):
                    p=review/folder/(id+'.json');temp=p.with_suffix('.json.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(p)
                write('annotations',base)
                write('centerlines',{k:v for k,v in base.items() if k!='curves'}|{'curves':[{k:v for k,v in c.items() if k!='bezier_segments'} for c in curves]})
                write('bezier',{k:v for k,v in base.items() if k not in ['curves','unresolved']}|{'curves':[{k:v for k,v in c.items() if k!='centerline'} for c in curves]})
                write('labelme',{'version':'5.0.0','flags':{'unreviewed':base['review_status']!='reviewed'},'shapes':[{'label':str(c.get('physical_instance_id') or c['candidate_id']),'points':c['centerline'],'group_id':None,'description':c['candidate_id'],'shape_type':'linestrip','flags':{'needs_review':c['status']=='needs_review'}} for c in curves],'imagePath':f'../../VOCdevkit/VOC2007/JPEGImages/{id}.jpg','imageData':None,'imageHeight':base['height'],'imageWidth':base['width']})
                return self.send_json(200,base)
            except Exception as e:return self.send_json(400,{'error':str(e)})
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);actual=server.server_address[1];url=f'http://127.0.0.1:{actual}/';print(url,flush=True)
    (review/'server_url.txt').write_text(url,encoding='utf-8')
    if open_browser:threading.Timer(.5,lambda:webbrowser.open(url)).start()
    server.serve_forever()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default=str(Path(__file__).resolve().parents[1]));ap.add_argument('--port',type=int,default=8765);ap.add_argument('--open',action='store_true');args=ap.parse_args();run(args.root,args.port,args.open)
