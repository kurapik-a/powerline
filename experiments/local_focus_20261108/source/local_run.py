"""Reproducible local evidence pilot; test geometry is never loaded."""
import json, math, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from local_data import load_documents, LocalStore, build_target, sample_line
from local_model import LocalDetector, batch_tensors, local_loss, predict_maps
from local_graph import candidate_edges, trace_maps, connect_paths
from local_relation import relation_examples, fit_relation
from detection_metrics import score_image, aggregate
from train import protected_hashes
from data import ROOT

OUT=ROOT/'experiments/local_relation_20261107'
def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def seed():
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(4)
def optimizer(m):
    return torch.optim.AdamW([{'params':m.backbone.parameters(),'lr':5e-5},
        {'params':[p for n,p in m.named_parameters() if not n.startswith('backbone.')],'lr':5e-4}],weight_decay=1e-4)
def step(m,opt,scaler,batch):
    m.train();x,t=batch_tensors(batch);opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16): loss,stats=local_loss(m(x),t)
    if not torch.isfinite(loss):raise FloatingPointError(stats)
    scaler.scale(loss).backward();scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);old=scaler.get_scale()
    scaler.step(opt);scaler.update();stats.update(grad_norm=float(norm),skipped=scaler.get_scale()<old)
    return stats
def checks(docs,store):
    p=[np.array([[10.,20.],[40.,20.]]),np.array([[50.,20.],[90.,20.]])]
    maps={'heat':np.ones((1,100,100),np.float32),'embedding':np.zeros((8,100,100),np.float32)}
    e,x=candidate_edges(p,maps);ee,xx=candidate_edges([p[1][::-1],p[0][::-1]],maps)
    assert len(e)==len(ee)==1 and np.allclose(x,xx,atol=1e-6)
    pred,diag=connect_paths(p,maps);assert len(pred)==1 and len(pred[0])==1
    maps['heat'][:]=0;pred,diag=connect_paths(p,maps);assert len(pred)==1 and len(pred[0])==2
    empty={'height':32,'width':32,'instances':[]};target=build_target(empty);assert target['heat'].sum()==0
    synthetic={'height':100,'width':100,'instances':[{'fragments':[{'polyline_xy':[[10,20],[90,20]]}]}]}
    t=build_target(synthetic);m={k:(v[None].astype(np.float32) if k=='heat' else v.astype(np.float32)) for k,v in t.items() if k in ['heat','direction','offset']}
    paths,diag=trace_maps(m);assert len(paths)==1
    ids=json.loads((ROOT/'PowerLine-Curve-Detection/configs/overfit4.json').read_text())['image_ids']
    selected=[next(d for d in docs['train'] if d['image_id']==i) for i in ids]
    rng=np.random.default_rng(0);patches=[store.patch(d,rng,fixed=True) for d in selected]
    seed();model=LocalDetector().cuda();opt=optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    history=[];start=time.time()
    for i in range(300):
        stats=step(model,opt,scaler,patches);history.append(stats)
        if (i+1)%25==0:print('CHECK',i+1,stats,flush=True)
    # Fixed-patch response separation is a debugging diagnostic, not detection accuracy.
    model.eval();x,t=batch_tensors(patches)
    with torch.no_grad():p=model(x)['heat'].sigmoid()[:,0]
    valid=t['valid'].bool();pos=(t['heat']>.8)&valid;neg=(t['heat']<.01)&valid
    result={'steps':300,'seconds':time.time()-start,'history':history,'positive_response':float(p[pos].mean()),
        'background_response':float(p[neg].mean()),'image_ids':ids,'crops':[q['crop'] for q in patches],
        'graph_symmetry_empty_gap_checks':True,'note':'Fixed training patches only, not generalization or instance detection.'}
    dump(OUT/'checks.json',result);torch.save(model.state_dict(),OUT/'checks_model.pt')
    assert result['positive_response']>result['background_response']+.3 and history[-1]['loss']<history[0]['loss']*.7,result
    del model,opt;torch.cuda.empty_cache()
def overlay(doc,pred,path):
    im=Image.open(doc['image_path']).convert('RGB');w,h=im.size;canvas=Image.new('RGB',(3*w,h+24),'white')
    for i in range(3):canvas.paste(im,(i*w,24))
    draw=ImageDraw.Draw(canvas);draw.text((5,4),'Manual | Prediction | Yellow manual / cyan prediction',fill='black')
    truth=[[np.asarray(f['polyline_xy']) for f in ins['fragments']] for ins in doc['instances']]
    colors=['red','lime','cyan','magenta','orange','dodgerblue','yellow']
    for instances,panel in [(truth,0),(pred,1),(truth,2),(pred,2)]:
        for i,ins in enumerate(instances):
            for p in ins:
                color=('yellow' if instances is truth else 'cyan') if panel==2 else colors[i%len(colors)]
                draw.line([(float(x)+panel*w,float(y)+24) for x,y in p],fill=color,width=2 if instances is truth else 1)
    path.parent.mkdir(parents=True,exist_ok=True);canvas.save(path)
def coverage(pred,truth):
    pp=[sample_line(p,1)[0] for ins in pred for p in ins];gg=[sample_line(p,1)[0] for ins in truth for p in ins]
    p=np.concatenate(pp) if pp else np.empty((0,2));g=np.concatenate(gg) if gg else np.empty((0,2))
    return {'pred_points':len(p),'gt_points':len(g),'pred_within4':int((cKDTree(g).query(p)[0]<=4).sum()) if len(g) and len(p) else 0,
            'gt_within4':int((cKDTree(p).query(g)[0]<=4).sum()) if len(g) and len(p) else 0}
def evaluate(model,docs,store,epoch,split='val',head=None):
    folder=OUT/f'epoch_{epoch:03d}';folder.mkdir(exist_ok=True)
    if head is None:
        examples=[]
        for i,d in enumerate(docs['train']):
            maps=predict_maps(model,store.get(d)['rgb']);examples.append(relation_examples(d,maps))
            if (i+1)%16==0:print('RELATION FEATURES',epoch,i+1,flush=True)
        head,info=fit_relation(examples);info['images']=[e[2] for e in examples]
        dump(folder/'relation_training.json',info);torch.save(head.state_dict(),folder/'relation.pt')
    rows={'geometry':[],'learned':[]};conditional=[]
    for i,d in enumerate(docs[split]):
        maps=predict_maps(model,store.get(d)['rgb']);paths,trace=trace_maps(maps)
        truth=[[np.asarray(f['polyline_xy']) for f in ins['fragments']] for ins in d['instances']]
        x,y,stats,details=relation_examples(d,maps);prob=head.probability(x);accepted=prob>.5
        cp,cd=connect_paths(details[0],maps,head)
        labels=details[1];links=cd['links'];right=sum(labels[e['a']//2]==labels[e['b']//2] for e in links)
        stats.update(pair_tp=int(((y==1)&accepted).sum()),pair_fp=int(((y==0)&accepted).sum()),pair_fn=int(((y==1)&~accepted).sum()),
            rejected_pairs=int((~accepted).sum()),selected_links=len(links),correct_identity_links=right)
        conditional.append(stats)
        for arm,relation in [('geometry',None),('learned',head)]:
            pred,graph=connect_paths(paths,maps,relation);row=score_image(pred,truth,width=d['width'],height=d['height'])
            row.update(image_id=d['image_id'],trace=trace,graph=graph,local_coverage=coverage(pred,truth));rows[arm].append(row)
            dest=folder/split/arm;dump(dest/'predictions'/f"{d['image_id']}.json",[[p.tolist() for p in ins] for ins in pred])
            if split=='val':overlay(d,pred,dest/'overlays'/f"{d['image_id']}.png")
        print('EVAL',epoch,split,i+1,len(paths),flush=True)
    summaries={arm:aggregate(rr) for arm,rr in rows.items()}
    for arm,rr in rows.items():
        sums={k:sum(r['local_coverage'][k] for r in rr) for k in ['pred_points','gt_points','pred_within4','gt_within4']}
        sums.update(precision=sums['pred_within4']/max(1,sums['pred_points']),recall=sums['gt_within4']/max(1,sums['gt_points']))
        summaries[arm]['local_coverage4px']=sums;dump(folder/split/arm/'rows.json',rr)
    dump(folder/split/'summary.json',summaries);dump(folder/split/'conditional_manual_chunks.json',conditional)
    return summaries,head
def main():
    if (OUT/'history.jsonl').exists():
        raise RuntimeError('Existing training run preserved. Use a new experiment directory; this pilot entry does not resume.')
    seed();OUT.mkdir(exist_ok=True);docs,manifest=load_documents();store=LocalStore(docs,OUT/'target_cache')
    before_path=OUT/'protected_before.json'
    if before_path.exists():
        before=json.loads(before_path.read_text(encoding='utf-8'));assert before==protected_hashes()
    else:before=protected_hashes();dump(before_path,before)
    dump(OUT/'manifest.json',manifest)
    config={'epochs':100,'patch':256,'batch':8,'seed':0,'check_steps':300,'check_gate':'positive response > background + .3 and last loss < .7 first loss',
        'eval_epochs':[20,40,60,80,100],'heat_threshold':.35,'min_path':12,'max_gap':80,'relation_threshold':.5,'relation_steps':400,
        'feature_symmetry':'sorted paired geometry features; absolute embedding differences','test_geometry_read':False}
    dump(OUT/'config.json',config)
    snap=OUT/'source';snap.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,snap/p.name)
    dump(OUT/'environment.json',{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)})
    if not (OUT/'checks.json').exists():checks(docs,store)
    else:
        check=json.loads((OUT/'checks.json').read_text());assert check['positive_response']>check['background_response']+.3
    seed();model=LocalDetector().cuda();opt=optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=1024);rng=np.random.default_rng(0)
    history=[];start=time.time();best=None
    for epoch in range(1,101):
        factor=min(1,epoch/5)*(.1+.9*.5*(1+math.cos(math.pi*max(0,epoch-5)/95)))
        for group,lr in zip(opt.param_groups,[5e-5,5e-4]):group['lr']=lr*factor
        order=rng.permutation(len(docs['train']));epochstats=[];crops=[]
        for j in range(0,len(order),8):
            ds=[docs['train'][k] for k in order[j:j+8]];patches=[store.patch(d,rng) for d in ds]
            epochstats.append(step(model,opt,scaler,patches));crops.extend({'image_id':d['image_id'],'crop':p['crop']} for d,p in zip(ds,patches))
        row={'epoch':epoch,'seconds':time.time()-start,'loss':float(np.mean([s['loss'] for s in epochstats])),
             'skipped':sum(s['skipped'] for s in epochstats),'steps':epochstats,'crops':crops};history.append(row)
        with (OUT/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print('TRAIN',epoch,row['loss'],row['seconds'],flush=True)
        if epoch%20==0:
            folder=OUT/f'epoch_{epoch:03d}';folder.mkdir(exist_ok=True);torch.save(model.state_dict(),folder/'model.pt')
            # Evaluation must not perturb the formal training random sequence.
            ts=torch.get_rng_state();cs=torch.cuda.get_rng_state_all()
            summaries,head=evaluate(model,docs,store,epoch)
            torch.set_rng_state(ts);torch.cuda.set_rng_state_all(cs)
            metric=summaries['learned']['detection'];key=(metric['4']['instance']['f1'],metric['8']['instance']['f1'],-epoch)
            if best is None or key>best[0]:best=(key,epoch)
            dump(OUT/'selection.json',{'best_epoch':best[1],'key':best[0],'latest_epoch':epoch})
    model.load_state_dict(torch.load(OUT/f'epoch_{best[1]:03d}'/'model.pt',weights_only=True))
    from local_relation import RelationHead
    head=RelationHead().cuda();head.load_state_dict(torch.load(OUT/f'epoch_{best[1]:03d}'/'relation.pt',weights_only=True))
    evaluate(model,docs,store,best[1],split='train',head=head)
    after=protected_hashes();dump(OUT/'audit.json',{'protected_count':len(before),'unchanged':before==after,'epochs':100,
        'updates':800,'skipped':sum(r['skipped'] for r in history),'seconds':time.time()-start,'test_geometry_read':False})
    assert before==after
    print('COMPLETE',best,flush=True)
if __name__=='__main__':main()
