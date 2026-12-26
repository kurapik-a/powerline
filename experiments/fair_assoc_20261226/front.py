"""Frozen-weight module interventions only. No optimization or buffer updates."""
from prepare import *
from reeval_b0_full import extra,ig,integrity_summary,score_image
from light_hr_3seeds_run import make_formal_tracer
from local_graph import length
from contextlib import ExitStack

def gate_off(x,z):return torch.cat((x,z),1),torch.ones_like(x)
def score(docs,maps,tracer):
    data=[];regions={};empty={}
    ig.fragments,ig.images,ig.endpoints,ig.branches=[],[],[],[]
    for d in docs:
        iid=d['image_id']
        ps,_=tracer(maps[iid])
        row,reg=score_image(d,ps)
        data.append(row);regions.update(reg)
        if not d['instances']:empty[iid]=(len(ps),sum(length(np.asarray(p)) for p in ps))
        elif '032001' not in iid:
            with patch.object(ig,'pred',return_value=ps):ig.evaluate(d,0)
    a=extra(data);b=integrity_summary(0)
    sub=extra([r for r in data if not r['image_id'].startswith('1854_')])
    night=next(r for r in data if '031501' in r['image_id'])
    res=dict(f1_2px=100*a['f1_2'],f1_4px=100*a['f1_4'],short_rec4=100*a['short_recall4'],
             short_no1854_rec4=100*sub['short_recall4'],complete_218=b['complete'],whole_223=b['whole'],
             multi_splits=b['multi'],internal_gaps=b['gap'],dup_frags=b['dup'],ep_hit_446=b['hit'],
             ep_med_px=b['median'],ep_p90_px=b['p90'],bldg_063014_rec4=100*regions['building_hit']/max(1,regions['building_n']),
             night_031501_rec4=100*night['gt_covered4']/max(1,night['gt_points']))
    for prefix,inst in [('063014','6'),('020214','15')]:
        doc=next(d for d in docs if prefix in d['image_id'])
        r=next(r for r in data if prefix in r['image_id'])
        res['id'+inst+'_'+prefix+'_pts']=next((f['covered4'] for f in r['fragments'] if doc['instances'][f['instance']]['instance_id']==inst),-1)
    for i in (14,15):
        res[f'snow{i}_paths'],res[f'snow{i}_arc']=empty[f'snow_{i}_2_1']
    return res

def main():
    torch.set_num_threads(1)
    _,docs=old.load_confirmed_docs()
    rows=[]
    for seed in range(3):
        a='L4_thinline_hrnet'
        set_seed(seed)
        m=build_model_3s(a,pretrained=False)
        m.load_state_dict(torch.load(get_ckpt_path(a,seed),map_location='cpu',weights_only=True))
        digest=json.loads((D/f'L4{seed}/ready.json').read_text())['state']
        assert state_digest(m.state_dict())==digest
        m.cuda().eval()
        for name,gate,strip in [('full',1,1),('noSGF',0,1),('noStrip',1,0),('neither',0,0)]:
            with ExitStack() as stack:
                for scale in ['half','full']:
                    if not gate:stack.enter_context(patch.object(getattr(m,'sgf_'+scale),'forward',gate_off))
                    if not strip:stack.enter_context(patch.object(getattr(m,'strip_'+scale),'forward',lambda x:x))
                maps={d['image_id']:predict_maps(m,np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in docs}
            for dec,tracer in [('M0_formal',trace_maps),('M2_high_stitch',make_formal_tracer('M2_high_stitch'))]:
                rows.append(dict(seed=seed,arm=name,decoder=dec,**score(docs,maps,tracer)))
            del maps
            print(seed,name,rows[-2]['f1_4px'],flush=True)
        assert state_digest(m.state_dict())==digest
        old.write_csv(D/'front.csv',rows)
if __name__=='__main__':main()
