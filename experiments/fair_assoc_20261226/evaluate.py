from prepare import D,load,write,g,old,patch,np,torch
from metrics import assign,measure,ratios,bridge_errors
from detection_metrics import score_image
from local_data import sample_line
import time,sys
from collections import defaultdict

def ablations(out):
    base,data=load(out/'train.pkl')
    configs={'A3':(base,False,0,0),'M00':(base,True,0,0),'cross':(base,True,6,0),
             'coop':(base,True,0,.45),'A4':(base,True,6,.45)}
    seed=int(out.name[-1])
    details={}
    for name,cols in [('noBend',[4]),('noResidual',[6,7]),('noBoth',[4,6,7]),('geometry',[4,5,6,7]),('noInflect',[5])]:
        v=data['V'].copy()
        v[:,cols]=0.
        # Same image folds and original training-only threshold selection.
        with patch.object(g,'build_onpolicy_v3_data',return_value={**data,'V':v}),patch.object(g,'_train_vis_head',return_value=base['vis_head']):
            alt=g.fit_bv_physcat_v3_bundle([],{},seed=seed)
        m=alt['link_model']
        m.w_macro[cols]=0.
        if 6 in cols:m.w_micro[1]=0.
        details[name]=dict(tau=alt['tau_link'],weights=m.export_weights())
        configs[name]=({**base,'link_model':m},True,6,.45)
        configs[name+'_cv']=({**base,'link_model':m,'tau_link':alt['tau_link']},True,6,.45)
    write(out/'ablations.json',details)
    return configs

def evaluate(out):
    configs=ablations(out)
    img=[];bridges=[];audit=[]
    for file in sorted(out.glob('*_*.pkl')):
        reg=file.name.split('_')[0]
        d,cuts,paths,legacy,cand=load(file)
        iid=d['image_id']
        truth=old.docs_to_truth(d)
        owners=[v[0] for v in g._assign_paths_to_gt(paths,d)]
        slots=assign(cuts,paths,sample_line)
        meta=dict(front=out.name[:2],seed=int(out.name[-1]),reg=reg,image=iid)
        memo={};bmem={};solve_cache={}
        for arm in ['A0','A1',*configs]:
            if arm=='A0':pi,info=[[p] for p in paths],{'links':[]}
            elif arm=='A1':pi,info=legacy
            else:
                bun,do,c,k=configs[arm]
                key=(id(bun['link_model']),bun['tau_link'],do,c,k)
                if key not in solve_cache:
                    with patch.object(g,'extract_physcat_v3_candidates',return_value=cand):
                        solve_cache[key]=g.solve_bv_physcat_v3(paths,{},bun,do,lambda_cross=c,lambda_coop=k)
                pi,info=solve_cache[key]
            links=info['links']
            cnt,hit,selected=measure(slots,links,owners)
            key=(arm=='A1',tuple(sorted((r['a'],r['b'],r['visible_bridge']) for r in links)))
            if key not in memo:
                det=score_image(pi,truth,width=d['width'],height=d['height'])
                ds={f'{level}{t}_{field}':det['detection'][str(t)][level][field] for level in ['instance','fragment'] for t in [2,4,8] for field in ['tp','gt','pred']}
                ds['abs_count']=abs(len(pi)-len(truth))
                ds['empty_fp']=len(pi) if not truth else 0
                ds.update(complete=0,gap=0,whole=0,ep_hit=0)
                if reg=='val' and truth and '032001' not in iid:
                    im,fr,ep=old.evaluate_integrity_single(d,old.flatten_paths(pi),meta['seed'])
                    ds.update(complete=int(im['complete']),gap=sum(int(r['gap']>=8) for r in fr),
                              whole=sum(int(r['best']>=.9) for r in fr),ep_hit=int((np.asarray(ep)<=4.).sum()))
                memo[key]=ds
            img.append({**meta,'arm':arm,**cnt,**memo[key]})
            audit.append({**meta,'arm':arm,'slots':slots.tolist(),'edges':sorted(selected),'direct':[list(map(int,h)) for h in sorted(hit)],'owners':list(map(int,owners))})
            for i,pair in enumerate(slots):
                edge=tuple(sorted(map(int,pair)))
                if edge not in hit:continue
                if edge not in bmem:bmem[edge]=bridge_errors(g,paths,edge,cuts[i])
                bridges.append({**meta,'arm':arm,'cut':i,'a':edge[0],'b':edge[1],**bmem[edge]})
    assert len(img)==79*(2+len(configs))
    old.write_csv(out/'images.csv',img)
    old.write_csv(out/'bridges.csv',bridges)
    write(out/'edges.json',audit)
    by=defaultdict(list)
    for row in img:by[row['reg'],row['arm']].append(row)
    results=[]
    for (reg,arm),rows in by.items():
        sums={k:sum(r[k] for r in rows) for k in rows[0] if k not in ('front','seed','reg','image','arm')}
        r=dict(front=out.name[:2],seed=int(out.name[-1]),reg=reg,arm=arm,**sums,**ratios(sums))
        for lev in ['instance','fragment']:
            for t in [2,4,8]:
                k=lev+str(t)
                r[k]=200*sums[k+'_tp']/(sums[k+'_gt']+sums[k+'_pred'])
        r['mae']=sums['abs_count']/len(rows)
        for group in ['all','curved','flat']:
            subset=[b for b in bridges if b['reg']==reg and b['arm']==arm and (group=='all' or (b['sag']>=.8)==(group=='curved'))]
            r[group+'_n']=len(subset)
            for k in ['line','bezier','quad','raw']:
                r[group+'_'+k]=np.mean([b[k] for b in subset]) if subset else None
        assert r['tp']==r['all_n']
        results.append(r)
    old.write_csv(out/'scores.csv',results)
    print(out.name,'done',[(r['reg'],r['edge_f1'],r['instance4']) for r in results if r['arm']=='A4'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    for name in sys.argv[1:] or ['L40','L41','L42','C00','C01','C02']:
        out=D/name
        while not (out/'ready.json').exists():time.sleep(3)
        if not (out/'scores.csv').exists():evaluate(out)
