"""Baseline failure list, plot, and independent saved-weight reload checks."""
from b0_freeze import OUT,read,set_seed
from local_data import load_documents,LocalStore
from local_model import LocalDetector,predict_maps
from local_graph import trace_maps
from local_run import dump
import torch,numpy as np,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    set_seed(0);docs,_=load_documents();store=LocalStore(docs,OUT/'target_cache');failures=[];verified=[]
    for name in ['seed0_a','seed1','seed2']:
        rows=read(OUT/name/'val/rows.json')
        for r in rows:
            failures.append({'run':name,'image_id':r['image_id'],'coverage4':r['gt_covered4']/max(1,r['gt_points']),
                'false_points':r['pred_points']-r['pred_correct4'],'near_total_instance_misses':sum(v<.1 for v in r['instance_coverage4']),
                'short_fragment_near_total_misses':sum(f['covered4']/f['points']<.1 for f in r['fragments'] if f['length_px']<120)})
        m=LocalDetector(False).cuda();m.load_state_dict(torch.load(OUT/name/'phase2.pt',weights_only=True))
        for d in [docs['val'][0],next(d for d in docs['val'] if not d['instances'])]:
            maps=predict_maps(m,store.get(d)['rgb']);assert all(np.isfinite(v).all() for v in maps.values())
            paths,_=trace_maps(maps);saved=read(OUT/name/'val/predictions'/f"{d['image_id']}.json")
            assert len(paths)==len(saved)
            for p,q in zip(paths,saved):assert np.allclose(p,q,atol=1e-5)
            verified.append([name,d['image_id']])
        del m;torch.cuda.empty_cache()
    with (OUT/'per_image_failure_list.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(failures[0]));w.writeheader();w.writerows(failures)
    dump(OUT/'reload_verification.json',{'all_passed':True,'checked':verified})
    stats=read(OUT/'three_seed_statistics.json');fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    for ax,key,label,scale in zip(axes,['short_recall4','empty_false_paths','empty_arc_length_px'],['Short line coverage (%)','False paths in 2 empty images','False arc length (px)'],[100,1,1]):
        ax.bar(range(3),np.asarray(stats[key]['values'])*scale);ax.set_xticks(range(3),['seed 0','seed 1','seed 2']);ax.set_title(label);ax.grid(axis='y',alpha=.2)
        if scale==100:ax.set_ylim(0,100)
    fig.tight_layout();fig.savefig(OUT/'b0_three_seed.png',dpi=180);plt.close(fig)
    print('B0 REVIEW VERIFIED',len(verified))
if __name__=='__main__':main()
