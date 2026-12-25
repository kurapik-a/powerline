import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from local_run import OUT

def main():
    curves=[]
    for p in sorted(OUT.glob('epoch_*/val/summary.json')):
        epoch=int(p.parents[1].name.split('_')[1]);d=json.loads(p.read_text())
        curves.append({'epoch':epoch,**{k:100*v['detection']['4']['instance']['f1'] for k,v in d.items()}})
    with (OUT/'checkpoint_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['epoch','geometry','learned']);w.writeheader();w.writerows(curves)
    fig,ax=plt.subplots(figsize=(7,4))
    for arm,label in [('geometry','Local detector + geometry'),('learned','Local detector + learned relation')]:
        ax.plot([c['epoch'] for c in curves],[c[arm] for c in curves],marker='o',label=label)
    ax.axhline(6.13,color='gray',ls='--',label='Previous Bezier pilot (different budget)')
    ax.set(xlabel='Epoch',ylabel='Validation instance F1 at 4 px (%)',ylim=(0,40));ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'validation_curve.png',dpi=180);plt.close(fig)
    rows=json.loads((OUT/'epoch_100/val/learned/rows.json').read_text())
    fields=['image_id','gt','pred','tp','fp','fn','precision','recall','f1','short_paths_removed','selected_edges','identity_only_links']
    with (OUT/'per_image_learned.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({'image_id':r['image_id'],**r['detection']['4']['instance'],
            'short_paths_removed':r['trace']['short_paths_removed'],
            **{k:r['graph'][k] for k in ['selected_edges','identity_only_links']}})
    print('Saved validation curve and complete per-image table')
if __name__=='__main__':main()
