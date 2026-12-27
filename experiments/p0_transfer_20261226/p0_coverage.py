from p0_replay import original_cover
from paired_eval import *
def run():
 rows=[]
 for tag in ['base0','base1','base2','v20','v21','v22']:
    for r in items:
        i=r['id']
        d=read(R/r['annotation_file'])
        a=read(O/f'{tag}_{i}_pre.json')
        paths=[np.array(q) for q in a['paths']]
        for pre in ['sel_','bal_','j_','risk_','ada_']:
            p=O/f'{pre}{tag}_{i}_pre.json'
            if p.exists():
                data=read(p)
                assert a['paths']==data['paths']
                a['links'].update(data['links'])
        for unit,t in [('nat',4),('eq',4*r['scale_vs_864'])]:
            orig=original_cover(paths,d,t)
            vote=ext_owners(paths,d,t)
            for mode,links in a['links'].items():
                c=Counter(category(orig,e[:2]) for e in links)
                v=Counter(category(vote,e[:2]) for e in links)
                rows.append(dict(tag=tag,id=i,unit=unit,mode=mode,same=c['same'],cross=c['cross'],unknown=c['unknown'],v_same=v['same'],v_cross=v['cross'],v_unknown=v['unknown']))
 csvout(O/'ext_coverage.csv',rows)
if __name__=='__main__':run()
