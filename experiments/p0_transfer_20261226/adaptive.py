"""Scale-aware guard plus corrected endpoint ownership. No training labels at inference."""
from risk import gate
from junction import safe
from paired_eval import *
def options(rec):
    ps,n,base,sel,z,cache=rec
    for e,x in z.items():x['near'],x['far']=features_at(ps,e)
    chosen={e:v for e,v in sel.items() if e not in z or (gate if z[e]['guided'] else safe)(z[e])}
    yield 'adaptive',ps,chosen
def decode_adaptive(maps,rgb,bundle,scale=1.):
    """scale=1 for native; pass long side / 864 for C2F corridor-weighted maps."""
    rec=build(maps,scale,rgb,bundle) if scale>1 else official(maps,rgb,bundle)
    for x in rec[4].values():x['guided']=scale>1
    _,ps,sel=next(options(rec))
    return ps,sel,assemble(ps,sel,rec[-1])
if __name__=='__main__':
    test()
    for tag in sys.argv[1:]:score(tag,options,'ada_')
