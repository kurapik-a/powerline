from junction import safe
from paired_eval import *
def gate(x):
    # At low contrast, avoid extrapolation across a substantial fraction of the neighbor spacing.
    if not safe(x):return False
    if x['gap']>=30 and x['heat']<.4:
        return x['lat']<=max(2.,.4*x['near']) and x['par']>=.98
    return True
def options(rec):
    ps,n,base,sel,z,cache=rec
    for e,x in z.items():x['near'],x['far']=features_at(ps,e)
    yield 'risk',ps,{e:v for e,v in sel.items() if e not in z or gate(z[e])}
def decode_risk(maps,rgb,bundle,scale=1.):
    rec=build(maps,scale,rgb,bundle) if scale>1 else official(maps,rgb,bundle)
    _,ps,sel=next(options(rec))
    return ps,sel,assemble(ps,sel,rec[-1])
if __name__=='__main__':
    for tag in sys.argv[1:]:score(tag,options,'risk_')
