from paired_eval import *
# Exploratory veto. Include two-sided competition to avoid rejecting clear continuations.
def keep(x,tight=False):
    d=x['gap']
    if d<.5:return x['lo']>=32
    if d<10:
        if x['far']<=5 and (x['cos']<.95 or x['lo']<20 or x['step']>2):return False
        if tight and x['near']<4 and x['lat']>1.5 and x['par']<.985:return False
    if 10<=d<=25 and x['par']<.985 and (x['lo']<24 or x['near']<4) and x['heat']>.4:return False
    if tight and d>=10 and x['lat']>3 and x['near']<=5:return False
    return True
def options(rec):
    ps,n,base,sel,z,cache=rec
    for e,x in z.items():x['near'],x['far']=features_at(ps,e)
    for name,tight in [('dual',False),('dual_plus',True)]:
        yield name,ps,{e:v for e,v in sel.items() if e not in z or keep(z[e],tight)}
if __name__=='__main__':
    for tag in sys.argv[1:]:score(tag,options,'sel_')
