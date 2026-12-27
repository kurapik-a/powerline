from paired_eval import *
def safe(x):
    d=x['gap']
    if d<.5:
        return not (x['lo']<30 and x['par']>.99)
    if 2<=d<10 and x['far']<6:
        return not (x['cos']<.95 and (x['par']<.99 or x['step']>2))
    if d>=10 and x['near']<=5 and x['lat']>3 and x['par']<.98:return False
    if 10<=d<25 and x['lo']<24 and x['par']<.985 and x['heat']>.5:return False
    return True
def options(rec):
    ps,n,base,sel,z,cache=rec
    for e,x in z.items():x['near'],x['far']=features_at(ps,e)
    yield 'junction',ps,{e:v for e,v in sel.items() if e not in z or safe(z[e])}
if __name__=='__main__':
    for tag in sys.argv[1:]:score(tag,options,'j_')
