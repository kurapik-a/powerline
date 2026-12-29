"""Generate report tables from raw results, with no manual copying of scores."""
from compare import *
def build():
    tt=csvload(L/'comparison.csv');p=csvload(L/'paired.csv')
    base=csvload(B/'comparison.csv')
    a=read(L/'freeze.json')['arms']
    def table(head,rows):
        return '\n'.join(['| '+' | '.join(head)+' |','|:--|'+'--:|'*(len(head)-1)]+['| '+' | '.join(map(str,r))+' |' for r in rows])
    def v(x):return f'{float(x):.2f}' if x!='' else '—'
    def val(r):return ' / '.join([v(r['score']) if r['arm']!='seg' else '—',v(r['pixel'])])
    def pair(r):return f"{float(r['delta_pp']):+.2f} [{float(r['p025']):+.2f}, {float(r['p975']):+.2f}]"
    t={};cf=[];cal=[];boot=[];trend=[];native=[];err=[];iou=[];apchange=[]
    for arm in ARMS:
        n=NAMES[arm]
        s=a[arm]['selected'];short=a[arm]['short']
        rows=[r for r in tt if r['model']==n]
        z=rows[-1]
        cf.append([n,*[v(r['skel_f1_4']) for r in rows],s['epoch']])
        cal.append([n,val(short),val(s),v(s['precision']),v(s['recall']),v(s['f1']),s['no_paths'],s['empty_arc']])
        diffs=[r for r in p if r['model']==n]
        boot.append([n,pair(diffs[0]),pair(diffs[2]),pair(diffs[3])])
        curve=csvload(L/arm/'curve.csv')
        trend.append([n,*[v(r['default_f1'])+' / '+v(r['f1']) for r in curve]])
        native.append([n,*[v(z[k]) for k in ['skel_f1_4','segmAP','segmAP50','bboxAP','bboxAP50']]])
        apchange.append([n,*[v(rows[0][k])+' → '+v(z[k]) for k in ['segmAP','segmAP50','bboxAP','bboxAP50']]])
        for tag,r in zip(['默认','标定'],rows[-2:]):
            err.append([n+' '+tag,*[v(r[k]) for k in ['skel_p4','skel_r4','bright','dark']],r['no_paths'],r['empty_fp_paths'],r['empty_fp_arc_864']])
        iou.append([n,v(z['joint_IoU']),v(z['iou_score'])+' / '+v(z['iou_pixel']),v(rows[-2]['IoU']),v(z['IoU']),v(z['pixel_F1'])])
    for r in base:
        if r['model']=='D1' and r['split']=='test' and r['seed']=='0':
            native.append(['D1 '+r['source']+'（历史）',*[v(r[k]) for k in ['skel_f1_4','segmAP','segmAP50','bboxAP','bboxAP50']]])
    t['cf']=table(['模型','2 轮默认','2 轮标定','选中轮默认','选中轮标定','选中轮次'],cf)
    t['boot']=table(['模型','2 轮标定增益','选中轮标定增益','两边均标定后的续训增益'],boot)
    t['cal']=table(['模型','2 轮阈值','选中轮阈值','精确率','召回率','F1','含线无路径图','空图假弧长 (px)'],cal)
    t['trend']=table(['模型 / 轮次',*map(str,EPOCHS)],trend)
    t['native']=table(['模型','骨架 F1@4','掩膜 AP','掩膜 AP50','框 AP','框 AP50'],native)
    t['apchange']=table(['模型','掩膜 AP','掩膜 AP50','框 AP','框 AP50'],apchange)
    t['err']=table(['模型','精确率','召回率','亮线召回','暗线召回','含线无路径图','空图假路径','空图假弧长 (px)'],err)
    t['iou']=table(['模型','骨架工作点 IoU','IoU 工作点阈值','默认 IoU','独立标定 IoU','独立标定像素 F1'],iou)
    return t

if __name__=='__main__':
    raw=(L/'report_template.md.in').read_text(encoding='utf8')
    for k,v in build().items():
        assert '@'+k+'@' in raw
        raw=raw.replace('@'+k+'@',v)
    (L/'实验报告.md').write_text(raw,encoding='utf8')

