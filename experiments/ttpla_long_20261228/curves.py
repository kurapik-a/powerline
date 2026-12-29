"""Plot only the 109-image validation data. One common y scale."""
from compare import *
def svg():
    import xml.etree.ElementTree as ET
    dark='#142839';blue='#00796e';muted='#556779';gold='#a44718'
    plot=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1296 545" width="1296" height="545">',
          '<rect width="1296" height="545" fill="white"/>',
          '<g font-family="Segoe UI,Microsoft YaHei,sans-serif">']
    def label(x,y,s,c=dark,size=14,anchor='start',bold=400):
        plot.append(f'<text x="{x}" y="{y}" font-weight="{bold}" fill="{c}" font-size="{size}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,u,v,c,w=1,dash=''):
        plot.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
    def circle(x,y,c,r=4,fill='white'):
        plot.append(f'<circle cx="{x}" cy="{y}" r="{r}" stroke="{c}" fill="{fill}" stroke-width="2.2"/>')
    label(38,40,'TTPLA 验证集  /  骨架 F1@4 随训练轮次的变化',size=24,bold=700)
    label(38,70,'Seed 0    ·    107 张含线图汇总    ·    2 张空图单独统计    ·    第 2 轮为续训起点',muted,15)
    for j,(desc,c,d) in enumerate([('原默认阈值',muted,'6 4'),('逐轮验证标定',blue,''),('选中检查点',gold,'')]):
        x=790+j*163
        if j==2:circle(x+15,45,c,6)
        else:line(x,45,x+30,45,c,2.7,d)
        label(x+38,50,desc,c,15)
    for j,a in enumerate(ARMS):
        rr=csvload(L/a/'curve.csv')
        best=read(L/'freeze.json')['arms'][a]['selected']
        x0=67+j*420
        label(x0,121,NAMES[a],size=20,bold=600)
        y=lambda f:420-2.72*f
        for v in [0,20,40,60,80,100]:
            line(x0,y(v),x0+345,y(v),'#dbe3e7')
            label(x0-10,y(v)+5,str(v),muted,13,'end')
        for i,r in enumerate(rr):
            x=x0+69*i
            label(x,443,r['epoch'],muted,14,'middle')
        for k,c in [('default_f1',muted),('f1',blue)]:
            coords=[(x0+69*i,y(float(r[k]))) for i,r in enumerate(rr)]
            for (x,u),(v,w) in zip(coords,coords[1:]):line(x,u,v,w,c,2.7,'6 4' if c==muted else '')
            for i,(x,u) in enumerate(coords):
                r=rr[i];p=float(r[k])
                circle(x,u,c,4,c if c==blue else 'white')
                if k=='f1' and int(r['epoch'])==best['epoch']:circle(x,u,gold,8,'none')
                if k=='f1' or (i==0 and abs(p-float(r['f1']))>2):
                    label(x,u+(-15 if c==blue else 22),f'{p:.2f}',c,13,'middle',600)
        label(x0+172,478,'累计训练轮次',muted,14,'middle')
        label(x0+172,512,"选中第 %d 轮    ·    验证 F1 %.2f%%"%(best['epoch'],best['f1']),gold,16,'middle',600)
    plot.append('</g></svg>')
    s='\n'.join(plot)
    ET.fromstring(s)
    (L/'curves.svg').write_text(s,encoding='utf8')
if __name__=='__main__':svg()

