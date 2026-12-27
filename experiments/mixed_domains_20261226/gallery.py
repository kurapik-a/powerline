from compare import *
from html import escape
mon,a,t=results()
test=t[t.split=='test'].set_index('arm')
names=['原始 v2','仅航拍微调','监控反转','两域混合','混合与反转']
def table():
    out='<table><tr>'+''.join('<th>'+s+'</th>' for s in ['方案','监控点 F1','实例 F1','串线率 ↓','错误 / 已知','短段覆盖','航拍骨架 F1','亮线召回','暗线召回'])+'</tr>'
    for i,r in mon.iterrows():
        x=test.loc[r.arm]
        data=[r.arm+'　'+names[i],r.f1_4,r.instance_f1,r.cwsr,str(int(r.cross))+' / '+str(int(r.same+r.cross)),r.short_recall4,x.skel_f1_4,x.bright,x.dark]
        out+='<tr>'+''.join('<td>'+ (s if isinstance(s,str) else f'{s:.2f}')+'</td>' for s in data)+'</tr>'
    return out+'</table>'
files=sorted(z.relative_to(M).as_posix() for z in (M/'visuals').glob('*/*.jpg'))
files.sort(key=lambda x:'val22/' not in x)
assert len(files)==131
page="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>监控与航拍 · 五组消融</title>
<style>body{margin:20px auto;background:#101d2d;color:#daebf8;max-width:1540px;font:15px "Microsoft YaHei",sans-serif}h2{margin:10px 0}small{color:#99aec3}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #2b4155;padding:6px}th{color:#69e0db}th:first-child,td:first-child{text-align:left}button,select,a{color:white;border:1px solid #44677c;border-radius:5px;background:#163043;padding:6px 12px;text-decoration:none}img{display:block;width:100%}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:16px 0}details{margin:10px 0}summary{cursor:pointer}</style>
<h2>固定监控与 TTPLA　/　五组消融</h2><small>Seed 0　·　表中为监控验证 22 张、航拍测试 220 张的百分数，容差 4 px。下方图片仅来自验证集。</small>
<details open><summary>查看或收起对比表</summary>TABLE</details>
<nav><button onclick="move(-1)">←</button><select id="sel" onchange="move(0)"></select><button onclick="move(1)">→</button><button onclick="jump(0)">监控 22</button><button onclick="jump(22)">航拍 109</button><a id="raw" target="_blank">打开大图</a><a href="paired.csv">配对差</a></nav>
<img id="pic" alt="同一验证图片五组预测与标注"><script>
const files=FILES,s=document.getElementById('sel'),pic=document.getElementById('pic'),raw=document.getElementById('raw')
files.forEach((p,i)=>s.add(new Option((i+1)+' / 131　'+p.split('/').pop())))
function jump(i){s.selectedIndex=i;move(0)}
function move(d){s.selectedIndex=(s.selectedIndex+d+files.length)%files.length;pic.src=raw.href=files[s.selectedIndex]}
document.onkeydown=e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();move(e.key==='ArrowRight'?1:-1)}};jump(0)
</script></html>"""
(M/'index.html').write_text(page.replace('TABLE',table()).replace('FILES',json.dumps(files)),encoding='utf8')
