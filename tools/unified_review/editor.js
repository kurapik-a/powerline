'use strict'
let edits={}, editing=false, sourceView=false, originalLines, currentLines, currentMask, paint, brushPos
let point=null,tool='',draft=[],undoList=[],redoList=[],stroke=null,baseSnapshot,extendFrom=null
$('filter').add(new Option('已修订','已修订'))
const fineEdit=()=>phase==='fine'
const same=(a,b)=>a[0]===b[0]&&a[1]===b[1]
const maskImage=()=>editing&&!fineEdit()?paint:version!==cur.choice?pics.other:sourceView?pics.mask:currentMask
async function loadEdit(item){
 sourceView=false;originalLines=item.lines;currentLines=item.lines;currentMask=pics.mask
 point=null;draft=[];brushPos=null
 if(edits[item.key]){
  const path='asset/'+item.key+'/edited'
  if(fineEdit())currentLines=await api(path)
  else currentMask=await image('/'+path)
 }
 cur.lines=currentLines
}
function editUI(){
 const fine=fineEdit(),info=edits[cur.key],alt=version!==cur.choice
 $('edit').hidden=editing
 $('edit').disabled=sourceView
 $('edit').textContent=alt?'用对比版修订':'✎ 修改标注'
 $('actions').hidden=!editing
 $('vectors').hidden=!fine;$('brushes').hidden=fine
 $('sourceView').hidden=editing||!info||alt
 $('sourceView').textContent=sourceView?'返回修订版':'对照原标'
 $('labelState').textContent=editing?'编辑中 · 尚未保存':alt?'对比版':sourceView?'原始标注':info?'修订版 · '+info.created.slice(0,16).replace('T',' '):'原始标注'
 $('labelState').style.color=editing?'#f9c477':'#5de4c0'
 for(let k of ['prev','next','todo','go','filter','search','pass','fix','unsure','reset','other','versionA','versionB','pin','original','export','fine','choice'])$(k).disabled=editing
 $('mask').disabled=editing||!!todo('fine')
 for(let k of ['pass','fix','unsure','reset','lineNote'])$(k).disabled=editing||sourceView
 $('editHint').textContent=editing?(fine?
  (tool==='adjust'?'拖动圆点，点线加点。选点后可删点、拆段或改归属。':'逐点单击，回车完成，退格删末点，Esc 取消本段。')+'  右键拖动画面':
  '按住左键涂画 · 右键拖动画面 · 按原图像素计宽'):''
 if(!fine&&!alt&&info&&!sourceView)$('legend').textContent='青色 · 修订 Mask（未写回训练库）'
 if(!fine&&info&&!alt)$('switch').textContent=sourceView?'原训练版':'当前修订版'
 if(!fine&&info)$('tip').textContent='默认显示最新修订版，判定针对修订结果。点「对照原标」可查看原训练版。'
 if(fine&&info)$('meta').textContent=cur.lines.length?'原精标仅作对照':'修订为空'
 if(!editing)return
 cv.style.cursor='crosshair'
 if(!fine)$('legend').textContent='正在修改 Mask 副本'
 $('undo').disabled=!undoList.length&&!draft.length
 $('redo').disabled=!redoList.length||!!draft.length
 $('finish').disabled=tool==='adjust'
 $('delPoint').disabled=!point||tool!=='adjust'
 $('cut').disabled=!point||tool!=='adjust'||point.idx===0||point.idx===point.part.xy.length-1
 $('remove').disabled=$('reassign').disabled=!point||tool!=='adjust'
 $('newPart').disabled=!selected||!!draft.length
 $('extend').disabled=!point||tool!=='adjust'||(point.idx!==0&&point.idx!==point.part.xy.length-1)
 $('newLine').disabled=!!draft.length
 $('saveEdit').disabled=!!stroke||!!draft.length||busy
 for(let k of ['adjust','newLine','newPart','extend','pen','erase'])active(k,k===tool)
}
function snapshot(){
 if(fineEdit())return JSON.stringify(cur.lines)
 return paint.getContext('2d').getImageData(0,0,paint.width,paint.height)
}
function backup(){
 undoList.push(snapshot());if(undoList.length>24)undoList.shift()
 redoList=[]
}
function restore(from,to){
 if(stroke||!from.length||draft.length)return
 to.push(snapshot());let a=from.pop()
 if(fineEdit()){
  cur.lines=JSON.parse(a);selected=null;point=null;tool='adjust';lineUI()
 }else paint.getContext('2d').putImageData(a,0,0)
 draw()
}
function setTool(t){
 if(draft.length&&!confirm('放弃尚未完成的这一段？'))return
 draft=[];tool=t;extendFrom=null
 if(t==='extend'){extendFrom=point;draft=[point.part.xy[point.idx]]}
 if(t==='newLine'){selected=null;point=null;lineUI()}
 draw()
}
function stopEdit(){
 editing=false;sourceView=false;selected=null;cur.lines=currentLines;point=null;draft=[];undoList=[];redoList=[]
 version=cur.choice;stroke=null;paint=null;brushPos=null;baseSnapshot=null
 lineUI();stats();draw()
}
$('sourceView').onclick=()=>{
 sourceView=!sourceView;selected=null;point=null;cur.lines=sourceView?originalLines:currentLines
 if(mode==='original')mode='overlay'
 lineUI();draw()
}
$('edit').onclick=()=>{
 if(!ready||busy||sourceView)return
 if(version!==cur.choice&&!confirm('将以当前对比版为起点生成独立修订。原 A、B 均不改动。'))return
 let startMask=maskImage()
 pinning=false;showPred=false;editing=true;undoList=[];redoList=[];draft=[];point=null;stroke=null
 if(mode==='original')mode='overlay'
 if(fineEdit()){
  cur.lines=structuredClone(currentLines);selected=cur.lines.find(l=>l.id===selected?.id)||null
  tool='adjust';lineUI()
 }else{
  paint=document.createElement('canvas');paint.width=pics.rgb.width;paint.height=pics.rgb.height
  paint.getContext('2d',{willReadFrequently:true}).drawImage(startMask,0,0)
  tool='pen'
 }
 baseSnapshot=snapshot();draw()
}
$('cancelEdit').onclick=()=>{if(!busy&&(!undoList.length&&!draft.length||confirm('取消本次未保存的修改？此前保存的版本会保留。')))stopEdit()}
for(let t of ['adjust','newLine','newPart','extend','pen','erase'])$(t).onclick=()=>setTool(t)
$('undo').onclick=()=>{
 if(draft.length){
  if(tool==='extend'&&draft.length===1){draft=[];tool='adjust'}else draft.pop()
  draw()
 }else restore(undoList,redoList)
}
$('redo').onclick=()=>restore(redoList,undoList)
$('size').oninput=()=>{$('diameter').textContent=$('size').value+' px';draw()}
function nextID(){
 return String(Math.max(0,...[...cur.lines,...currentLines,...originalLines].map(l=>Number(l.id)),...Object.keys(rec.lineNotes).map(Number))+1)
}
const uid=()=>'manual_'+crypto.randomUUID()
$('finish').onclick=()=>{
 if(tool==='adjust')return
 if(draft.length<2)return message('请至少点击两个不同的位置，或按 Esc 取消。')
 backup()
 if(tool==='extend'){
  let f=extendFrom.part
  f.xy=extendFrom.idx===0?[...draft.slice(1).reverse(),...f.xy]:[...f.xy,...draft.slice(1)]
 }else{
  if(tool==='newLine'){selected={id:nextID(),parts:[]};cur.lines.push(selected)}
  selected.parts.push({id:uid(),xy:draft})
 }
 point=null;draft=[];tool='adjust';lineUI();draw()
}
function dropPart(){
 const f=point.part
 selected.parts=selected.parts.filter(p=>p!==f)
 if(!selected.parts.length){cur.lines=cur.lines.filter(l=>l!==selected);selected=null}
 point=null
 return f
}
$('remove').onclick=()=>{
 if(!point||!confirm('删除 ID '+selected.id+' 的选中片段？只影响当前编辑副本。'))return
 backup();dropPart();lineUI();draw()
}
$('delPoint').onclick=()=>{
 if(!point)return
 if(point.part.xy.length<=2)return message('最少保留两个点。要移除整段，请用「删段」。')
 backup();point.part.xy.splice(point.idx,1);point=null;draw()
}
$('cut').onclick=()=>{
 if(!point)return
 let f=point.part,i=point.idx;if(i<1||i>=f.xy.length-1)return
 backup()
 selected.parts.splice(selected.parts.indexOf(f)+1,0,{id:uid(),xy:f.xy.slice(i)})
 f.xy=f.xy.slice(0,i+1);point=null;lineUI();draw()
}
$('reassign').onclick=()=>{
 if(!point)return
 let dst=prompt('将选中片段归到已有导线 ID，或留空创建新 ID。当前 ID '+selected.id,'')
 if(dst===null)return
 dst=dst.trim()
 let target=cur.lines.find(l=>l.id===dst)
 if(dst&&!target)return message('找不到目标 ID。新建请留空。')
 if(target===selected)return
 backup()
 if(!target){target={id:nextID(),parts:[]};cur.lines.push(target)}
 target.parts.push(dropPart());selected=target;lineUI();draw()
}
function drawEdit(path,dot){
 if(fineEdit()){
  if(selected)for(let f of selected.parts){
   for(let [j,p] of f.xy.entries())dot(p,point?.part===f&&point.idx===j?'#ff4b51':'#f4fcff')
   if(point?.part===f){ctx.strokeStyle='#ff5555';ctx.lineWidth=2/scale;ctx.beginPath();ctx.arc(f.xy[point.idx][0]+.5,f.xy[point.idx][1]+.5,7/scale,0,7);ctx.stroke()}
  }
  if(draft.length){path(draft,'#ff833c',2.5);for(let p of draft)dot(p,'#ffb974')}
 }else if(brushPos){
  ctx.beginPath();ctx.arc(brushPos[0]+.5,brushPos[1]+.5,+$('size').value/2,0,Math.PI*2)
  ctx.lineWidth=2/scale;ctx.strokeStyle='#142332';ctx.stroke()
  ctx.lineWidth=1/scale;ctx.strokeStyle=tool==='pen'?'#ffffff':'#ff6884';ctx.stroke()
 }
}
function nearest(p){
 let best=null,limit=10/scale
 const lines=selected?[selected]:cur.lines
 for(let l of lines)for(let part of l.parts)for(let [idx,[x,y]] of part.xy.entries()){
  let dist=Math.hypot(p[0]-x,p[1]-y)
  if(dist<limit){best={l,part,idx};limit=dist}
 }
 if(best)return best
 limit=8/scale
 for(let l of lines)for(let part of l.parts)for(let idx=1;idx<part.xy.length;idx++){
  let [x,y]=part.xy[idx-1],dx=part.xy[idx][0]-x,dy=part.xy[idx][1]-y
  let t=Math.min(1,Math.max(0,((p[0]-x)*dx+(p[1]-y)*dy)/(dx*dx+dy*dy||1)))
  let dist=Math.hypot(p[0]-x-t*dx,p[1]-y-t*dy)
  if(dist<limit){best={l,part,idx,insert:true};limit=dist}
 }
 return best
}
function dab(a,b){
 const c=paint.getContext('2d'),r=Number($('size').value)/2
 const steps=Math.max(1,Math.ceil(Math.hypot(a[0]-b[0],a[1]-b[1])*2))
 c.fillStyle='#00f5c9'
 for(let i=0;i<=steps;i++){
  const x=Math.round(a[0]+(b[0]-a[0])*i/steps),y=Math.round(a[1]+(b[1]-a[1])*i/steps)
  for(let dy=-Math.floor(r);dy<=Math.floor(r);dy++){
   let dx=Math.floor(Math.sqrt(r*r-dy*dy))
   if(tool==='pen')c.fillRect(x-dx,y+dy,2*dx+1,1)
   else c.clearRect(x-dx,y+dy,2*dx+1,1)
  }
 }
}
function editCoords(e){
 const [ox,oy]=origin()
 const offset=mode==='compare'?width():0
 let x=(e.offsetX-offset-ox)/scale,y=(e.offsetY-oy)/scale
 if(x<0||y<0||x>=pics.rgb.width||y>=pics.rgb.height||e.offsetX<offset)return null
 return fineEdit()?[x,y].map((z,j)=>Math.max(0,Math.min((j?pics.rgb.height:pics.rgb.width)-1,Math.round((z-.5)*10)/10))):[Math.floor(x),Math.floor(y)]
}
function editDown(e){
 if(e.button!==0||peek||e.shiftKey||(mode==='compare'&&e.offsetX<width()))return false
 let p=editCoords(e)
 if(!p)return false
 if(!fineEdit()){
  backup();stroke={p};dab(p,p);brushPos=p
 }else if(tool!=='adjust'){
  if(!draft.length||!same(draft.at(-1),p))draft.push(p)
  draw();return true
 }else{
  let hit=nearest(p)
  if(!hit){selected=null;point=null;lineUI();draw();return false}
  selected=hit.l;point=hit
  if(hit.insert){backup();hit.part.xy.splice(hit.idx,0,p)}
  stroke={p,changed:!!hit.insert};lineUI()
 }
 cv.setPointerCapture(e.pointerId);draw();return true
}
function editMove(e){
 if(drag)return
 let p=editCoords(e)
 if(!fineEdit())brushPos=p
 if(stroke&&p&&!same(p,stroke.p)){
  if(fineEdit()){
   if(!stroke.changed){backup();stroke.changed=true}
   point.part.xy[point.idx]=p
  }else dab(stroke.p,p)
  stroke.p=p;draw()
 }else if(!fineEdit())draw()
}
function editUp(){if(stroke){stroke=null;draw()}}
cv.oncontextmenu=e=>{if(editing)e.preventDefault()}
function pixels(){
 let d=snapshot().data,a=new Uint8Array(d.length/4)
 for(let i=0;i<a.length;i++)a[i]=d[4*i+3]>=128?1:0
 let raw=''
 for(let i=0;i<a.length;i+=8192)raw+=String.fromCharCode(...a.subarray(i,i+8192))
 return btoa(raw)
}
$('saveEdit').onclick=async()=>{
 if(busy||stroke||draft.length||!editing)return
 if(fineEdit()&&baseSnapshot===snapshot())return message('还没有修改中心线。')
 if(fineEdit()&&!cur.lines.length&&!confirm('当前已无导线，确定另存空精标？'))return
 if(!fineEdit()&&!snapshot().data.some((x,i)=>i%4===3&&x)&&!confirm('确定另存为空 Mask？'))return
 busy=true
 document.querySelector('main').inert=true
 try{
  if((dirty||saveTask)&&!await flush())return
  let body={key:cur.key,parent:edits[cur.key]?.id||null,sha:cur.sha,rev:rec.rev}
  if(fineEdit())body.lines=cur.lines;else body.pixels=pixels()
  let answer=await api('edit',body)
  edits[cur.key]=answer.edit;records[cur.key]=answer.record;rec=structuredClone(answer.record)
  if(fineEdit())currentLines=structuredClone(cur.lines);else currentMask=paint
  recordsRemainShown=false
  stopEdit();saved('✓ 修订版已另存 · 请重新判定')
 }catch(e){message('未能确认保存，请保留当前页面。'+e.message)}
 finally{busy=false;document.querySelector('main').inert=false;draw()}
}
document.addEventListener('keydown',e=>{
 if(!editing||busy||$('dialog').open||/TEXTAREA|INPUT|SELECT/.test(e.target.tagName))return
 let key=e.key.toLowerCase()
 let id=(e.ctrlKey||e.metaKey)?({z:e.shiftKey?'redo':'undo',y:'redo',s:'saveEdit'})[key]:({enter:'finish',delete:'delPoint',backspace:'undo'})[key]
 if(key==='escape'&&fineEdit()){draft=[];tool='adjust';draw()}
 if(id&&!(id==='finish'&&!fineEdit())){e.preventDefault();if(!e.repeat&&!stroke)$(id).click()}
})
