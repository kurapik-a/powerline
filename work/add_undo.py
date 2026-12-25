from pathlib import Path
import shutil
p=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024\review100\reviewer.html')
s=p.read_text(encoding='utf-8-sig');shutil.copy2(p,Path('work/reviewer_before_undo.html'))
def replace(old,new):
    global s
    assert s.count(old)==1,(old[:100],s.count(old))
    s=s.replace(old,new)
replace('<button id="fit">适应窗口</button>','<button id="fit">适应窗口</button><button id="undo" disabled title="Ctrl+Z">↶ 撤销</button><button id="redo" disabled title="Ctrl+Y / Ctrl+Shift+Z">↷ 重做</button><button id="restoreSaved" disabled>恢复上次保存</button>')
replace('左右键切图，Ctrl+S 保存。缩放后可滚动查看。','左右键切图，Ctrl+S 保存。Ctrl+Z 撤销，Ctrl+Y 重做；一次拖动算一步。缩放后可滚动查看。')
replace('const flagNames=', '''let undoStack=[],redoStack=[],dragStart=null,savedState=null,saving=false;
const clone=value=>JSON.parse(JSON.stringify(value));
function captureState(){return {doc:clone(doc),selected,pointIndex,adding,draft:clone(draft)}}
function fingerprint(state){if(!state?.doc)return '';let d=state.doc;return JSON.stringify({curves:d.curves.map(({bezier_segments,length_px,...c})=>c),notes:d.notes||'',complete:d.complete_instance_annotation,status:d.review_status,ready:d.training_ready})}
function refreshDirty(){dirty=Boolean(doc&&savedState&&(fingerprint(captureState())!==fingerprint(savedState)||draft.length));$('save').textContent=dirty?'保存修改 ●':'保存修改';updateHistoryButtons()}
function updateHistoryButtons(){
  $('undo').disabled=saving||drag||!undoStack.length;
  $('redo').disabled=saving||drag||!redoStack.length;
  $('restoreSaved').disabled=saving||drag||!dirty;
}
function remember(before,label){undoStack.push({state:before,label});if(undoStack.length>100)undoStack.shift();redoStack=[];updateHistoryButtons()}
function applyState(state){doc=clone(state.doc);selected=state.selected;pointIndex=state.pointIndex;adding=state.adding;draft=clone(state.draft);drag=false;dragStart=null;revision++;$('notes').value=doc.notes||'';$('complete').checked=doc.complete_instance_annotation;$('finish').disabled=!adding;$('add').classList.toggle('active',adding);refreshDirty();updateCurves();refit()}
function undo(){if(saving||drag||!undoStack.length)return;const item=undoStack.pop();redoStack.push({state:captureState(),label:item.label});applyState(item.state);status('已撤销：'+item.label+(dirty?'。需要保存才能写入文件。':'。已回到上次保存状态。'))}
function redo(){if(saving||drag||!redoStack.length)return;const item=redoStack.pop();undoStack.push({state:captureState(),label:item.label});applyState(item.state);status('已重做：'+item.label+(dirty?'。需要保存才能写入文件。':''))}
function resetHistory(){undoStack=[];redoStack=[];dragStart=null;savedState=captureState();refreshDirty()}
function restoreSaved(){if(saving||drag||!dirty||!savedState)return;if(!confirm('恢复到上次保存的状态？本次未保存的修改将被撤回，仍可用“撤销”找回。'))return;remember(captureState(),'恢复上次保存');applyState(savedState);status('已恢复上次保存的状态；未改动磁盘文件。')}
const flagNames=''')
replace("status('修改尚未保存；保存后同步更新中心线、Bézier 和 LabelMe 文件。')}","refreshDirty();status('修改尚未保存；保存后同步更新中心线、Bézier 和 LabelMe 文件。')}")
replace('async function load(i){if(i<0', 'async function load(i){if(saving)return;if(i<0')
replace("$('flags').textContent=doc.flags.map(x=>flagNames[x]||x).join('；');updateCurves();", "$('flags').textContent=doc.flags.map(x=>flagNames[x]||x).join('；');resetHistory();updateCurves();")
replace("canvas.onpointerdown=e=>{if(!doc||e.button!==0)return;let p=loc(e);if(adding){draft.push(p);draw();return}","canvas.onpointerdown=e=>{if(saving||!doc||e.button!==0)return;let p=loc(e);if(adding){remember(captureState(),'添加绘制节点');draft.push(p);revision++;refreshDirty();draw();return}")
replace('pointIndex=k;drag=true;canvas.setPointerCapture(e.pointerId);draw();return','pointIndex=k;dragStart=captureState();drag=true;updateHistoryButtons();canvas.setPointerCapture(e.pointerId);draw();return')
replace("canvas.onpointermove=e=>{if(!drag)return;doc.curves[selected].centerline[pointIndex]=loc(e);doc.curves[selected].status='corrected';mark();draw()};canvas.onpointerup=()=>{if(drag){drag=false;refit()}};", """canvas.onpointermove=e=>{if(saving||!drag)return;const p=loc(e),old=doc.curves[selected].centerline[pointIndex];if(p[0]===old[0]&&p[1]===old[1])return;doc.curves[selected].centerline[pointIndex]=p;doc.curves[selected].status='corrected';mark();draw()};
function endDrag(){if(!drag)return;drag=false;const before=dragStart;dragStart=null;if(before&&JSON.stringify(before.doc.curves[selected].centerline)!==JSON.stringify(doc.curves[selected].centerline)){remember(before,'拖动节点');refit()}else if(before){applyState(before)}updateHistoryButtons()}
canvas.onpointerup=endDrag;canvas.onpointercancel=endDrag;canvas.onlostpointercapture=endDrag;""")
replace('canvas.ondblclick=e=>{if(adding||selected<0)return;', 'canvas.ondblclick=e=>{if(saving||adding||selected<0)return;')
replace('if(best*zoom<15){c.centerline.splice(k,0,p);','if(best*zoom<15){remember(captureState(),\'插入节点\');c.centerline.splice(k,0,p);')
replace("if(rev===revision){doc=d;updateCurves()}","if(rev===revision&&!saving){doc=d;refreshDirty();updateCurves()}")
replace("$('instance').onchange=()=>{if(selected<0)return;doc.curves[selected].physical_instance_id=$('instance').value.trim()||null;", "$('instance').onchange=()=>{if(saving||selected<0)return;const value=$('instance').value.trim()||null;if(value===doc.curves[selected].physical_instance_id)return;remember(captureState(),'修改实例 ID');doc.curves[selected].physical_instance_id=value;")
replace("$('curveStatus').onchange=()=>{if(selected<0)return;doc.curves[selected].status=$('curveStatus').value;", "$('curveStatus').onchange=()=>{if(saving||selected<0)return;remember(captureState(),'修改曲线状态');doc.curves[selected].status=$('curveStatus').value;")
replace("$('notes').onchange=()=>{doc.notes=$('notes').value;mark()}","$('notes').onchange=()=>{if(saving||doc.notes===$('notes').value)return;remember(captureState(),'修改备注');doc.notes=$('notes').value;mark()}")
replace("$('complete').onchange=()=>{doc.complete_instance_annotation=$('complete').checked;dirty=true;$('save').textContent='保存修改 ●'}", "$('complete').onchange=()=>{if(saving)return;remember(captureState(),'修改完整标注确认');doc.complete_instance_annotation=$('complete').checked;if(!doc.complete_instance_annotation){doc.review_status='unreviewed';doc.training_ready=false}revision++;refreshDirty()}")
replace("$('add').onclick=()=>{adding=!adding;draft=[];", "$('add').onclick=()=>{if(saving)return;if(adding&&draft.length)remember(captureState(),'取消绘制');adding=!adding;draft=[];revision++;refreshDirty();")
replace("function finish(){if(!adding)return;", "function finish(){if(saving||!adding)return;")
replace("let id='manual_'+Date.now();doc.curves.push", "remember(captureState(),'完成新增曲线');let id='manual_'+Date.now();doc.curves.push")
replace("$('delPoint').onclick=()=>{let c=", "$('delPoint').onclick=()=>{if(saving)return;let c=")
replace("c.centerline.splice(pointIndex,1);", "remember(captureState(),'删除节点');c.centerline.splice(pointIndex,1);")
replace("$('delete').onclick=()=>{if(selected<0)return;doc.curves.splice", "$('delete').onclick=()=>{if(saving||selected<0)return;remember(captureState(),'删除曲线');doc.curves.splice")
replace("async function save(confirmReview=false){if(adding)", "async function save(confirmReview=false){if(saving||drag)return;if(adding)")
replace("doc.notes=$('notes').value;doc.complete_instance_annotation=$('complete').checked;if(confirmReview)", "if(doc.notes!==$('notes').value){remember(captureState(),'修改备注');doc.notes=$('notes').value;mark()}doc.complete_instance_annotation=$('complete').checked;if(confirmReview)")
replace("doc.review_status='reviewed'}try{$('save').disabled=true;doc=await api('/api/save',doc);dirty=false;", "remember(captureState(),'确认整图复核完成');doc.review_status='reviewed';revision++}try{saving=true;revision++;updateHistoryButtons();$('save').disabled=true;const payload=clone(doc);doc=await api('/api/save',payload);savedState=captureState();dirty=false;")
replace("}finally{$('save').disabled=false}}", "}finally{saving=false;$('save').disabled=false;refreshDirty()}}")
replace("$('save').onclick=()=>save();", "$('undo').onclick=undo;$('redo').onclick=redo;$('restoreSaved').onclick=restoreSaved;$('save').onclick=()=>save();")
old=s[s.index('window.onkeydown='):s.index(';window.onbeforeunload')]
replace(old,"""window.onkeydown=e=>{if(saving)return;const key=e.key.toLowerCase(),mod=e.ctrlKey||e.metaKey;if(mod&&key==='s'){e.preventDefault();save();return}const editing=['INPUT','TEXTAREA'].includes(document.activeElement.tagName);if(mod&&!editing&&(key==='z'||key==='y')){e.preventDefault();if(key==='y'||e.shiftKey)redo();else undo();return}if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;if(e.key==='Enter'&&adding)finish();if(e.key==='ArrowRight')load(index+1);if(e.key==='ArrowLeft')load(index-1)}""")
p.write_text(s,encoding='utf-8');Path('work/reviewer.html').write_text(s,encoding='utf-8')
print('Undo/redo and restore-last-save installed.')
