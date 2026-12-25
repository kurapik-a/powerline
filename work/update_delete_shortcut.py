from pathlib import Path

page=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024\review100\reviewer.html')
s=page.read_text(encoding='utf-8-sig')
old="$('delPoint').onclick=()=>{if(saving)return;let c=doc.curves[selected];if(!c||pointIndex<0)return;if(c.centerline.length<=2){status('只剩两个点；如需删除请选择“删整条线”');return}remember(captureState(),'删除节点');c.centerline.splice(pointIndex,1);pointIndex=-1;c.status='corrected';mark();refit()};"
new="function deleteSelectedPoint(){if(saving)return;let c=doc?.curves[selected];if(!c||pointIndex<0){status('请先点击要删除的白色中心线节点。');return}if(c.centerline.length<=2){status('只剩两个点；如需删除请选择“删整条线”');return}remember(captureState(),'删除节点');c.centerline.splice(pointIndex,1);pointIndex=-1;c.status='corrected';mark();refit()}$('delPoint').onclick=deleteSelectedPoint;"
assert s.count(old)==1
s=s.replace(old,new)
old_help='Ctrl+Z 撤销，Ctrl+Y 重做；一次拖动算一步。缩放后可滚动查看。'
new_help='选中白色节点后按 Delete 删除；Ctrl+Z 撤销，Ctrl+Y 重做。一次拖动算一步。缩放后可滚动查看。'
assert s.count(old_help)==1
s=s.replace(old_help,new_help)
old_key="if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;if(e.key==='Enter'&&adding)finish();"
new_key="if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;if((e.key==='Delete'||e.key==='Backspace')&&!adding){e.preventDefault();deleteSelectedPoint();return}if(e.key==='Enter'&&adding)finish();"
assert s.count(old_key)==1
s=s.replace(old_key,new_key)
page.write_text(s,encoding='utf-8')
readme=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024\README_先读我.md')
text=readme.read_text(encoding='utf-8-sig')
old='双击线段插入节点；可删节点或删整条曲线。'
new='双击线段插入节点；选中白色中心线节点后按 Delete（或 Backspace）即可删除，也可用页面按钮删点或删整条曲线。'
if old in text:
    readme.write_text(text.replace(old,new),encoding='utf-8')
print('Added Delete and Backspace shortcuts for selected centerline nodes.')
