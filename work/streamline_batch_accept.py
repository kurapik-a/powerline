from pathlib import Path
ROOT=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024');p=ROOT/'review100/reviewer.html';s=p.read_text(encoding='utf-8')
old="let short=doc.curves.filter(c=>c.prefill_suggestion?.suggested_action==='inspect_short_branch').length;let message='请确认：本图的导线走向、实例编号和完整性均已检查，没有漏线或串线。确认后将批量设为已核验并保存。';if(short)message+=` 还有 ${short} 条短枝提示未处理；继续表示你确认保留它们。`;if(!confirm(message))return;"
assert s.count(old)==1;s=s.replace(old,'')
s=s.replace('async function save(confirmReview=false){','async function save(confirmReview=false,historyCaptured=false){')
s=s.replace("remember(captureState(),'确认整图复核完成');doc.review_status='reviewed';", "if(!historyCaptured)remember(captureState(),'确认整图复核完成');doc.review_status='reviewed';")
assert s.count('await save(true)}')==1;s=s.replace('await save(true)}','await save(true,true)}')
s=s.replace('<button id="batchAccept" class="primary">','<button id="batchAccept" class="primary" title="点击即表示本图所有导线、编号和完整性已经人工检查，随后批量确认并保存">')
p.write_text(s,encoding='utf-8')
report=ROOT/'audit/user_review_20261024/复核质量检查与预填说明.md';text=report.read_text(encoding='utf-8');text=text.replace('预填不会自动标为通过；取消确认不会改变复核状态；显式确认才批量通过；建议短枝清理可撤销。','预填不会自动标为通过；点击“检查无误，一键通过本图”才批量通过；建议短枝清理可撤销。一键通过无需再逐条改状态，整批操作也可一次撤销。');report.write_text(text,encoding='utf-8')
print('One click now confirms/saves the image; batch action is one undo step.')
