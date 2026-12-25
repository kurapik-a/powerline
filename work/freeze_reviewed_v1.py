from pathlib import Path
import json, shutil, hashlib, datetime

root = Path(r'D:\DeepLearning\paper_work')
src = Path((root/'work/latest_acceptance_path.txt').read_text(encoding='utf-8'))
stats = json.loads((src/'qa/summary.json').read_text(encoding='utf-8'))
assert stats['images'] == stats['human_confirmed_images'] == stats['structure_passed_images'] == 100
assert not stats['issue_images'] and not stats['warning_images'] and stats['source_files_unchanged']
out = src.parent/'reviewed_curves_gold_v1_20261025'
assert not out.exists(), 'Never overwrite a frozen release'
shutil.copytree(src,out)
stats.update(snapshot_directory=str(out), research_acceptance='human_reviewed_and_automated_structure_checked; not independent full semantic visual audit')
(out/'qa/summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
for p in (out/'labels').glob('*.json'):
    d=json.loads(p.read_text(encoding='utf-8'))
    d['schema_version']='powerline_curves_1.0'
    d['qa_status']='human_reviewed_and_structure_checked'
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'README_验收结果.md').write_text('''# 人工曲线标签 gold v1（研究起步版本）

冻结日期：2026-10-25。100 张均人工确认并通过自动格式/几何检查；64 训练、22 验证、14 测试。942 个图内物理实例、1018 个可见片段、1804 段编辑器拟合 Bézier。

第 67 和 76 张的末端回折已经修正，本次无结构错误或警告。源人工标签没有被脚本修改。source_annotations 保留逐字节副本，manifest 保存源 SHA-256；labels 按实例聚合可见片段，不跨遮挡硬连接。

gold 是此轮人工确认的参考标签版本名，不表示已由第二位标注者逐图独立复核。目标完整性、密集导线身份和真实遮挡可见性仍有研究质量边界。Mask 来源待确认，group_id/track_id 未补造。空 ignore 列表不证明不存在模糊区域。当前数据划分不是经机位/视频元数据验证的独立划分。

M2 以 polyline_xy 为统一参照，重新拟合各表示，不以旧 Bézier 当作真值。仅训练/验证图参与 M2 选参，测试图封存。后续人工标签修改须创建新版本，不更新此冻结目录。
''',encoding='utf-8')
files={str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file()}
(out/'release_sha256.json').write_text(json.dumps(files,indent=2),encoding='utf-8')
(root/'work/latest_gold_path.txt').write_text(str(out),encoding='utf-8')
print(out)
