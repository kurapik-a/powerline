from pathlib import Path
p=Path(r'D:\DeepLearning\paper_work\transmission_line_dataset_v1_20261024\review100\reviewer.html')
s=p.read_text(encoding='utf-8')
old="ctx.strokeStyle='#ffb540'"
new="ctx.strokeStyle=$('instanceColors').checked&&c.physical_instance_id?instanceColor(c.physical_instance_id):'#ffb540'"
assert s.count(old)==2
s=s.replace(old,new)
s=s.replace('青色：中心线　橙色：Bézier','按实例着色时，同号片段同色；关闭后青色为中心线、橙色为 Bézier')
p.write_text(s,encoding='utf-8')
print('Instance colors now apply to both centerlines and Bezier curves.')
