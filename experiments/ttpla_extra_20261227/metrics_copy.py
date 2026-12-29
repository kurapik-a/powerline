"""Copy only established metrics into an isolated module; no training entry imports."""
import ast
from pathlib import Path
m=Path(__file__).resolve().parent
e=m.parent
c=e.parent/'PowerLine-Curve-Detection'
s=['from __future__ import annotations','import numpy as np, cv2','from scipy.spatial import cKDTree','from skimage.morphology import skeletonize','from pycocotools import mask as masklib']
for path,names in [(c/'local_data.py',['sample_line']),(c/'local_graph.py',['length']),
 (e/'ttpla_zeroshot_20261226/eval_ttpla_zeroshot.py',['_sample_paths','_score_one','_agg_run']),
 (e/'pre_unseal_benchmarks_20261227/run_public_baselines.py',['trace_prob_skeleton','_rle','_proposals_from_prob'])]:
    source=path.read_text(encoding='utf-8-sig')
    defs={f.name:f for f in ast.parse(source).body if isinstance(f,ast.FunctionDef)}
    for name in names:s.append(ast.get_source_segment(source,defs[name]))
(m/'metrics.py').write_text('\n\n'.join(s)+'\n',encoding='utf8')

