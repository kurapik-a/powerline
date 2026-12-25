import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from detection_metrics import score_image,maximum_valid_matching
from data import ROOT

def line(x,y0=0,y1=100):return np.array([[x,y0],[x,y1]],float)
def check():
    tests=[]
    a,b=line(10),line(30)
    r=score_image([[a[::-1]],[b]],[[a],[b]])
    assert r['detection']['2']['instance']['tp']==2;tests.append('reversal_and_exact')
    r=score_image([[a],[a],[b]],[[a],[b]])
    assert r['detection']['2']['instance']['tp']==2 and r['detection']['2']['instance']['fp']==1;tests.append('duplicate_is_fp')
    r=score_image([[a]],[[a],[b]])
    assert r['detection']['2']['instance']['fn']==1;tests.append('missing_is_fn')
    r=score_image([[a,b]],[[a],[b]])
    assert r['detection']['4']['fragment']['tp']==2 and r['detection']['4']['instance']['tp']==0
    assert r['association_at4px']['pred_instances_covering_multiple_gt_instances']==1;tests.append('merged_identity_is_not_tp')
    r=score_image([[a],[b]],[[a,b]])
    assert r['detection']['4']['instance']['tp']==0 and r['association_at4px']['gt_instances_split_across_multiple_pred_instances']==1;tests.append('split_identity_is_not_tp')
    r=score_image([[a+np.array([3,0])]],[[a]])
    assert r['detection']['2']['fragment']['tp']==0 and r['detection']['4']['fragment']['tp']==1;tests.append('distance_threshold')
    r=score_image([[line(10,30,70)]],[[a]])
    assert r['detection']['8']['fragment']['tp']==0;tests.append('short_partial_curve_rejected')
    r=score_image([[]],[])
    assert r['detection']['4']['instance']['fp']==1;tests.append('empty_geometry_query_is_fp')
    r=score_image([],[[a]])
    assert r['detection']['4']['instance']['fn']==1;tests.append('zero_prediction')
    valid=np.array([[True,True],[True,False]])
    assert len(maximum_valid_matching(valid,np.array([[0.,1.],[1.,0.]])))==2;tests.append('maximum_cardinality_not_greedy')
    five=[line(10+i*20) for i in range(5)]
    r=score_image([[p[::-1] for p in five[::-1]]],[five])
    assert r['detection']['4']['instance']['tp']==1;tests.append('five_fragment_permutation')
    result={'protocol':'m3a_detection_v1','tests_passed':tests}
    (ROOT/'experiments/m3a_baseline64_20261025/metric_self_tests.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':check()
