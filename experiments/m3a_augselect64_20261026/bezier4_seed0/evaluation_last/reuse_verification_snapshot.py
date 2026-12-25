"""Reuse predictions only when all model state tensors in best.pt and last.pt are identical."""
import argparse
import json
import shutil
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from data import sha256
from train import dump

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
    run=Path(args.run);a=torch.load(run/'best.pt',map_location='cpu',weights_only=True);b=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
    assert a['config']==b['config']
    assert a['model'].keys()==b['model'].keys()
    assert all(torch.equal(a['model'][k],b['model'][k]) for k in a['model']),'Models differ; run full_evaluate instead'
    source=run/'evaluation_best';target=run/'evaluation_last'
    summary=json.loads((source/'summary.json').read_text(encoding='utf-8'))
    assert summary['checkpoint_sha256']==sha256(run/'best.pt')
    shutil.copytree(source,target)
    summary['checkpoint']='last.pt';summary['checkpoint_sha256']=sha256(run/'last.pt')
    summary['evaluation_reused_from']='evaluation_best; all model state tensors exactly identical, no second inference'
    dump(target/'summary.json',summary)
    verification={'best_epoch':a['epoch'],'last_epoch':b['epoch'],'identical_model_tensors':len(a['model']),
                  'best_sha256':sha256(run/'best.pt'),'last_sha256':sha256(run/'last.pt'),'evaluation_reused':True}
    dump(run/'identical_checkpoint_verification.json',verification)
    shutil.copy2(Path(__file__),target/'reuse_verification_snapshot.py')
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
