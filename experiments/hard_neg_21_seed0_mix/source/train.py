import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torchvision
from data import ROOT, DATA_ROOT, read_sample, sha256
from model import CurveDetector
from loss import criterion
from evaluate import evaluate


def dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def protected_hashes():
    paths = [DATA_ROOT/'transmission_line_dataset_v1_20261024/review100/annotations',
             DATA_ROOT/'transmission_line_dataset_v1_20261024/exports/reviewed_curves_gold_v1_20261025',
             DATA_ROOT/'experiments/m2_goldv1_20261025_v3/labels_train_val',
             DATA_ROOT/'transmission_line_dataset_v1_20261024/exports/reviewed_curves_gold_v1_1_20261215',
             DATA_ROOT/'experiments/gold_v1_1_20261215/labels_train_val',
             DATA_ROOT/'transmission_line_dataset_v1_20261024/exports/train_mask_manifest_v2_20261215']
    # Hashing opaque bytes checks integrity; test geometry is not parsed or used.
    return {str(p.relative_to(DATA_ROOT)):sha256(p) for base in paths if base.exists() for p in base.rglob('*') if p.is_file()}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default=str(Path(__file__).parent/'configs/overfit4.json'))
    ap.add_argument('--out',required=True)
    ap.add_argument('--representation',choices=['bezier_4','polyline_16'])
    ap.add_argument('--steps',type=int)
    args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.representation: cfg['representation']=args.representation
    if args.steps: cfg['steps']=args.steps
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    cfg['started_beijing']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    dump(out/'config.json',cfg)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    before=protected_hashes(); dump(out/'protected_hashes_before.json',before)
    code=out/'source'; code.mkdir()
    for f in Path(__file__).parent.glob('*.py'): shutil.copy2(f,code/f.name)
    shutil.copy2(ROOT/'tools/m2_representation_study.py',code/'m2_representation_study.py')
    dump(out/'source_hashes.json',{p.name:sha256(p) for p in code.glob('*.py')})
    env={'python':sys.version,'executable':sys.executable,'torch':torch.__version__,'torchvision':torchvision.__version__,
         'cuda_runtime':torch.version.cuda,'device':torch.cuda.get_device_name(),'capability':torch.cuda.get_device_capability(),
         'arch_list':torch.cuda.get_arch_list(),'weight_source':'https://download.pytorch.org/models/resnet18-f37072fd.pth',
         'weights_sha256':sha256(ROOT/'PowerLine-Curve-Detection/weights/resnet18-f37072fd.pth'),
         'determinism':'seed fixed, CUDA bitwise determinism not enforced'}
    dump(out/'environment.json',env)
    (out/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    model=CurveDetector(cfg['representation'],cfg['dim'],cfg['queries'],cfg['slots'],cfg['freeze_backbone']).cuda()
    model.eval()
    samples=[]; manifest=[]
    for image_id in cfg['image_ids']:
        s=read_sample(image_id,cfg['representation'],queries=cfg['queries'],slots=cfg['slots'])
        s['target']=[t.cuda() for t in s['target']]
        s['image']=s['image'].cuda()
        with torch.no_grad(): s['features']=[x.detach() for x in model.features(s['image'])]
        manifest.append({'image_id':image_id,'split':'train','label_sha256':s['sha256'],
                         'image_sha256':sha256(s['doc']['image_path']),'original_shape':s['shape'],
                         'padded_shape':s['padded_shape'],'instances':len(s['target']),
                         'fragments':sum(len(t) for t in s['target'])})
        samples.append(s)
    if not cfg['freeze_backbone']:
        raise ValueError('This diagnostic caches frozen features; full finetuning needs an uncached training loop')
    dump(out/'manifest.json',manifest)
    env['parameters_total']=sum(p.numel() for p in model.parameters())
    env['parameters_trainable']=sum(p.numel() for p in model.parameters() if p.requires_grad)
    dump(out/'environment.json',env)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['amp'],init_scale=1024)
    initial=evaluate(model,samples,cfg['representation'],cfg['confidence'])
    dump(out/'initial_metrics.json',initial)
    history=[]; evaluations=[]
    with (out/'training.jsonl').open('w',encoding='utf-8',buffering=1) as log:
        for step in range(1,cfg['steps']+1):
            model.train(); s=samples[(step-1)%len(samples)]
            lr=cfg['lr']*(cfg['final_lr_fraction']+(1-cfg['final_lr_fraction'])*.5*(1+math.cos(math.pi*(step-1)/cfg['steps'])))
            for group in opt.param_groups: group['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=cfg['amp']):
                output=model(features=s['features'],shape=s['shape'],padded_shape=s['padded_shape'])
            # Matching and geometry are FP32 even under AMP.
            loss, row=criterion(output,s['target'],cfg['representation'])
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            finite_grad=bool(torch.isfinite(grad))
            if not finite_grad and not cfg['amp']: raise FloatingPointError('Nonfinite FP32 gradient')
            scaler.step(opt); scaler.update()
            row.update(step=step,image_id=s['doc']['image_id'],lr=lr,grad_norm=float(grad) if finite_grad else None,
                       optimizer_update=finite_grad,amp_scale=scaler.get_scale(),elapsed_s=time.perf_counter()-started)
            log.write(json.dumps(row)+'\n'); history.append(row)
            if step%50==0: print(json.dumps(row),flush=True)
            if step%cfg['eval_every']==0 or step==cfg['steps']:
                ev=evaluate(model,samples,cfg['representation'],cfg['confidence'])
                dump(out/f'metrics_step{step:04d}.json',ev)
                evaluations.append({'step':step,**{k:ev[k] for k in ('matched_fragment_mean_px','max_fragment_endpoint_px','counts_exact')}})
                print('EVAL '+json.dumps(evaluations[-1]),flush=True)
    viz=out/'predictions'; viz.mkdir()
    final=evaluate(model,samples,cfg['representation'],cfg['confidence'],viz)
    gate=cfg['diagnostic_gate']
    final['diagnostic_pass'] = bool(final['counts_exact'] and final['matched_fragment_mean_px'] is not None and
        final['matched_fragment_mean_px']<=gate['mean_curve_error_px_max'] and
        final['max_fragment_endpoint_px']<=gate['max_fragment_endpoint_error_px_max'])
    final['elapsed_s']=time.perf_counter()-started
    final['peak_cuda_allocated_mb']=torch.cuda.max_memory_allocated()/2**20
    final['stage']='four training images only; no validation/test model evaluation'
    dump(out/'final_metrics.json',final); dump(out/'evaluation_history.json',evaluations)
    # Fixed final-step checkpoint: no best-checkpoint claims or test-based selection.
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),
                'config':cfg,'step':cfg['steps'],'torch_rng_state':torch.get_rng_state(),
                'cuda_rng_state':torch.cuda.get_rng_state_all()},out/'final.pt')
    after=protected_hashes()
    dump(out/'integrity_check.json',{'unchanged':before==after,'files_hashed':len(before),
         'changed':[p for p in set(before)|set(after) if before.get(p)!=after.get(p)],
         'note':'test files hashed as opaque bytes only; no test geometry parsed'})
    assert before==after,'Protected labels changed during run'
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for image_id in cfg['image_ids']:
        r=[x for x in history if x['image_id']==image_id]
        axs[0].plot([x['step'] for x in r],[x['loss'] for x in r],label=image_id,alpha=.8)
    axs[0].set(xlabel='Optimizer step',ylabel='Training loss',yscale='log');axs[0].legend(fontsize=6)
    axs[1].plot([x['step'] for x in evaluations],[x['matched_fragment_mean_px'] for x in evaluations],marker='o')
    axs[1].set(xlabel='Optimizer step',ylabel='Matched active fragment mean distance (px)')
    fig.suptitle('Four-image training diagnostic (not validation/test performance)')
    fig.tight_layout();fig.savefig(out/'learning_curve.png',dpi=160);plt.close(fig)
    print('FINAL '+json.dumps({k:final[k] for k in ('diagnostic_pass','matched_fragment_mean_px','max_fragment_endpoint_px','counts_exact','elapsed_s','peak_cuda_allocated_mb')}),flush=True)


if __name__=='__main__': main()
