"""Full split training; val never contributes gradients. Keeps the four-image entry intact."""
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
from data import ROOT, LABELS, read_sample, sha256
from model import CurveDetector
from loss import criterion
from train import dump, protected_hashes
from augmentation import parameters,augment_sample
from selection import selection_key,validation_detection


def load_splits(cfg):
    samples={}; manifest=[]
    for split,count in [('train',64),('val',22)]:
        ids=(LABELS.parent/f'{split}.txt').read_text(encoding='utf-8-sig').split()
        assert len(ids)==len(set(ids))==count
        samples[split]=[]
        for image_id in sorted(ids):
            s=read_sample(image_id,cfg['representation'],split,cfg['queries'],cfg['slots'])
            s['target']=[t.cuda() for t in s['target']]
            # Keep native-resolution RGB on CPU. No stale features when finetuning.
            samples[split].append(s)
            manifest.append({'image_id':image_id,'split':split,'label_sha256':s['sha256'],
                'image_sha256':sha256(s['doc']['image_path']),'shape':s['shape'],
                'instances':len(s['target']),'fragments':sum(len(t) for t in s['target'])})
    assert set(x['doc']['image_id'] for x in samples['train']).isdisjoint(x['doc']['image_id'] for x in samples['val'])
    assert len(list(LABELS.glob('*.json')))==86
    return samples,manifest


def forward(model,s,amp):
    with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
        return model(images=s['image'].cuda(),shape=s['shape'],padded_shape=s['padded_shape'])


@torch.no_grad()
def validation_loss(model,samples,cfg):
    model.eval();rows=[]
    for s in samples:
        _,r=criterion(forward(model,s,cfg['amp']),s['target'],cfg['representation'])
        rows.append({'image_id':s['doc']['image_id'],**r})
    return {k:float(np.mean([r[k] for r in rows])) for k in ['loss','object','fragment','geometry','endpoint','control']},rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default=str(Path(__file__).parent/'configs/baseline64.json'))
    ap.add_argument('--representation',required=True,choices=['bezier_4','polyline_16'])
    ap.add_argument('--out',required=True)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding='utf-8'));cfg['representation']=args.representation
    out=Path(args.out)
    if args.resume:
        saved=json.loads((out/'config.json').read_text(encoding='utf-8'))
        assert all(saved[k]==v for k,v in cfg.items()),'Resume config changed'
        cfg=saved
    else:
        out.mkdir(parents=True,exist_ok=False)
        cfg['started_beijing']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat();dump(out/'config.json',cfg)
    started=time.perf_counter()
    torch.set_num_threads(4);random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark=False
    before=protected_hashes()
    if args.resume:
        assert before==json.loads((out/'protected_hashes_before.json').read_text(encoding='utf-8'))
    else:
        dump(out/'protected_hashes_before.json',before)
        src=out/'source';src.mkdir()
        for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,src/p.name)
        shutil.copy2(ROOT/'tools/m2_representation_study.py',src/'m2_representation_study.py')
        dump(out/'source_hashes.json',{p.name:sha256(p) for p in src.glob('*.py')})
        (out/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    model=CurveDetector(cfg['representation'],cfg['dim'],cfg['queries'],cfg['slots'],cfg['freeze_backbone']).cuda()
    samples,manifest=load_splits(cfg);dump(out/'manifest.json',manifest)
    env={'python':sys.version,'executable':sys.executable,'torch':torch.__version__,'torchvision':torchvision.__version__,
         'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'parameters':sum(p.numel() for p in model.parameters()),
         'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
         'pretrained_sha256':sha256(ROOT/'PowerLine-Curve-Detection/weights/resnet18-f37072fd.pth'),
         'seed_note':'fixed seed and identical epoch permutations; bitwise CUDA determinism not forced'}
    dump(out/'environment.json',env)
    backbone=[p for p in model.backbone.parameters() if p.requires_grad]
    head=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.')]
    opt=torch.optim.AdamW([{'params':backbone,'base_lr':cfg['backbone_lr']},{'params':head,'base_lr':cfg['lr']}],weight_decay=cfg['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['amp'],init_scale=1024)
    start_epoch=1;best_loss=float('inf');best_epoch=None;history=[];skips=0;offset=0
    detect_selection=cfg.get('selection_metric')=='instance_f1_4px'
    best_key=(-1.,-1.,float('-inf'));best_loss_epoch=None
    if args.resume:
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['torch_rng_state']);torch.cuda.set_rng_state_all(state['cuda_rng_state'])
        start_epoch=state['epoch']+1;best_loss=state['best_loss'];best_epoch=state['best_epoch'];skips=state['skips'];offset=state['elapsed_s']
        history=state['history']
        best_key=tuple(state.get('best_key',best_key));best_loss_epoch=state.get('best_loss_epoch')
        # A restart resumes only a completed epoch: truncate logs beyond checkpoint.
        for name,key,limit in [('training.jsonl','epoch',state['epoch']),('epoch_history.jsonl','epoch',state['epoch'])]:
            p=out/name
            if p.exists():p.write_text(''.join(x+'\n' for x in p.read_text().splitlines() if json.loads(x)[key]<=limit),encoding='utf-8')
    total=cfg['epochs']*64;warm=cfg['warmup_epochs']*64
    with (out/'training.jsonl').open('a',encoding='utf-8',buffering=1) as log,(out/'epoch_history.jsonl').open('a',encoding='utf-8',buffering=1) as elog:
        for epoch in range(start_epoch,cfg['epochs']+1):
            model.train();rows=[]
            order=torch.randperm(64,generator=torch.Generator().manual_seed(cfg['seed']+epoch)).tolist()
            for batch,idx in enumerate(order):
                s=samples['train'][idx];assert s['doc']['split']=='train'
                if isinstance(cfg['augmentation'],dict):
                    s=augment_sample(s,parameters(cfg['augmentation'],cfg['seed'],epoch,idx))
                step=(epoch-1)*64+batch+1
                factor=step/warm if step<=warm else cfg['final_lr_fraction']+(1-cfg['final_lr_fraction'])*.5*(1+math.cos(math.pi*(step-warm)/(total-warm)))
                for group in opt.param_groups:group['lr']=group['base_lr']*factor
                opt.zero_grad(set_to_none=True)
                loss,r=criterion(forward(model,s,cfg['amp']),s['target'],cfg['representation'])
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                scaler.scale(loss).backward();scaler.unscale_(opt)
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_norm'])
                finite=bool(torch.isfinite(norm))
                if not finite and not cfg['amp']:raise FloatingPointError('Nonfinite FP32 gradient')
                scaler.step(opt);scaler.update();skips+=int(not finite)
                r.update(epoch=epoch,step=step,image_id=s['doc']['image_id'],optimizer_update=finite,amp_scale=scaler.get_scale(),head_lr=opt.param_groups[-1]['lr'])
                if 'augmentation' in s:r['augmentation']=s['augmentation']
                log.write(json.dumps(r)+'\n');rows.append(r)
            summary={'epoch':epoch,'train_loss':float(np.mean([r['loss'] for r in rows])),
                     'elapsed_s':offset+time.perf_counter()-started,'skipped_updates_total':skips}
            if epoch%cfg['eval_every_epochs']==0 or epoch==cfg['epochs']:
                val,details=validation_loss(model,samples['val'],cfg)
                summary['val_loss']=val['loss'];dump(out/f'validation_loss_epoch{epoch:03d}.json',{'summary':val,'images':details})
                if val['loss']<best_loss:
                    best_loss=val['loss'];best_loss_epoch=epoch
                    if not detect_selection:best_epoch=epoch
                    torch.save({'model':model.state_dict(),'config':cfg,'epoch':epoch,'selection_val_loss':best_loss},out/('best_loss.pt' if detect_selection else 'best.pt'))
                if detect_selection:
                    detection=validation_detection(model,samples['val'],cfg)
                    dump(out/f'validation_detection_epoch{epoch:03d}.json',detection)
                    key=selection_key(detection['summary'],val['loss'])
                    summary.update(val_instance_f1_4px=key[0],val_instance_f1_8px=key[1],
                                   val_fragment_f1_4px=detection['summary']['detection']['4']['fragment']['f1'],
                                   val_empty_image_fp=detection['summary']['empty_image_false_positive_instances'])
                    if key>best_key:
                        best_key=key;best_epoch=epoch
                        torch.save({'model':model.state_dict(),'config':cfg,'epoch':epoch,'selection_key':key,
                                    'selection_val_loss':val['loss']},out/'best.pt')
                if cfg.get('save_each_validation_checkpoint'):
                    folder=out/'checkpoints';folder.mkdir(exist_ok=True)
                    torch.save({'model':model.state_dict(),'config':cfg,'epoch':epoch},folder/f'epoch{epoch:03d}.pt')
            history.append(summary);elog.write(json.dumps(summary)+'\n');print(json.dumps(summary),flush=True)
            # Save restart state every five epochs, and final even if not divisible by five.
            if epoch%cfg['eval_every_epochs']==0 or epoch==cfg['epochs']:
                state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),
                       'config':cfg,'epoch':epoch,'best_loss':best_loss,'best_epoch':best_epoch,'history':history,'skips':skips,
                       'best_key':best_key,'best_loss_epoch':best_loss_epoch,
                       'elapsed_s':summary['elapsed_s'],'torch_rng_state':torch.get_rng_state(),'cuda_rng_state':torch.cuda.get_rng_state_all()}
                torch.save(state,out/'last.pt')
                dump(out/'status.json',{'status':'training','epoch':epoch,'best_epoch':best_epoch,'minimum_val_loss':best_loss,
                                       'best_loss_epoch':best_loss_epoch,'best_selection_key':best_key if detect_selection else None})
    after=protected_hashes();assert before==after,'Protected labels changed'
    dump(out/'integrity_check.json',{'unchanged':True,'files_hashed':len(before),'test_geometry_parsed':False})
    dump(out/'status.json',{'status':'training_complete_evaluation_pending','epochs':cfg['epochs'],'image_presentations':total,
         'optimizer_updates':total-skips,'skipped_updates':skips,'best_epoch':best_epoch,'best_val_loss':best_loss,
         'best_loss_epoch':best_loss_epoch,'best_selection_key':best_key if detect_selection else None,
         'elapsed_s':offset+time.perf_counter()-started,'peak_cuda_allocated_mb':torch.cuda.max_memory_allocated()/2**20})


if __name__=='__main__':main()
