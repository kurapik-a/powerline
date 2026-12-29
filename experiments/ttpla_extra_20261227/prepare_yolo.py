from pathlib import Path
import zipfile
v=Path(__file__).resolve().parent/'vendor'
with zipfile.ZipFile(v/'yolact.zip') as z:
    for name in ('layers/modules/multibox_loss.py','yolact.py'):
        f='yolact-master/'+name
        s=z.read(f).decode('utf8')
        def replace(a,b):
            global s
            assert s.count(a)==(2 if 'for idx in range(mask_data' in a else 1),a
            s=s.replace(a,b)
        if name=='yolact.py':
            replace('    def freeze_bn(self, enable=False):','        return self\n\n    def freeze_bn(self, enable=False):')
            replace("Multiple GPUs detected! Turning off JIT.","JIT disabled for compatibility.")
            replace('                                    h = w\n','                                    h = w * cfg._tmp_img_w / cfg._tmp_img_h\n')
            replace('use_jit = torch.cuda.device_count() <= 1','use_jit = False')
            replace('torch.Tensor(prior_data, device=device)','torch.tensor(prior_data, device=device, dtype=torch.float32)')
            replace('w = scale * ar / cfg.max_size','w = scale * ar / cfg._tmp_img_w')
            replace('h = scale / ar / cfg.max_size','h = scale / ar / cfg._tmp_img_h')
        else:
            replace('            match(self.pos_threshold,','''            if truths.numel()==0:
                loc_t[idx].zero_()
                gt_box_t[idx].zero_()
                conf_t[idx].zero_()
                idx_t[idx].zero_()
                continue
            match(self.pos_threshold,''')
            replace('num_pos.data.sum().float()','num_pos.data.sum().float().clamp(min=1)')
            replace('            cur_class_t = class_t[idx]','''            cur_class_t = class_t[idx]
            if not len(cur_class_t):
                loss_s += F.softplus(cur_segment).sum()
                continue''')
            replace('        for idx in range(mask_data.size(0)):\n            with torch.no_grad():','        for idx in range(mask_data.size(0)):\n            if not len(masks[idx]):continue\n            with torch.no_grad():')
        (v/f).write_text(s,encoding='utf8')

