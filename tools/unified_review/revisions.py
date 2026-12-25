"""Immutable, per-image sidecar labels. Only referenced versions are active."""
import base64
import io
import json
import math
import secrets
from datetime import datetime
from pathlib import Path
from PIL import Image

def require(condition, msg):
    if not condition:
        raise ValueError(msg)

def as_lines(doc):
    return [dict(id=i['instance_id'],parts=[dict(id=f['fragment_id'],xy=f['polyline_xy'])
                  for f in i['fragments']]) for i in doc['instances']]

def fine_document(source, lines, width, height):
    require(isinstance(lines,list) and len(lines)<=500,'实例数量异常')
    old={str(i['instance_id']):i for i in source['instances']}
    result=[];ids=set();parts=set()
    for line in lines:
        lid=line['id']
        require(isinstance(lid,str) and lid.isascii() and lid.isdigit() and len(lid)<=12 and lid not in ids,'实例 ID 重复或格式异常')
        ids.add(lid)
        obj=dict(old.get(lid,{}))
        obj.update(instance_id=lid,fragments=[],occluded_geometry_ground_truth_available=False)
        for k in ['track_id','group_id']:obj.setdefault(k,None)
        obj['fragment_order_rule']='manual_storage_order'
        for f in line['parts']:
            fid=f['id']
            require(isinstance(fid,str) and 0<len(fid)<=100 and fid not in parts,'片段编号重复')
            parts.add(fid)
            xy=f['xy']
            require(isinstance(xy,list) and len(xy)>=2,'每段线至少需要两个点')
            for pt in xy:
                require(len(pt)==2 and all(type(x) in (int,float) and math.isfinite(x) for x in pt)
                        and 0<=pt[0]<width and 0<=pt[1]<height,'点坐标越界')
            length=sum(math.dist(a,b) for a,b in zip(xy,xy[1:]))
            require(length>0,'不能保存零长度线段')
            obj['fragments'].append(dict(fragment_id=fid,polyline_xy=xy,length_px=length,
                visibility='observed_candidate',visibility_provenance='manual_revision_pending_review',
                curve_review_status='pending_review'))
        require(obj['fragments'],'实例中没有线段')
        result.append(obj)
    source.update(instances=result,schema_version='visible_polylines_revision_v1',
                  annotation_status='human_revision_pending_review',qa_status='pending_review',
                  all_target_instances_confirmed_by_annotator=False,training_ready=False)
    return source

def create(directory,item,paths,source,data):
    stamp=datetime.now().astimezone()
    vid=stamp.strftime('%Y%m%d_%H%M%S_%f')+'_'+secrets.token_hex(4)
    folder=Path('revisions')/item['phase']/item['split']/item['id']/vid
    file=item['id']+('.json' if item['phase']=='fine' else '.png')
    info=dict(image_id=item['id'],split=item['split'],phase=item['phase'],id=vid,
              file=(folder/file).as_posix(),source=item['source'],source_sha256=item['sha'],
              created=stamp.isoformat(timespec='seconds'),parent=data.get('parent'),
              baseline=item.get('choice'),authoring='manual_revision_pending_review')
    with Image.open(paths['rgb']) as rgb:w,h=rgb.size
    if item['phase']=='fine':
        doc=fine_document(source,data['lines'],w,h)
        doc['revision']=info
        raw=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8')
    else:
        pixels=base64.b64decode(data['pixels'],validate=True)
        require(len(pixels)==w*h and set(pixels)<={0,1},'必须是原尺寸的 0/1 Mask')
        im=Image.frombytes('L',(w,h),pixels)
        buf=io.BytesIO();im.save(buf,format='PNG')
        raw=buf.getvalue()
    dest=directory/folder
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/file).open('xb') as f:f.write(raw)
    with (dest/'revision.json').open('x',encoding='utf8') as f:
        json.dump(info,f,ensure_ascii=False,indent=2)
    return info
