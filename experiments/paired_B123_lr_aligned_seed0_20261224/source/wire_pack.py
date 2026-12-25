"""Check frozen sources and both candidate sets before exporting train labels only."""
from wire_audit import out, root, voc, read, ids, sha
from PIL import Image
import csv, zipfile

folder = out / 'clean_train'

def rows(name):
    with (folder / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def pack():
    sources = read(out / 'sources.json')
    assert all(sha(root / k) == v for k, v in sources.items())
    data = rows('release.csv')
    train = ids(voc / 'ImageSets/Segmentation/train.txt')
    assert len(train) == len(data) == 1492 and {x['image'] for x in data} == train
    checks = rows('crosscheck.csv')
    assert len(checks) == 63 and {x['image'] for x in checks} < train
    assert all(int(x[k+'_cov4']) >= int(x['raw_cov4']) for x in checks for k in ('png','vec'))
    files = [folder / name for name in ['release.csv', 'crosscheck.csv', 'README.md']]
    for x in data:
        i = x['image']
        png = folder / 'masks' / (i + '.png')
        vec = folder / 'centerlines' / (i + '.json')
        assert sources[x['input']] == x['sha']
        assert sha(png) == x['png_sha'] and sha(vec) == x['vector_sha']
        doc = read(vec)
        assert doc['image_id'] == i and doc['source_sha256'] == x['sha']
        assert x['split'] == doc['split'] == 'train'
        assert x['status'] == doc['status'] == 'auto_suggested' and doc['training_ready'] is False
        with Image.open(png) as im:
            assert im.size == (doc['width'], doc['height'])
            assert im.getextrema() == (0, int(bool(doc['paths']))) == (0, 1-int(x['empty']))
        files.extend([png, vec])
    for key in ('zig0','end0','zig_png','end_png','zig_vec','end_vec','empty','px','pending'):
        print(key, sum(int(x[key]) for x in data), sum(int(x[key])>0 for x in data))
    for k in ('raw','png','vec'):
        def total(field):
            return sum(float(x[k+'_'+field]) for x in checks)
        print(k, total('cov2')/total('M'), total('cov4')/total('M'), total('dist')/total('M'))
    path = out / 'clean_train_1492.zip'
    with zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(out))
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist()) == 2987 and z.testzip() is None
    print(len(sources), path, path.stat().st_size, sha(path))

if __name__ == '__main__':
    pack()
