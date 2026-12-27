import urllib.request,json
from pathlib import Path
o=Path(__file__).resolve().parent
for u in ['https://api.github.com/repos/R3ab/ttpla_dataset/contents/splitting_dataset_txt','https://huggingface.co/api/datasets/grantmwilkinson/epri-transmission-ttpla']:
 try:
    d=json.load(urllib.request.urlopen(u,timeout=15))
    if type(d)==list:
        for f in d:
            print(f['name'])
            if f['name'].endswith('.txt'):
                (o/f['name']).write_bytes(urllib.request.urlopen(f['download_url']).read())
    else:print([s['rfilename'] for s in d['siblings']][:15],str(d.get('cardData',{}).get('dataset_info',{}))[-440:])
 except Exception as e:print(str(e))

