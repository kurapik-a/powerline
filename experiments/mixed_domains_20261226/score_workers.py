from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,sys,time
M=Path(__file__).resolve().parent
def job(arm):
    for _ in range(600):
        if len(list((M/'cache'/arm).glob('*.pkl')))==79:break
        time.sleep(2)
    else:raise RuntimeError('incomplete maps for '+arm)
    subprocess.run([sys.executable,str(M/'monitor_eval.py'),arm],check=True)
with ThreadPoolExecutor(2) as pool:list(pool.map(job,'DECB'))
