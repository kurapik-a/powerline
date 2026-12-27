import sys,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
p=Path(__file__).with_name('paired_eval.py')
def run(t):subprocess.run([sys.executable,str(p),t],check=True)
with ThreadPoolExecutor(3) as pool:list(pool.map(run,sys.argv[1:]))
