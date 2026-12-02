"""Relay H100 render inputs through the local machine's SSH aliases."""
import subprocess as sp,time,tempfile,sys,re,os
from pathlib import Path
D=Path(__file__).resolve().parent
src=os.environ['MULTISHOT_DISPATCH']
dst=os.environ['MULTISHOT_INBOX']
h100=os.environ.get('MULTISHOT_SOURCE_HOST','H100')
target_host=os.environ.get('MULTISHOT_RENDER_HOST','target-server')
opts=['-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=25','-o','ServerAliveCountMax=3']
while True:
    try:
        names=check(['ssh',*opts,h100,'find '+src+" -maxdepth 1 -name '*.tar' -printf '%f\\n'"])
        if names:
            existing=set(check(['ssh',*opts,target_host,"find "+dst+" -maxdepth 1 -name '*.tar' -printf '%f\\n'"]).splitlines())
            for name in sorted(set(names.splitlines())-existing):
                if not re.fullmatch(r'S\d\dE\d\d_\d{8}_\d{8}\.tar',name):raise ValueError(name)
                with tempfile.TemporaryDirectory(dir=D) as tmp:
                    buf=Path(tmp)/name
                    check(['scp',*opts,h100+':'+src+'/'+name,str(buf)])
                    check(['scp',*opts,str(buf),target_host+':'+dst+'/'+name+'.part'])
                    check(['ssh',*opts,target_host,f'mv {dst}/{name}.part {dst}/{name}'])
                print('Delivered',name,flush=True)
    except Exception as e:print('Retry:',str(e),flush=True)
    time.sleep(20)
