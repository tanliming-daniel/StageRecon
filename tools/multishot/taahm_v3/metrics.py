import json,glob,collections
from pathlib import Path
read=lambda p:json.loads(Path(p).read_bytes())
summary={}
for name in ['audit','final4']:
 rows=read('v3/'+name+'.json')
 summary[name]=dict(views=len(rows),missing=sum(r['miss'] for r in rows),x70=sum(r['peak'][1]>70 for r in rows),y40=sum(r['peak'][2]>40 for r in rows),radius25=sum(r['peak'][3]>25 for r in rows),rot30=sum(r['peak'][6]>30 for r in rows),box140=sum(r['peak'][7]>140 for r in rows),z1=sum(r['peak'][8]>1 for r in rows))
data=[read(f) for f in Path('v3/check4').glob('*.json')]
summary['changes']={k:sum(len(r[k]) for r in data) for k in ('changes','removed','review','gaps','joined')}
summary['changed_packages']=sum(bool(d['changes'] or d['joined']) for d in data)
summary['packages']=len(data)
summary['frames']=sum(read(f)['frames'] for f in Path('.').glob('S*/*/timeline.json'))
print(summary)
Path('v3/metrics.json').write_text(json.dumps(summary,indent=1))
