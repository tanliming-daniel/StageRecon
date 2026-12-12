"""Regression tests against the archived S10 exports. Run from multishot_s10."""
import json, pathlib
from collections import Counter
D=pathlib.Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def check():
    reports=[read(p) for p in (D/'check4').glob('*.json')]
    assert len(reports)==459
    for r in reports:
        pairs=[(u['shot'],u['sequence_id']) for u in r['ids']]
        assert len(pairs)==len(set(pairs)),r['p']
        for u in r['ids']:
            sources=u.get('sources',[])
            assert all(a['last']<b['first'] for a,b in zip(sources,sources[1:]))
    e16=read(D/'check4/S10E16_00016378_00016549.json')
    assert e16['joined']==[[29,0,2]]
    assert e16['changes']==[[29,1,0]]
    e20=read(D/'check4/S10E20_00001490_00001621.json')
    ids=[u['sequence_id'] for u in e20['ids']]
    assert len(set(ids))==3 and sorted(Counter(ids).values())==[1,2,2]
    e21=read(D/'check4/S10E21_00028963_00029323.json')
    assert [68,0,69] in e21['gaps']
    m=read(D/'metrics.json')
    for name in ('x70','y40','radius25','rot30'):
        assert m['final4'][name]==0
    for name in ('box140','z1','missing'):
        assert m['final4'][name]<m['audit'][name]
    print('PASS',len(reports),'packages')
if __name__=='__main__':check()
