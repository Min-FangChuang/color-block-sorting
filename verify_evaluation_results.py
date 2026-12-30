"""Recompute report counts from the two result folders. Python 3.11, standard library."""
from pathlib import Path
from collections import Counter
import json, math, sys
root=Path(__file__).resolve().parent/'results'
def read(folder, n):
    data=json.loads((folder/'summary.json').read_text(encoding='utf-8-sig'))
    rows={(r['case'],r['seed']):r for r in data}
    assert len(data)==len(rows)==n
    for (c,s),r in rows.items():
        assert c in 'ABCD' and r['model']=='sort800_b4_400000'
        assert r['success']==(r['stable']>=30)
        assert r['steps']<=1200 and (r['success'] or r['steps']==1200)
        assert r['goal']==[3.065 if c in 'AD' else 3.535,.8]
    return rows
def main(a,b):
    h,o=read(a,120),read(b,60)
    for split,src,seed in [('baseline',h,940101),('outer',h,980101),('ood',o,980101)]:
        part=[r for r in src.values() if r['split']==split]
        assert {(r['case'],r['seed']) for r in part}=={(c,seed+i) for c in 'ABCD' for i in range(15)}
        for r in part:
            x,y,z=r['start']
            m=max(abs(x-3.3),abs(y-.8))
            assert (m>.03)==(split=='ood')
            assert r['noise_seed']==(1700001 if split=='baseline' else 1700016)+r['seed']-seed
        print(split,len(part),'wins',sum(r['success'] for r in part),'lifts',sum(r.get('lifted',r['peak_mm']>=80) for r in part),'no close',sum(r['first_close'] is None for r in part))
    changes=Counter()
    for k,r in o.items():
        p=h[k]
        x,y=p['start'][:2]
        if abs(x-3.3)>=abs(y-.8):x+=math.copysign(.015,x-3.3)
        else:y+=math.copysign(.015,y-.8)
        assert math.dist((x,y),r['start'][:2])<.0061 and p['noise_seed']==r['noise_seed']
        changes[p['success'],r['success']]+=1
    print('Outer -> OOD (success booleans)',dict(changes))
    print('OOD',dict(Counter(r['status'] for r in o.values())))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    if len(sys.argv)==1:main(root/'holdout',root/'ood')
    elif len(sys.argv)==3:main(*map(Path,sys.argv[1:]))
    else:raise SystemExit('Usage: python verify_evaluation_results.py [holdout_dir ood_dir]')
