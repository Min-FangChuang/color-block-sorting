"""Read-only Sort800 trajectory report. Optional argument: run directory."""
import sys,json
from collections import Counter
from pathlib import Path

def analyze(r,frames):
    if len(frames)!=r['steps'] or any(i!=f['k'] for i,f in enumerate(frames)):
        raise ValueError('Incomplete trace')
    last=frames[-1]
    flags=last['flags']
    lifted=[f for f in frames if f['flags']['lift']]
    over=[f for f in lifted if f['flags']['xy']]
    opened=next((f['k'] for f in lifted if f['gap_after']>=.060),None)
    open_cmd=next((f['k'] for f in lifted if f['action'][-1]>0),None)
    z=lambda f: (f['cube_after'][2]-r['start'][2])*1000
    close=next((f['k'] for f in frames if f['action'][-1]<0),None)
    if r['success']: tag='PASS'
    elif close is None: tag='NO_CLOSE'
    elif not lifted: tag='NO_LIFT'
    elif not over: tag='NEVER_OVER_GOAL'
    elif not flags['xy']: tag='LEFT_GOAL'
    elif z(last)>8: tag='HIGH_AT_GOAL'
    elif not flags['open']: tag='GAP_UNDER_60'
    else: tag='CHECK_STABILITY'
    return [r['case'],r['seed'],tag,close,over[0]['k'] if over else None,open_cmd,opened,
            round(z(last),1),round(last['gap_after']*1000,1),round(last['action'][-1],2)]
def main():
    root=Path(__file__).resolve().parent/'policy_eval800'
    d=Path(sys.argv[1]) if len(sys.argv)>1 else max(root.glob('K400_*/summary.json'),key=lambda p:p.stat().st_mtime).parent
    rows=json.loads((d/'summary.json').read_text())
    print(d,len(rows),'episodes')
    print('Case Seed Status Close OverGoal OpenCmd Gap60 EndDz_mm EndGap_mm EndCmd')
    counts=Counter()
    for r in sorted(rows,key=lambda x:(x['seed'],x['case'])):
        with (d/f"{r['case']}_{r['seed']}.jsonl").open() as log:
            values=analyze(r,[json.loads(l) for l in log if l.strip()])
        counts[values[2]]+=1
        if not r['success']: print(*['-' if v is None else v for v in values])
    print(dict(counts))
    print('OverGoal, OpenCmd and Gap60 are first steps after reaching 80 mm lift. Times are frame indices at 60 Hz.')
if __name__=='__main__': main()
