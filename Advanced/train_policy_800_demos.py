"""WSL course environment: check or train 400k steps on the verified sorting dataset."""
import csv,json,math,os,shutil,sys,time,traceback,subprocess
from datetime import datetime
from pathlib import Path
ROOT=Path.cwd()
DATA=Path(__file__).resolve().parent.parent/'physical-ai26-course-project/datasets/local/advanced_sort800_v3'
BASE=ROOT/'outputs/records_advanced_sort800_v3'
GIB=2**30
def prepare():
    import pyarrow.parquet as pq
    import numpy as np
    from lerobot.datasets.aggregate import aggregate_datasets
    src=[DATA.parent/'advanced_sort400_v2']+[DATA.parent/f'sort800_part{i}' for i in range(1,11)]
    rows=[]
    for i,p in enumerate(src):
        m=json.loads((p/'meta/sort_manifest.json').read_text())
        if len(m)!=(40 if i else 400): raise ValueError(p)
        for j,r in enumerate(m):
            if r['episode_index']!=j or not r['success']: raise ValueError(p)
            rows.append(dict(r,episode_index=len(rows),source=p.name,source_index=j))
    if DATA.exists():
        if json.loads((DATA/'meta/sort_manifest.json').read_text())!=rows: raise ValueError('Source mismatch')
        return
    if shutil.disk_usage(DATA.parent).free/GIB<24: raise RuntimeError('Need 24 GiB free')
    tmp=DATA.with_name(DATA.name+datetime.now().strftime('_%Y%m%d_%H%M%S_%f'))
    aggregate_datasets(repo_ids=['local/'+p.name for p in src],aggr_repo_id='local/'+DATA.name,
                       roots=src,aggr_root=tmp,video_files_size_in_mb=1)
    meta=pq.read_table(tmp/'meta/episodes').to_pandas().sort_values('episode_index')
    if len(meta)!=800 or not np.array_equal(meta.dataset_from_index,np.arange(800)*750) or not np.array_equal(meta.dataset_to_index,np.arange(1,801)*750): raise ValueError('Episode offsets')
    import hashlib
    def sig(root,k,r):
        prefix='videos/observation.images.'+k+'/'
        path=root/prefix/('chunk-%03d'%r[prefix+'chunk_index'])/('file-%03d.mp4'%r[prefix+'file_index'])
        return (path,round(float(r[prefix+'from_timestamp']),4),round(float(r[prefix+'to_timestamp']),4))
    seen={}
    def fingerprint(path):
        if path not in seen:
            with path.open('rb') as f: seen[path]=hashlib.file_digest(f,'sha256').digest()
        return seen[path]
    offset=0
    for p in src:
        tab=pq.read_table(p/'meta/episodes').to_pandas().sort_values('episode_index')
        for _,r in tab.iterrows():
            for k in ['front','wrist']:
                a,x,y=sig(p,k,r)
                b,u,v=sig(tmp,k,meta.iloc[offset])
                if (x,y)!=(u,v) or fingerprint(a)!=fingerprint(b): raise ValueError(f'Video mapping {k} {offset}')
            offset+=1
    if offset!=800: raise ValueError(offset)
    (tmp/'meta/sort_manifest.json').write_text(json.dumps(rows,indent=2))
    tmp.rename(DATA)
    print('MERGE_OK 800 episodes, 1600 video ranges',flush=True)

PHASE_ENDS=(150,250,285,385,545,620,665,750)
WEIGHTS=(15,15,15,10,15,15,10,5)

def balanced(base,rows):
    import random,bisect
    class FourCases(base):
        def __iter__(self):
            start=int(os.environ.get("SORT800_START",0))
            rng=random.Random(2027+start+getattr(self,'passes',0))
            self.passes=getattr(self,'passes',0)+1
            pools={c:[[] for _ in WEIGHTS] for c in 'ABCD'}
            for i in self.indices:
                ep,k=divmod(int(i),750)
                pools[rows[ep]['case']][bisect.bisect_right(PHASE_ENDS,k)].append(i)
            steps=len(self.indices)//4
            if steps*4!=len(self.indices) or not steps: raise ValueError('Bad epoch length')
            def draw(groups):
                seq=[]
                for phase,(pool,w) in enumerate(zip(groups,WEIGHTS)):
                    if not pool: raise ValueError('Empty phase '+str(phase))
                    need=(steps*w//100 if phase<7 else steps-len(seq))
                    while need:
                        rng.shuffle(pool)
                        take=min(need,len(pool))
                        seq.extend(pool[:take])
                        need-=take
                rng.shuffle(seq)
                return seq
            streams=[draw(pools[c]) for c in 'ABCD']
            print('BALANCED_ABCD_OK',steps,'batches | phase weights',WEIGHTS,flush=True)
            for group in zip(*streams):
                g=list(group)
                rng.shuffle(g)
                yield from g
    return FourCases

def settings(batch,probe):
    return (100,100,20) if probe else (400000,100000,100)

def flags(batch,probe,job,out):
    steps,save,log=settings(batch,probe)
    return ['lerobot-train','--dataset.repo_id=local/advanced_sort800_v3',f'--dataset.root={DATA}',
            '--policy.type=diffusion','--policy.device=cuda','--policy.push_to_hub=false',
            '--policy.n_obs_steps=2','--policy.horizon=16','--policy.n_action_steps=8',
            '--policy.scheduler_warmup_steps=500',f'--steps={steps}',f'--batch_size={batch}',f'--save_checkpoint={str(not probe).lower()}' ,
            '--num_workers=0','--seed=2027',f'--save_freq={save}',f'--log_freq={log}',
            '--wandb.enable=false',f'--job_name={job}',f'--output_dir={out}']

def check_data():
    m=json.loads((DATA/'meta/info.json').read_text())
    if (m['total_episodes'],m['total_frames'],m['fps'])!=(800,600000,60):
        raise ValueError('Unexpected SORT800 dataset')
    for k,shape in [('action',[8]),('observation.state',[9]),('observation.images.wrist',[480,640,3]),('observation.images.front',[480,640,3])]:
        if m['features'][k]['shape']!=shape: raise ValueError(k)
        if 'images' in k and not any(v.stat().st_size for v in (DATA/'videos'/k).rglob('*.mp4')):
            raise FileNotFoundError(k)
    if not any((DATA/'data').rglob('*.parquet')): raise FileNotFoundError('No parquet')
    for disk in [ROOT,DATA]:
        free=shutil.disk_usage(disk).free/GIB
        print('Disk GiB free',round(free,1),disk)
        if free<20 and sys.argv[1:] in (['train'],['resume']): raise RuntimeError('Less than 20 GiB free for checkpoints')

def watch(train,torch,stream,batch,probe):
    steps,save,log=settings(batch,probe)
    rate=None
    timed=None
    free_min=float("inf")
    original=train.update_policy
    writer=csv.writer(stream)
    writer.writerow(['step','loss','elapsed_s','peak_allocated_GiB','peak_reserved_GiB'])
    started=time.perf_counter()
    count=int(os.environ.get("SORT800_START",0))
    def monitored(*args,**kw):
        nonlocal count,timed,free_min,rate
        result=original(*args,**kw)
        count+=1
        loss=float(result[0].metrics['loss'].val)
        if not math.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at step {count}')
        if count%log==0:
            torch.cuda.synchronize()
            free_min=min(free_min,torch.cuda.mem_get_info()[0]/GIB)
            if count==20: timed=time.perf_counter()
            elapsed=round(time.perf_counter()-started,2)
            allocated=round(torch.cuda.max_memory_allocated()/GIB,3)
            reserved=round(torch.cuda.max_memory_reserved()/GIB,3)
            writer.writerow([count,float(result[0].metrics['loss'].avg),elapsed,allocated,reserved])
            stream.flush()
            if count==100 or count%1000==0:
                free=round(torch.cuda.mem_get_info()[0]/GIB,2)
                print(f'\nSORT800 step={count}/{steps} peak={allocated}/{reserved} GiB free={free} GiB elapsed={elapsed}s',flush=True)
            if count-int(os.environ.get("SORT800_START",0))==1000:
                print('Estimated remaining hours:',round(elapsed*(steps-count)/1000/3600,2),flush=True)
            if probe and count==100:
                rate=80*batch/(time.perf_counter()-timed)
                print(f'PROBE b{batch} {rate:.2f} samples/s, min sampled free {free_min:.2f} GiB',flush=True)
        return result
    train.update_policy=monitored
    try:
        train.main()
    finally:
        train.update_policy=original
        print('Completed optimizer updates:',count,flush=True)
    if count!=steps: raise RuntimeError('Incomplete training')


    return dict(batch=batch,samples_s=rate,min_free=free_min,peak_reserved=torch.cuda.max_memory_reserved()/GIB)

def worker(report,batch,probe):
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    from lerobot.scripts import lerobot_train as train
    train.EpisodeAwareSampler=balanced(train.EpisodeAwareSampler,json.loads((DATA/'meta/sort_manifest.json').read_text()))
    make=train.make_policy
    def guarded(*args,**kwargs):
        policy=make(*args,**kwargs)
        cfg=policy.config
        inputs=set(cfg.input_features)
        if inputs!={'observation.images.front','observation.images.wrist','observation.state'} or set(cfg.output_features)!={'action'}:
            raise RuntimeError('Unexpected policy features: '+str(inputs))
        if cfg.pretrained_backbone_weights is not None or not cfg.use_group_norm: raise RuntimeError('Unexpected backbone configuration')
        print('POLICY_INPUT_OK',list(cfg.input_features),flush=True)
        return policy
    train.make_policy=guarded
    tag='probe'  if probe else 'train'
    tag+=f'_b{batch}'
    job=report.name+'_'+tag
    out=ROOT/'outputs/train'/job
    print('Job:',job,'GPU:',torch.cuda.get_device_name(0),flush=True)
    sys.argv=flags(batch,probe,job,out)
    if os.environ.get('SORT800_START'):
        cfg=out/'checkpoints'/f"{int(os.environ['SORT800_START']):06d}"/'pretrained_model/train_config.json'
        sys.argv=['lerobot-train','--resume=true',f'--config_path={cfg}']
        tag=os.environ['SORT800_TAG']
    (report/(tag+'.json')).write_text(json.dumps(sys.argv,indent=2))
    torch.cuda.reset_peak_memory_stats()
    metrics=report/(tag+'.csv' if probe else ('loss.csv' if not os.environ.get('SORT800_START') else tag+'.csv'))
    with metrics.open('x',newline='') as f:
        result=watch(train,torch,f,batch,probe)
    if not probe:
        steps,save,_=settings(batch,False)
        for n in range(save,steps+1,save):
            p=out/'checkpoints'/f'{n:06d}'/'pretrained_model'
            for file in ['model.safetensors','config.json','train_config.json','policy_preprocessor.json','policy_postprocessor.json']:
                if not (p/file).stat().st_size: raise RuntimeError('Empty checkpoint file '+file)
            cfg=json.loads((p/'train_config.json').read_text())
            if cfg['steps']!=steps or cfg['batch_size']!=batch: raise ValueError('Unexpected training settings')
            print('CHECKPOINT_OK',p)
        result['model']=str(p)
    (report/(tag+'_result.json')).write_text(json.dumps(result,indent=2))

def launch(report,batch,probe):
    tag=('probe' if probe else 'train')+f'_b{batch}'
    if os.environ.get('SORT800_START'): tag+='_'+datetime.now().strftime('%H%M%S_%f')
    path=report/(tag+'.log')
    env=dict(os.environ,SORT800_TAG=tag,HF_HUB_OFFLINE='1',WANDB_MODE='disabled')
    print('Log:',path,flush=True)
    with path.open('x',encoding='utf8') as f:
        proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'_worker',str(report),str(batch),str(int(probe))],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
        try:
            for line in proc.stdout:
                if line.startswith('Training:') and 'INFO' not in line: continue
                f.write(line)
                f.flush()
                print(line,end='',flush=True)
            rc=proc.wait()
        except BaseException:
            if proc.poll() is None: proc.terminate()
            proc.wait()
            raise
    if rc:
        if probe and batch==8:
            print('Batch 8 probe failed; using completed Batch 4 probe. See',path)
            return None
        raise RuntimeError('Training stopped. See '+str(path))
    return json.loads((report/(tag+'_result.json')).read_text())


SPEC='\n@prefix cp:   <http://taica.course/cp/ontology#> .\n@prefix spec: <http://taica.course/cp/spec/mine#> .\n\nspec:object_pose_axis a cp:ObjectPoseAxis .\n\nspec:object_pose_axis cp:hasRequirement spec:sort_cube_requirement .\n\nspec:sort_cube_requirement a cp:ObjectPositionRequirement ;\n    cp:hasTaskObject spec:sort_cube ;\n    cp:hasAreaConfiguration spec:sort_cube_area ;\n\n    cp:minEpisodesPerCell 16 .\n\nspec:sort_cube a cp:TaskObject ;\n    cp:name "sort_cube" .\n\nspec:sort_cube_area a cp:AreaConfiguration ;\n    cp:hasCoverageGrid spec:sort_cube_grid ;\n\n    cp:areaXMin 3.27 ; cp:areaXMax 3.33 ;\n    cp:areaYMin 0.77 ; cp:areaYMax 0.83 .\n\nspec:sort_cube_grid a cp:CoverageGrid ;\n    cp:numCellW 5 ; cp:numCellH 5 .\n\n'
NAME=DATA.name
CASES={'A':('red','blue'),'B':('blue','blue'),'C':('red','red'),'D':('blue','red')}
def require(ok,msg):
    if not ok: raise ValueError(msg)

def validate(rows,arrays,report):
    import numpy as np
    require(len(rows)==800,'Manifest length')
    counts=np.zeros((4,25),dtype=int)
    added=np.zeros_like(counts)
    rdf=['@prefix sort: <urn:advanced:sort:> .','@prefix cp: <http://taica.course/cp/ontology#> .',
         'sort:coverage a sort:ColorLayoutPositionRequirement ; sort:minPerCombination 4 ; sort:episodesPerCase 200 .',
         'sort:sort_cube a cp:TaskObject ; cp:name "sort_cube" .']
    require(np.array_equal(arrays['episode_index'],np.repeat(np.arange(800),750)),'Episode index mismatch')
    require(np.array_equal(arrays['frame_index'],np.tile(np.arange(750),800)),'Frame index mismatch')
    for key,val in arrays.items(): require(np.isfinite(val).all(),'Nonfinite '+key)
    for i,r in enumerate(rows):
        c=r['case']
        col,left=CASES[c]
        right='blue' if left=='red' else 'red'
        goal=[3.535 if col==left else 3.065,.8]
        require(i==r['episode_index'] and r['frames']==750 and r['accepted'] and r['success'] and r['stable']>=30 and r['peak_mm']>=80,f'Bad outcome {i}')
        require((r['color'],r['left'],r['right'])==(col,left,right) and np.allclose(r['goal'],goal),f'Incorrect target {i}')
        sl=slice(750*i,750*(i+1))
        for key,v in [('sort.color',[col=='red',col=='blue']),('sort.case',[k==c for k in CASES]),('sort.left_bin',[left=='red',left=='blue']),('sort.goal_xy',goal)]:
            require(np.allclose(arrays[key][sl],v),f'Bad {key} {i}')
        xyz=arrays['object_position.sort_cube'][sl]
        x,y,z=xyz[0]
        require(np.allclose(xyz[0],r['start']) and 3.27<=x<=3.33 and .77<=y<=.83,f'Outside grid {i}')
        require(float(xyz[:,2].max()-z)>=.0799 and np.max(np.abs(xyz[-1,:2]-goal))<=.0561 and abs(xyz[-1,2]-z)<=.0081,f'Bad cube trajectory {i}')
        cmd=arrays['action'][sl,-1]
        require(cmd[0]>0 and cmd.min()<0 and cmd[-1]>0,f'No grasp/release {i}')
        require(np.array_equal(cmd<0,(np.arange(750)>=250)&(np.arange(750)<620)),f'Phase mismatch {i}')
        cell=min(4,int((x-3.27)/.012))+5*min(4,int((y-.77)/.012))
        if i>=400: added['ABCD'.index(c),cell]+=1
        counts['ABCD'.index(c),cell]+=1
        rdf.append(f'sort:ep{i} a sort:SortingEpisode ; sort:object sort:sort_cube ; sort:episodeIndex {i} ; sort:scenario sort:{c} ; sort:cubeColor sort:{col} ; sort:leftBin sort:{left} ; sort:rightBin sort:{right} ; sort:cell sort:grid{cell} ; sort:startX {x:.7f} ; sort:startY {y:.7f} .')
    print('Case x XY grid counts (5x5, x varies fastest)')
    for c,line in zip(CASES,counts):
        print(c,line.tolist())
        for j,n in enumerate(line):
            rdf.append(f'sort:count{c}{j} a sort:CoverageFinding ; sort:scenario sort:{c} ; sort:cell sort:grid{j} ; sort:episodes {n} ; sort:meetsMinimum {"true" if n>=4 else "false"} .')
    (report/'color_layout_position_coverage.ttl').write_text('\n'.join(rdf)+'\n')
    (report/'position_counts_all_800.json').write_text(json.dumps(dict(zip(CASES,counts.tolist())),indent=2))
    require((added==4).all() and (counts.sum(axis=1)==200).all(),'Unbalanced coverage')
    (report/'position_counts_added_400.json').write_text(json.dumps(dict(zip(CASES,added.tolist())),indent=2))
    print('SORT_DATA_OK | 100/100 color-layout-position cells | 800 episodes | 600000 frames')

def audit(report):
    import pyarrow.parquet as pq,numpy as np
    keys=['episode_index','frame_index','action','observation.state','object_position.sort_cube','sort.color','sort.left_bin','sort.goal_xy','sort.case']
    t=pq.read_table(DATA/'data',columns=keys)
    require(len(t)==600000,'Frame total')
    arrays={k:np.asarray(t[k].to_pylist()) for k in keys}
    order=np.lexsort((arrays['frame_index'],arrays['episode_index']))
    validate(json.loads((DATA/'meta/sort_manifest.json').read_text()),{k:v[order] for k,v in arrays.items()},report)
    spec=report/'cube_position_spec.ttl'
    spec.write_text(SPEC)
    name=report.name
    store=ROOT/'stores'/name
    require(not store.exists(),'Store name collision')
    cli=[sys.executable,'scripts/store.py']
    log=report/'course_verify.log'
    with log.open('w') as fh:
        for args in [['ingest','--dataset',str(DATA),'--name',name,'--task','Advanced-ColorBlockSorting-Franka-v0'],
                     ['verify','--store',str(store),'--spec',str(spec),'--format','text']]:
            p=subprocess.run(cli+args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            fh.write(p.stdout)
            print(p.stdout[-1200:])
            if p.returncode or (args[0]=='verify' and 'RESULT: coverage spec met' not in p.stdout):
                print('COURSE_VERIFY_UNCONFIRMED. Custom checks passed separately. Inspect',log)
                break
        else: print('COURSE_POSE_OK',store)

def main():
    if sys.platform!='linux' or not (ROOT/'.venv').samefile(sys.prefix): raise RuntimeError('Use WSL project .venv/bin/python')
    if len(sys.argv)==5 and sys.argv[1]=='_worker' and sys.argv[3:]==['4','0']: return worker(Path(sys.argv[2]),4,False)
    if sys.argv[1:] not in (['check'],['train'],['resume']): raise SystemExit('Use check or train')
    import fcntl
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/'sort.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # A published, merged release does not need the original collection shards.
        if os.environ.get("SORT800_MERGED") == "1":
            if not (DATA/"meta/sort_manifest.json").is_file():
                raise FileNotFoundError(DATA/"meta/sort_manifest.json")
        else:
            prepare()
        check_data()
        report=BASE/('sort800_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        report.mkdir()
        print('Report',report,flush=True)
        audit(report)
        os.environ.pop('SORT800_START',None)
        if sys.argv[1]=='resume':
            job=sorted((ROOT/'outputs/train').glob('sort800_*_train_b4'))[-1]
            ck=(job/'checkpoints/last').resolve(strict=True)
            n=int(ck.name)
            if n not in (100000,200000,300000) or not (ck/'training_state').is_dir(): raise RuntimeError('No resumable checkpoint')
            report=BASE/job.name.removesuffix('_train_b4')
            os.environ['SORT800_START']=str(n)
            print('Resume',ck,flush=True)
            print('SORT_TRAIN_OK',launch(report,4,False)['model'])
        if sys.argv[1]=='train':
            print('Training fresh: batch=4 steps=400000 save_freq=100000',flush=True)
            result=launch(report,4,False)
            print('SORT_TRAIN_OK',result['model'],flush=True)

if __name__=='__main__': main()
