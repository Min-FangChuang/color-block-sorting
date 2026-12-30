"""Randomized successful demonstrations for the course's Franka task."""
import json, math, os, sys, subprocess, traceback
from pathlib import Path
from datetime import datetime

HERE=Path(__file__).resolve().parent
ROOT=Path(sys.prefix).parent
REPO=ROOT/'physical-ai26-course-project'
# Front camera looks toward -Y. Left on screen is +X.
LEFT,RIGHT=(3.535,.80),(3.065,.80)
# case -> cube, left bin, right bin
CASES={'A':('red','blue','red'),'B':('blue','blue','red'),
       'C':('red','red','blue'),'D':('blue','red','blue')}
def bins(case):
    _,left,right=CASES[case]
    return {left:LEFT,right:RIGHT}
GOALS={case:bins(case)[cube] for case,(cube,_,_) in CASES.items()}

RGB={'red':(.95,.025,.025),'blue':(.025,.08,.95)}
SIZE=.044
FLOOR=.364
TICKS=[35,150,100,35,100,160,75,45,85]
NAMES='settle hover descend close lift transfer lower release withdraw'.split()

class Score:
    def __init__(self,case,start):
        self.x,self.y=GOALS[case]
        self.z=start
        self.peak=self.streak=self.best=0
    def update(self,pos,gap,speed):
        x,y,z=pos
        self.peak=max(self.peak,z-self.z)
        flags=dict(lift=self.peak>=.080,xy=abs(x-self.x)<=.056 and abs(y-self.y)<=.056,
                   height=abs(z-self.z)<=.008,open=gap>=.060,slow=speed<.025)
        self.streak=self.streak+1 if all(flags.values()) else 0
        self.best=max(self.best,self.streak)
        return flags

def pilot(app,case,out):
    color,left,right=CASES[case]
    layout=bins(case)
    import gymnasium as gym
    import simulator.tasks
    import torch
    import numpy as np
    from PIL import Image
    from isaaclab_tasks.utils import parse_env_cfg
    from simulator.tasks.toy_blocks_collection import toy_blocks_collection_env_cfg as toy
    from simulator.datagen.state_machine.toy_blocks_collection import ToyBlocksCollectionStateMachine
    from isaaclab.utils import configclass
    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from leisaac.utils.general_assets import parse_usd_and_create_subassets

    def shape(name,pos,size,tint,dynamic=False):
        cls=RigidObjectCfg if dynamic else AssetBaseCfg
        return cls(prim_path='{ENV_REGEX_NS}/Scene/'+name,
            init_state=cls.InitialStateCfg(pos=pos),
            spawn=sim.CuboidCfg(size=size,collision_props=sim.CollisionPropertiesCfg(),
                rigid_props=sim.RigidBodyPropertiesCfg() if dynamic else None,
                mass_props=sim.MassPropertiesCfg(mass=.06) if dynamic else None,
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=RGB[tint])))

    @configclass
    class SortScene(toy.ToyBlocksCollectionSceneCfg):
        green_block=None
        red_block=None
        blue_block=None
        storage_box=None
        sort_cube: RigidObjectCfg=shape('sort_cube',(3.30,.80,.405),(SIZE,)*3,color,True)

    @configclass
    class SortEnv(toy.SingleArmFrankaTaskEnvCfg):
        scene: SortScene=SortScene(env_spacing=15.)
        observations: toy.SingleArmFrankaObservationsCfg=toy.SingleArmFrankaObservationsCfg()
        terminations: toy.SingleArmFrankaTerminationsCfg=toy.SingleArmFrankaTerminationsCfg()
        tracked_object_names: list[str]=['sort_cube']
        fixed_object_names: list[str]=[]
        recorded_light_names: list[str]=['rect_light']
        task_description: str='Place the cube into the bin of the same color.'
        task_description_template: str='Place the {sort_cube} into the bin of the same color.'
        object_references: dict={'sort_cube':{'name':'cube','color':color+' cube'}}
        reference_weights: dict={'name':1.0,'color':0.0}
        def __post_init__(self):
            super().__post_init__()
            self.episode_length_s=20.
            self.dynamic_reset_gripper_effort_limit=False
            self.viewer.eye=(3.30,2.30,1.35)
            self.viewer.lookat=(3.30,.74,.50)
            self.scene.robot.init_state.pos=(3.3,.35,.28)
            self.scene.robot.init_state.rot=(.707,0.,0.,.707)
            self.scene.robot.init_state.joint_pos={f'panda_joint{i+1}':v for i,v in enumerate([0.,-math.pi/4,0.,-3*math.pi/4,0.,math.pi/2,math.pi/4])}
            self.scene.robot.init_state.joint_pos.update(panda_finger_joint1=.04,panda_finger_joint2=.04)
            self.scene.front.offset.pos=(3.3,2.55,1.1)
            self.scene.front.offset.rot=(0.,0.,-.58292,-.81253)
            self.scene.front.offset.convention='opengl'
            self.scene.front.spawn.focal_length=55
            parse_usd_and_create_subassets(toy.LIVING_ROOM_USD_PATH,self)
            for c,(x,y) in layout.items():
                for j,(dx,dy,w,d) in enumerate([(.095,0,.01,.2),(-.095,0,.01,.2),(0,.095,.18,.01),(0,-.095,.18,.01)]):
                    name=f'{c}_wall_{j}'
                    setattr(self.scene,name,shape(name,(x+dx,y+dy,FLOOR+.021),(w,d,.042),c))

    task='Advanced-ColorBlockSorting-Franka-v0'
    gym.register(id=task,entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,kwargs={'env_cfg_entry_point':SortEnv})
    cfg=parse_env_cfg(task,device='cuda',num_envs=1)
    cfg.use_teleop_device('keyboard')
    cfg.seed=42
    for key in ('time_out','success'):
        if hasattr(cfg.terminations,key): setattr(cfg.terminations,key,None)
    env=gym.make(task,cfg=cfg).unwrapped
    with torch.inference_mode():
        collect_env(env,sm_class=ToyBlocksCollectionStateMachine,case=case,out=out,app=app)

def collect_env(env,sm_class,case,out,app):
    import torch,numpy as np
    from PIL import Image
    try:
        if hasattr(env,'initialize'): env.initialize()
        sm=sm_class()
        sm.setup(env)

        robot=env.scene['robot']
        block=env.scene['sort_cube']
        ids=[robot.data.joint_names.index('panda_finger_joint'+str(i)) for i in (1,2)]
        def local(t): return (t-env.scene.env_origins)[0].detach().cpu().tolist()
        def hand(): return local(sm._ee_pos_w(robot))
        def cube(): return local(block.data.root_pos_w)
        def gap(): return robot.data.joint_pos[0,ids].sum().item()
        print('COURSE_SCENE',case,'dt',env.step_dt,'start',cube(),flush=True)
        if abs(env.step_dt-1/60)>1e-5: raise RuntimeError('Expected 60 Hz')
        joint_ids=[list(robot.data.joint_names).index(j) for j in JOINTS]
        stop=int(os.environ['SORT_LIMIT'])
        for slot in range(stop):
            dst=archive(case,slot)
            if dst.exists(): continue
            for attempt in range(1,7):
                space(8)
                sx,sy=position(case,slot,attempt)
                print('TRY',case,slot+1,'attempt',attempt,'XY',sx,sy,flush=True)
                with torch.inference_mode():
                    obs,_=env.reset()
                    sm.reset()
                    root=block.data.default_root_state.clone()
                    root[:,:3]=root.new_tensor([[sx,sy,.405]])+env.scene.env_origins
                    root[:,7:]=0.
                    block.write_root_pose_to_sim(root[:,:7].contiguous())
                    block.write_root_velocity_to_sim(root[:,7:].contiguous())
                    env.scene.update(dt=0.)
                    nums=[]
                    temp=out/f'{case}_{slot}_{attempt}.partial'
                    q=robot.data.joint_pos[:,sm._arm_joint_ids].clone()
                    opened=q.new_ones((1,1))
                    quat=q.new_tensor([[0.,2**-.5,2**-.5,0.]])
                    score=None
                    with zipfile.ZipFile(temp,'x',allowZip64=True) as spool,torch.inference_mode():
                        for phase,n in zip(NAMES,TICKS):
                            a=hand()
                            if phase=='hover':
                                x,y,z=cube()
                                if abs(z-(FLOOR+SIZE/2))>.012: raise RuntimeError('Check tabletop height '+str(z))
                                score=Score(case,z)
                                u,v=GOALS[case]
                                low=z+.1034
                                high=low+.19
                                targets=dict(hover=[x,y,high],descend=[x,y,low],close=[x,y,low],
                                     lift=[x,y,high],transfer=[u,v,high],lower=[u,v,low+.025],
                                     release=[u,v,low+.025],withdraw=[u,v,high])
                            for i in range(n):
                                if not app.is_running(): raise RuntimeError('Simulation closed')
                                if phase=='settle':
                                    act=torch.cat([q,opened],dim=1)
                                else:
                                    f=min(1.,(i+1)/(.84*n))
                                    f=f*f*(3-2*f)
                                    dest=targets[phase]
                                    pos=q.new_tensor([[s+(t-s)*f for s,t in zip(a,dest)]])+env.scene.env_origins
                                    close=phase in ('close','lift','transfer','lower')
                                    act=sm._joint_position_franka_action(env,pos,quat,-opened if close else opened)
                                if phase!='settle':
                                    state=robot.data.joint_pos[0,joint_ids].detach().cpu().numpy().copy()
                                    action=act[0].detach().cpu().numpy().copy()
                                    nums.append([*state,*action,*cube()])
                                    k=len(nums)-1
                                    for cam in CAMS:
                                        frame=rgb(obs['policy'][cam][0].detach().cpu().numpy())
                                        if frame[::6,::6].std()<1: raise ValueError(f'Blank {cam} frame {k}')
                                        buf=io.BytesIO()
                                        Image.fromarray(frame).save(buf,format='PNG',compress_level=1)
                                        spool.writestr(f'{cam}/{k}.png',buf.getvalue())
                                        if slot<1 and i==n-1:
                                            Image.fromarray(frame).save(out/f'{case}_{phase}_{cam}.png')
                                obs,_,term,timeout,_=env.step(act)
                                if term.any() or timeout.any(): raise RuntimeError('Unexpected automatic reset')
                                p=cube()
                                speed=block.data.root_lin_vel_w[0].norm().item()
                                g=gap()
                                flags=score.update(p,g,speed) if score else {}
                        numeric=np.asarray(nums,dtype=np.float32)
                        if numeric.shape!=(FRAMES,20) or not np.isfinite(numeric).all(): raise ValueError('Invalid action/state')
                        buf=io.BytesIO()
                        np.save(buf,numeric,allow_pickle=False)
                        spool.writestr('frames.npy',buf.getvalue())
                    result=dict(case=case,color=CASES[case][0],left=CASES[case][1],right=CASES[case][2],start=[x,y,z],final=p,goal=[u,v],peak_mm=round(score.peak*1000,1),
                                stable=score.streak,best=score.best,last=flags,success=score.streak>=30)
                ok=valid_start(case,slot,x,y) and result['success']
                result.update(slot=slot,attempt=attempt,requested=[sx,sy],accepted=ok,seed=SEED,frames=FRAMES)
                with (out/'attempts.jsonl').open('a',encoding='utf8') as audit:
                    print(json.dumps(result),file=audit)
                if ok:
                    with zipfile.ZipFile(temp,'a') as spool:
                        spool.writestr('episode.json',json.dumps(result))
                    temp.rename(dst)
                    print('SAVED',case,slot+1,'/ 10',result,flush=True)
                    break
                print('REJECT',result,flush=True)
                temp.unlink()
            else: raise RuntimeError('Six misses in one slot. Inspect attempts.jsonl')
        (out/(case+'.done')).touch()
    finally: env.close()

def worker(case,out):
    import argparse
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args(['--device','cuda','--enable_cameras','--kit_args=--/app/vulkan=false'])
    launcher=AppLauncher(vars(args))
    try:
        pilot(launcher.app,case,out)
    except BaseException:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()

def test():
    for color,(x,y) in GOALS.items():
        s=Score(color,.386)
        for _ in range(35): s.update([x,y,.386],.08,0.)
        assert not s.streak
        s.update([x,y,.5],.044,0.)
        for _ in range(30): s.update([x,y,.386],.08,0.)
        assert s.streak==30
        for pos,g,v in [([6.6-x,y,.386],.08,0.),([x,y,.386],.044,0.),([x,y,.386],.08,.05),([x,y,.45],.08,0.)]:
            s.update(pos,g,v)
            assert not s.streak
    assert sum(TICKS)<1200
    print('SCORING_OK',sum(TICKS),'steps per color')


import io, zipfile, random, shutil, inspect
PART=int(os.environ.get('SORT800_PART','0'))
assert 0<=PART<10
SEED=872027+PART*10000
FRAMES=sum(TICKS[1:])
CAMS=('wrist','front')
JOINTS=[f'panda_joint{j}' for j in range(1,8)]+['panda_finger_joint1','panda_finger_joint2']
NAME=f'sort800_part{PART+1}'
BASE=HERE/'sort_records'/NAME
CACHE=BASE/'episodes'
FINAL=REPO/'datasets/local'/NAME
TASK='Place the cube into the bin of the same color.'

def space(limit):
    free=shutil.disk_usage(HERE).free/2**30
    if free<limit: raise RuntimeError(f'Only {free:.1f} GiB free. Need {limit:.1f} GiB. Saved episodes preserved.')

def schedule(count):
    if count not in (4,40): raise ValueError(count)
    plan=[(c,i) for c in CASES for i in range(count//4)]
    random.Random(SEED).shuffle(plan)
    return plan

# First four trials cover all corners, then visit each cell once per pass.
CELLS=[0,4,20,24]+[i for i in range(25) if i not in (0,4,20,24)]
def cell_id(case,slot):
    return CELLS[(10*PART+slot)%25]

def position(case,slot,attempt):
    gen=random.Random(SEED+slot*100+attempt)
    cell=cell_id(case,slot)
    def axis(start,n):
        if PART==0 and slot<4 and attempt==1:
            return start+(.001 if n==0 else .059)
        return start+n*.012+gen.uniform(.00035,.01165)
    return [axis(3.27,cell%5),axis(.77,cell//5)]

def valid_start(case,slot,x,y):
    return (3.27<=x<3.33 and .77<=y<.83 and
            int((x-3.27)/.012)+5*int((y-.77)/.012)==cell_id(case,slot))

def archive(case,slot):
    return CACHE/f'{case}_{slot:03d}.zip'

def rgb(arr):
    import numpy as np
    if arr.ndim!=3 or arr.shape[-1] not in (3,4): raise ValueError(f'Unexpected RGB {arr.shape}')
    arr=arr[:,:,:3]
    if arr.dtype.kind=='f':
        if not np.isfinite(arr).all(): raise ValueError('Nonfinite RGB')
        if arr.max()<=1: arr=arr*255
    return np.ascontiguousarray(arr,dtype=np.uint8) if arr.dtype==np.uint8 else np.clip(arr,0,255).astype(np.uint8)

def features(shape):
    def vec(names): return dict(dtype='float32',shape=(len(names),),names=names)
    return {'observation.state':vec(JOINTS),'action':vec(JOINTS[:7]+['gripper']),
            'object_position.sort_cube':vec(['x','y','z']),
            'sort.color':vec(['red','blue']),'sort.case':vec(list(CASES)),
            'sort.left_bin':vec(['red','blue']),'sort.goal_xy':vec(['x','y']),
            **{'observation.images.'+c:dict(dtype='video',shape=shape,names=['height','width','channels']) for c in CAMS}}

def records(path,case,slot):
    color,left,right=CASES[case]
    import numpy as np
    from PIL import Image
    with zipfile.ZipFile(path) as z:
        meta=json.loads(z.read('episode.json'))
        if not (meta['accepted'] and meta['success'] and meta['case']==case
                and (meta['color'],meta['left'],meta['right'])==CASES[case]
                and tuple(meta['goal'])==GOALS[case] and meta['slot']==slot
                and meta['seed']==SEED and valid_start(case,slot,*meta['start'][:2])): raise ValueError(path)
        nums=np.load(io.BytesIO(z.read('frames.npy')),allow_pickle=False)
        if nums.shape!=(FRAMES,20) or not np.isfinite(nums).all(): raise ValueError(path)
        if not (nums[:,16].min()<0<nums[:,16].max()): raise ValueError('Missing gripper transitions')
        for k,row in enumerate(nums):
            frame={'task':TASK,'observation.state':row[:9].copy(),'action':row[9:17].copy(),
                   'object_position.sort_cube':row[17:].copy(),'sort.color':np.array([color=='red',color=='blue'],dtype=np.float32),
                   'sort.case':np.array([case==c for c in CASES],dtype=np.float32),
                   'sort.left_bin':np.array([left=='red',left=='blue'],dtype=np.float32),
                   'sort.goal_xy':np.array(GOALS[case],dtype=np.float32)}
            for c in CAMS:
                with Image.open(io.BytesIO(z.read(f'{c}/{k}.png'))) as im:
                    frame['observation.images.'+c]=np.array(im.convert('RGB'))
            yield frame

def check(dest,count):
    import pyarrow.parquet as pq, numpy as np, av
    m=json.loads((dest/'meta/info.json').read_text())
    if (m['total_episodes'],m['total_frames'],m['fps'])!=(count,count*FRAMES,60): raise ValueError('Dataset count mismatch')
    cols=['episode_index','frame_index','action','observation.state','object_position.sort_cube','sort.color','sort.goal_xy','sort.case','sort.left_bin']
    t=pq.read_table(dest/'data',columns=cols)
    if len(t)!=count*FRAMES: raise ValueError('Parquet row count')
    vals={k:np.asarray(t[k].to_pylist()) for k in cols}
    if not all(np.isfinite(v).all() for v in vals.values()): raise ValueError('Bad numeric data')
    for ep in range(count):
        idx=np.flatnonzero(vals['episode_index']==ep)
        idx=idx[np.argsort(vals['frame_index'][idx])]
        if not np.array_equal(vals['frame_index'][idx],np.arange(FRAMES)): raise ValueError(f'Frame index {ep}')
        case,slot=schedule(count)[ep]
        color,left,right=CASES[case]
        if not np.all(vals['sort.color'][idx]==([1,0] if color=="red" else [0,1])): raise ValueError('Wrong color')
        if not np.all(vals['sort.case'][idx]==[case==c for c in CASES]): raise ValueError('Wrong case')
        if not np.all(vals['sort.left_bin'][idx]==[left=='red',left=='blue']): raise ValueError('Wrong layout')
        if not np.allclose(vals['sort.goal_xy'][idx],LEFT if left==color else RIGHT): raise ValueError('Wrong bin')
        if not valid_start(case,slot,*vals['object_position.sort_cube'][idx[0],:2]): raise ValueError('Start outside requested cell')
        if archive(case,slot).exists():
            with zipfile.ZipFile(archive(case,slot)) as z:
                src=np.load(io.BytesIO(z.read('frames.npy')),allow_pickle=False)
            actual=np.column_stack([vals[k][idx] for k in ('observation.state','action','object_position.sort_cube')])
            if not np.allclose(actual,src,atol=1e-6): raise ValueError('Parquet values differ from capture')
    for c in CAMS:
        key='observation.images.'+c
        n=0
        for f in sorted((dest/'videos'/key).rglob('*.mp4')):
            with av.open(str(f)) as v:
                for frame in v.decode(video=0):
                    if n%60==0 and frame.to_ndarray(format='rgb24')[::6,::6].std()<1: raise ValueError(f'Blank decoded {key} {n}')
                    n+=1
        print(key,n,'decoded frames',flush=True)
        if n!=count*FRAMES: raise ValueError('Video frame count mismatch')
    print('Verified per case',dict.fromkeys(CASES,count//4))
    print('CHECK_OK',count,'episodes',count*FRAMES,'frames',dest,flush=True)

def export(dest,count):
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    seed_frame=next(records(archive('A',0),'A',0))
    shape=seed_frame['observation.images.front'].shape
    print('RGB shape',shape,flush=True)
    if len(shape)!=3 or shape[-1]!=3: raise ValueError('Unexpected image format')
    kwargs=dict(repo_id='local/'+dest.name,root=dest,fps=60,features=features(shape),robot_type='franka',use_videos=True)
    ds=LeRobotDataset.create(**kwargs)
    opts={'parallel_encoding':False} if 'parallel_encoding' in inspect.signature(ds.save_episode).parameters else {}
    for ep in range(count):
        case,slot=schedule(count)[ep]
        color,left,right=CASES[case]
        for frame in records(archive(case,slot),case,slot):
            if any(frame['observation.images.'+c].shape!=shape for c in CAMS): raise ValueError('RGB dimensions changed')
            ds.add_frame(frame)
        ds.save_episode(**opts)
        print('ENCODED',ep+1,'/',count,case,color,flush=True)
    ds.finalize()
    del ds
    import gc
    gc.collect()
    check(dest,count)

def run_worker(out,case,limit):
    if all(archive(case,i).exists() for i in range(limit)): return
    log=out/f'{case}_{limit}.log'
    print('Launching',case,'log',log,flush=True)
    env=dict(os.environ,PYTHONUTF8='1',PYTHONNOUSERSITE='1',SORT_LIMIT=str(limit))
    for k in ('PYTHONHOME','PYTHONPATH'): env.pop(k,None)
    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'_sim',case,str(out)]
    marker=out/(case+'.done')
    marker.unlink(missing_ok=True)
    with log.open('x',encoding='utf8') as f, subprocess.Popen(cmd,cwd=REPO,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as proc:
        for line in proc.stdout:
            f.write(line)
            f.flush()
            if any(s in line for s in ('SAVED','REJECT','TRY ','COURSE_SCENE','Graphics API','Traceback','Error:','[Error]')):
                print(line.rstrip(),flush=True)
    if proc.returncode or not marker.exists(): raise RuntimeError(f'Check {log} and error.txt')
    if not all(archive(case,i).exists() for i in range(limit)): raise RuntimeError('Missing spool episode')


def collect_part():
    import msvcrt
    CACHE.mkdir(parents=True,exist_ok=True)
    with (BASE/'active.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        paths=[archive(c,i) for c,i in schedule(40)]
        if FINAL.exists():
            if not (FINAL/'meta/sort_manifest.json').is_file(): raise ValueError(FINAL)
            if not any(p.exists() for p in paths):
                print('Already exported',FINAL)
                return
            check(FINAL,40)
        else:
            space(11+.57*sum(not p.exists() for p in paths))
            run=BASE/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            run.mkdir()
            if PART==0:
                for c in CASES: run_worker(run,c,4)
                print('CORNER_CHECK_OK 16 successful episodes included',flush=True)
            for c in CASES: run_worker(run,c,10)
            space(8)
            stage=run/NAME
            export(stage,40)
            rows=[]
            for ep,p in enumerate(paths):
                with zipfile.ZipFile(p) as z:
                    rows.append(dict(episode_index=ep,**json.loads(z.read('episode.json'))))
            (stage/'meta/sort_manifest.json').write_text(json.dumps(rows,indent=2))
            FINAL.parent.mkdir(parents=True,exist_ok=True)
            stage.rename(FINAL)
        rows=json.loads((FINAL/'meta/sort_manifest.json').read_text())
        if len(rows)!=40: raise ValueError('Invalid manifest')
        for ep,p in enumerate(paths):
            if p.exists():
                if p.resolve().parent!=CACHE.resolve() or p.is_symlink(): raise ValueError(p)
                with zipfile.ZipFile(p) as z:
                    if dict(episode_index=ep,**json.loads(z.read('episode.json')))!=rows[ep]: raise ValueError(p)
        for p in paths: p.unlink(missing_ok=True)
        print('PART_OK',FINAL,flush=True)

def main():
    if sys.argv[1:]==['test']:
        test()
        from collections import Counter
        orig=Counter()
        global PART
        for PART in range(10):
            assert len(set(schedule(40)))==40
            for c,i in schedule(40):
                orig[c,cell_id(c,i)]+=1
                for attempt in range(1,7):
                    assert valid_start(c,i,*position(c,i,attempt))
        assert len(orig)==100 and set(orig.values())=={4}
        print('SORT800_GRID_OK')
        return
    if Path(sys.prefix).name.lower()!='.venv-course': raise RuntimeError('Use Windows .venv-course')
    if sys.argv[1]=='_sim': return worker(sys.argv[2],Path(sys.argv[3]))
    if sys.argv[1]=='_part': return collect_part()
    if sys.argv[1:]!=['collect']: raise SystemExit('Use collect')
    old=FINAL.parent/'advanced_sort400_v2'
    if len(json.loads((old/'meta/sort_manifest.json').read_text()))!=400: raise ValueError(old)
    info=json.loads((old/'meta/info.json').read_text())
    if (info['total_frames'],info['total_episodes'])!=(300000,400): raise ValueError(old)
    for sub,ext in [('data','*.parquet'),('videos/observation.images.front','*.mp4'),('videos/observation.images.wrist','*.mp4')]:
        if not any((old/sub).rglob(ext)): raise FileNotFoundError(old/sub)
    import av,pyarrow,lerobot
    for j in range(10):
        print('PART',j+1,'/ 10',flush=True)
        subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'_part'],env=dict(os.environ,SORT800_PART=str(j)),check=True)
    print('SORT800_COLLECT_OK')

if __name__=='__main__': main()
