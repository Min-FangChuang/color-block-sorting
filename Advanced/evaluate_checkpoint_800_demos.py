"""Closed-loop Diffusion evaluation for the course's Franka task."""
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

def trial(rep,n):
    # Baseline first, then the added outer band. Pair identical starts across A-D.
    outer=rep>=n
    seed=(80101+rep-n) if outer else 40101+rep
    noise=seed+100000 if outer else seed
    rng=random.Random(seed)
    span=.030 if outer else .019
    while True:
        dx,dy=rng.uniform(-span,span),rng.uniform(-span,span)
        if not outer or max(abs(dx),abs(dy))>.020: break
    return ('outer' if outer else 'baseline'),seed,noise,3.3+dx,.8+dy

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
        evaluate(env,sm_class=ToyBlocksCollectionStateMachine,case=case,out=out,app=app)

def evaluate(env,sm_class,case,out,app):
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

        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors
        model=Path(os.environ['SORT_MODEL'])
        policy=DiffusionPolicy.from_pretrained(str(model)).to('cuda').eval()
        cfg=policy.config
        verify_inputs(cfg.input_features)
        pre,post=make_pre_post_processors(cfg,pretrained_path=str(model),
                preprocessor_overrides={'device_processor':{'device':'cuda'},'rename_observations_processor':{'rename_map':{}}},
                postprocessor_overrides={'device_processor':{'device':'cuda'}})
        print('POLICY',model,list(cfg.image_features),'H',cfg.n_action_steps,flush=True)
        results=[]
        n=int(os.environ['SORT_N'])
        for rep in range(2*n):
            split,seed,noise,sx,sy=trial(rep,n)
            obs,_=env.reset()
            sm.reset()
            root=block.data.default_root_state.clone()
            root[:,:3]=root.new_tensor([[sx,sy,.405]])+env.scene.env_origins
            root[:,7:]=0.
            block.write_root_pose_to_sim(root[:,:7].contiguous())
            block.write_root_velocity_to_sim(root[:,7:].contiguous())
            env.scene.update(dt=0.)
            q=robot.data.joint_pos[:,sm._arm_joint_ids].clone()
            hold=torch.cat([q,q.new_ones((1,1))],dim=1)
            for _ in range(35):
                obs,_,term,timeout,_=env.step(hold)
                if term.any() or timeout.any(): raise RuntimeError('Reset while settling')
            start=cube()
            if abs(start[2]-.386)>.012 or math.dist(start[:2],[sx,sy])>.003: raise RuntimeError(str(start))
            score=Score(case,start[2])
            policy.reset()
            torch.manual_seed(noise)
            first=None
            prev=1
            pics=[]
            with (out/f'{case}_{seed}.jsonl').open('x') as log:
                for k in range(1200):
                    if not app.is_running(): raise RuntimeError('UI closed')
                    state=robot.data.joint_pos[0,joint_ids].float().clone()
                    inputs={'observation.state':state}
                    for key in cfg.image_features:
                        cam=key.rsplit('.',1)[1]
                        raw=obs['policy'][cam][0][...,:3]
                        im=raw.float()
                        if raw.dtype==torch.uint8 or im.max()>1: im=im/255.
                        inputs[key]=im.permute(2,0,1).contiguous()
                        if k==0 and (tuple(inputs[key].shape)!=(3,480,640) or im.std()<.003): raise ValueError(key)
                    act=post(policy.select_action(pre(dict(inputs)))).reshape(1,-1).to(env.device)
                    if act.shape!=(1,8) or not torch.isfinite(act).all(): raise ValueError('Invalid action')
                    cmd=act[0,7].item()
                    closing=cmd<0 and prev>=0
                    prev=cmd
                    if closing and first is None: first=k
                    if k%60==0 or closing or (first is not None and k-first in (8,30,60)):
                        panel=Image.new('RGB',(640,240))
                        for j,key in enumerate(('front','wrist')):
                            arr=rgb(obs['policy'][key][0].detach().cpu().numpy())
                            panel.paste(Image.fromarray(arr).resize((320,240)),(320*j,0))
                        panel.save(out/f'{case}_{seed}_{k:04d}.jpg',quality=92)
                    before=cube()
                    g=gap()
                    obs,_,term,timeout,_=env.step(act)
                    if term.any() or timeout.any(): raise RuntimeError('Unexpected automatic reset')
                    p=cube()
                    speed=block.data.root_lin_vel_w[0].norm().item()
                    flags=score.update(p,gap(),speed)
                    print(json.dumps(dict(k=k,cube_before=before,gap_before=g,state=state.tolist(),action=act[0].tolist(),cube_after=p,hand_after=hand(),gap_after=gap(),flags=flags)),file=log)
                    if k%120==0 or closing: print(case,seed,k,'close' if closing else 'step','peak_mm',round(score.peak*1000,1),flush=True)
                    if score.streak>=30: break
            result=dict(case=case,seed=seed,noise_seed=noise,split=split,model=model.name,start=start,goal=GOALS[case],final=p,
                        steps=k+1,first_close=first,peak_mm=round(score.peak*1000,1),stable=score.streak,
                        success=score.streak>=30)
            print('POLICY_RESULT',result,flush=True)
            results.append(result)
            (out/(case+'.json')).write_text(json.dumps(results,indent=2))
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

import io, zipfile, random, shutil, inspect
SEED=2027
FRAMES=sum(TICKS[1:])
CAMS=('wrist','front')
JOINTS=[f'panda_joint{j}' for j in range(1,8)]+['panda_finger_joint1','panda_finger_joint2']
def rgb(arr):
    import numpy as np
    if arr.ndim!=3 or arr.shape[-1] not in (3,4): raise ValueError(f'Unexpected RGB {arr.shape}')
    arr=arr[:,:,:3]
    if arr.dtype.kind=='f':
        if not np.isfinite(arr).all(): raise ValueError('Nonfinite RGB')
        if arr.max()<=1: arr=arr*255
    return np.ascontiguousarray(arr,dtype=np.uint8) if arr.dtype==np.uint8 else np.clip(arr,0,255).astype(np.uint8)


def verify_inputs(keys):
    if set(keys)!={'observation.state','observation.images.wrist','observation.images.front'}:
        raise ValueError('Unexpected model inputs: '+str(keys))

def digest(p):
    import hashlib
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def export(model,steps):
    import tempfile
    from safetensors import safe_open
    train=Path.cwd()/'outputs/train'
    jobs=sorted(train.glob('sort800_*_train_b4'))
    if not jobs: raise RuntimeError('No training job. Run from WSL project root.')
    job=jobs[-1]
    print('Job',job)
    src=job/'checkpoints'/f'{steps:06d}'/'pretrained_model'
    cfg=json.loads((src/'config.json').read_text())
    verify_inputs(cfg['input_features'])
    tc=json.loads((src/'train_config.json').read_text())
    if cfg['type']!='diffusion' or tc['steps']!=400000 or tc['dataset']['repo_id']!='local/advanced_sort800_v3': raise ValueError('Unexpected training config')
    for prefix in ('policy_preprocessor','policy_postprocessor'):
        if not json.loads((src/(prefix+'.json')).read_text()) or not list(src.glob(prefix+'*.safetensors')): raise ValueError(prefix)
    for p in [src/'model.safetensors',*src.glob('policy_*.safetensors')]:
        with safe_open(str(p),framework='pt',device='cpu') as f:
            if not f.keys(): raise ValueError(p)
    model.parent.mkdir(parents=True,exist_ok=True)
    def verify(target):
        for p in src.iterdir():
            if p.is_file() and digest(p)!=digest(target/p.name): raise RuntimeError('File mismatch, preserved existing model: '+str(p))
    if not model.exists():
        with tempfile.TemporaryDirectory(dir=model.parent) as d:
            target=Path(d)/'model'
            shutil.copytree(src,target)
            verify(target)
            target.rename(model)
    else: verify(model)
    print('SORT_EXPORT_OK',model)

def main():
    if len(sys.argv)==4 and sys.argv[1]=='_worker':
        return worker(sys.argv[2],Path(sys.argv[3]))
    k=int(sys.argv[1]) if len(sys.argv)>1 else 400
    if k not in (100,200,300,400): raise ValueError('Use 100,200,300,400')
    model=HERE.parent/'checkpoints'/f'sort800_b4_{k}000'
    if sys.platform=='linux': return export(model,k*1000)
    if Path(sys.prefix).name.lower()!='.venv-course': raise RuntimeError('Use Windows .venv-course')
    if not (model/'model.safetensors').exists(): raise FileNotFoundError(model)
    n=int(sys.argv[2]) if len(sys.argv)>2 else 1
    if not 1<=n<=25: raise ValueError('Episodes per case: 1..25')
    out=HERE/'policy_eval800'/datetime.now().strftime(f'K{k}_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Output',out,flush=True)
    env=dict(os.environ,PYTHONUTF8='1',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',SORT_MODEL=str(model),SORT_N=str(n))
    for key in ('PYTHONHOME','PYTHONPATH'): env.pop(key,None)
    rows=[]
    for c in CASES:
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'_worker',c,str(out)]
        log=out/(c+'.log')
        with log.open('x',encoding='utf8') as stream,subprocess.Popen(cmd,cwd=REPO,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as proc:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                if any(k in line for k in ['Graphics API','COURSE_SCENE','POLICY','peak_mm','Traceback','Error:']): print(line.rstrip(),flush=True)
        path=out/(c+'.json')
        if proc.returncode or not path.exists(): raise RuntimeError('Check '+str(log))
        new=json.loads(path.read_text())
        if len(new)!=2*n or any(r['case']!=c for r in new): raise RuntimeError('Incomplete '+c)
        rows.extend(new)
        (out/'summary.json').write_text(json.dumps(rows,indent=2))
    stats={}
    for split in ('baseline','outer'):
        selected=[r for r in rows if r['split']==split]
        stats[split]={}
        for key in ['all',*CASES]:
            part=[r for r in selected if key=='all' or r['case']==key]
            stats[split][key]=dict(total=len(part),wins=sum(r['success'] for r in part),lifts=sum(r['peak_mm']>=80 for r in part))
        print('SCORE',split,stats[split],flush=True)
    (out/'scores.json').write_text(json.dumps(stats,indent=2))
    print('SORT_EVAL_DONE',sum(r['success'] for r in rows),'/',len(rows),out,flush=True)

if __name__=='__main__': main()
