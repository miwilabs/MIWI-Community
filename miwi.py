"""Local MIWI Community entry point. No network services or existing MIWI profiles."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

from core import genesis_cortex, media_math
from core.infinite_cortex import InfiniteCortex


def project_path(project, home):
    if not re.fullmatch('[a-z0-9][a-z0-9_-]{0,47}', project):
        raise ValueError('Use a lowercase project ID with 1 to 48 letters, numbers, "_" or "-".')
    if re.fullmatch('con|prn|aux|nul|(?:com|lpt)[0-9]',project):
        raise ValueError('Reserved project name.')
    home = home.resolve()
    dest = home / project / 'cortex.sqlite3'
    if dest.resolve() != dest:
        raise ValueError('Linked project storage is disabled.')
    return dest


def note(home, project, action, text):
    path = project_path(project,home)
    if action not in ('remember','recall') or not text.strip() or len(text.encode()) > 4096:
        raise ValueError('Choose remember or recall and enter 1 to 4096 bytes of text.')
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    db = InfiniteCortex(path)
    try:
        return genesis_cortex.answer(action,text,db)
    finally:
        db.close_recall()


def shot(rig, frames, fps, beat_frames):
    from cinema import camera
    if rig not in camera.CAMERA_RIG_CATALOG or not (4 <= fps <= 120 and fps <= frames <= fps*30):
        raise ValueError('Use a listed rig at 4 to 120 fps for 1 to 30 seconds.')
    if any(i < 0 or i >= frames for i in beat_frames):
        raise ValueError('Beat frames must be inside the shot.')
    trajectory = camera.solve_se3_camera_trajectory(rig,duration_sec=frames/fps,fps=fps)
    if trajectory['num_frames'] != frames:
        raise ValueError('Unsupported frame count for this camera.')
    beats = sorted(set(beat_frames))
    cues = camera.couple_trajectory_to_48khz_audio_beats(trajectory,[i/fps for i in beats])
    return dict(schema=1,rig=rig,fps=fps,sample_rate=48000,
                beats=[{'frame':i,'sample':(48000*i+fps//2)//fps} for i in beats],
                locked_ratio=cues['beats_locked_ratio'],
                frames=[dict(frame=i,position=list(map(float,f['p'])),
                             rotation=[[float(x) for x in row] for row in f['R']],
                             focus_m=float(f['focus_distance_m']),lens_mm=float(f['focal_length_mm']))
                        for i,f in enumerate(trajectory['frames'])])


def mesh(prompt):
    from cinema import world
    scene,material = world.prompt_to_sdf_scene_spec(prompt)
    data = world.compile_sdf_scene_to_mesh(scene,material=material,resolution=24)
    result = world.export_wavefront_obj(data)
    if not result['valid_obj']:
        raise ValueError('No valid surface in this scene.')
    return result['obj_text']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',default='demo')
    sub=p.add_subparsers(dest='task',required=True)
    for op in ['remember','recall','media']:
        sub.add_parser(op).add_argument('text',nargs='+')
    sub.add_parser('rigs')
    cam=sub.add_parser('shot')
    cam.add_argument('--rig',default='crane_jib_reveal')
    cam.add_argument('--frames',default=96,type=int)
    cam.add_argument('--fps',default=24,type=int)
    cam.add_argument('--beats',nargs='*',default=[],type=int)
    cam.add_argument('output',type=Path)
    model=sub.add_parser('mesh')
    model.add_argument('prompt')
    model.add_argument('output',type=Path)
    args=p.parse_args()
    if args.task in ('remember','recall'):
        home=Path(os.getenv('MIWI_COMMUNITY_HOME') or Path.home()/'.miwi-community')
        print(note(home,args.project,args.task,' '.join(args.text)))
    elif args.task=='media':
        print(media_math.calculate(' '.join(args.text)))
    elif args.task=='rigs':
        from cinema.camera import CAMERA_RIG_CATALOG
        print('\n'.join(sorted(CAMERA_RIG_CATALOG)))
    else:
        if args.task=='shot':
            data=json.dumps(shot(args.rig,args.frames,args.fps,args.beats),indent=2,allow_nan=False)
        else:
            data=mesh(args.prompt)
        with args.output.open('x',encoding='utf8') as output:
            output.write(data)
        print('Created',args.output)


if __name__=='__main__':
    try:
        main()
    except (ValueError, OSError, ImportError) as error:
        sys.exit(str(error))

