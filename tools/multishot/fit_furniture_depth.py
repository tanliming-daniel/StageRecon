"""Blender background prepass. Usage: blender -b BASE -P this.py -- PACKAGE.

Writes corrected actor_tracks.json in PACKAGE and a depth report. Camera,
actor and shot files use the ordinary multishot export layout.
"""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from crop_geometry import projected_head
from proxy_lower_extent import fixed_lower_length


def make_caster(scene, alignment, camera):
    rot=np.asarray(camera['world_to_camera_rotation'])
    origin=np.asarray(camera['camera_center'])
    start=alignment@np.r_[origin,1.]
    kinv=np.linalg.inv(camera['intrinsics'])
    deps=bpy.context.evaluated_depsgraph_get()
    back=np.linalg.inv(alignment)
    def query(x,y):
        direction=alignment[:3,:3]@rot.T@kinv@[x,y,1.]
        ray=Vector(direction).normalized()
        point=Vector(start[:3])
        for _ in range(12):
            ok,loc,normal,_,obj,_=scene.ray_cast(deps,point,ray)
            if not ok:return None
            if obj.hide_render or not obj.visible_get() or obj.type!='MESH':
                point=loc+.001*ray
                continue
            raw=(back@np.r_[loc[:],1.])[:3]
            depth=(rot@(raw-origin))[2]
            return obj,depth,normal.z
        return None
    return query


def is_top(hit):
    if hit is None or hit[2]<.65:return False
    obj=hit[0]
    return bool(obj.get('previs_occluder',False)) or any(
        s in obj.name.casefold() for s in ('table','counter','worktop','desk','台面','餐桌','桌面'))


def apply_gain(f,cam,gain):
    origin=np.asarray(cam['camera_center'])
    anchor=np.asarray(f['head_anchor_world'])
    delta=(gain-1)*(anchor-origin)
    for key in ('head_anchor_world','proxy_center_world','position_world','shoulder_world','pelvis_world'):
        if f.get(key) is not None:f[key]=(np.asarray(f[key])+delta).tolist()
    f['render_head_radius']*=gain
    f['render_radius']*=gain
    f['animation_keyframe']=True


def fit(p, actors=None, output=None):
    read=lambda n:json.loads((p/(n+'.json')).read_text())
    if actors is None:actors=read('actor_tracks')
    if output is None:output=p/'actor_tracks.json'
    if not any(t.get('furniture_occlusion_samples') and not t.get('furniture_depth_applied') for t in actors['tracks']):return []
    cameras=read('camera_track');cams=cameras['frames']
    shots=read('shots')
    width=cameras['resolution']['width'];height=cameras['resolution']['height']
    align=cameras.get('scene_frame',{}).get('world_to_blender')
    if align is None:return []
    alignment=np.asarray(align)
    s=bpy.context.scene
    report=[]
    for t in actors['tracks']:
        decisions=[]
        for segment in t.get('furniture_occlusion_samples',[]) if not t.get('furniture_depth_applied') else []:
            start,end=segment['start'],segment['end']
            key=dict(track=t['track_id'],start=start,end=end)
            estimates=[]
            for sample in segment['samples']:
                i=sample['frame'];cam=cams[i];f=t['frames'][i]
                query=make_caster(s,alignment,cam)
                R=np.asarray(cam['world_to_camera_rotation'])
                up=R@np.asarray(f['proxy_up_world'])
                cap=R@np.asarray(f['head_anchor_world'])+cam['world_to_camera_translation']-2*f['render_head_radius']*up
                values=[]
                for xn,yn in sample['points']:
                    x,y=xn*width,yn*height
                    previous=None
                    have_previous=False
                    for yy in np.linspace(y-.095*height, y+.095*height,17):
                        hit=query(x,yy)
                        if have_previous and is_top(hit) and not is_top(previous) and (previous is None or previous[1]>hit[1]+.18*cameras['scene_frame'].get('units_per_meter',1)):
                            k=cam['intrinsics']
                            ny=(yy-k[1][2])/k[1][1]
                            denominator=up[1]-ny*up[2]
                            if abs(denominator)<.1:break
                            drop=(cap[1]-ny*cap[2])/denominator
                            front=cap[2]-drop*up[2]-f['render_radius']*np.sqrt(max(0,1-up[2]**2))
                            if front>.1 and 0<drop<f['render_height']*.95:
                                values.append((hit[1]+.03*cameras['scene_frame'].get('units_per_meter',1))/front)
                            break
                        previous=hit
                        have_previous=True
                if len(values)>=2 and np.ptp(values)<.30:
                    estimates.append(float(np.median(values)))
            if len(estimates)<max(4,len(segment['samples'])*.15):continue
            # Depth evidence is a lower bound: use the upper supported bound
            # over the shot so the strongest sustained occlusion also works.
            desired=float(np.percentile(estimates,95))
            units=cameras['scene_frame'].get('units_per_meter',1)
            cap_gain=min(1.9,.165*units/np.median([t['frames'][i]['render_head_radius'] for i in range(start,end)]))
            # Protect the forward surface of the head and the centre of the
            # face against farther static walls/doors in every observed frame.
            for i in range(start,end):
                f=t['frames'][i];cam=cams[i]
                if f.get('observation_status')=='hold':continue
                head=projected_head(f,cam)
                if head is None:continue
                x,y,rx,ry=head
                query=make_caster(s,alignment,cam)
                R=np.asarray(cam['world_to_camera_rotation'])
                center=np.asarray(f['head_anchor_world'])-1.04*f['render_head_radius']*np.asarray(f['proxy_up_world'])
                z=(R@center+cam['world_to_camera_translation'])[2]
                for xx,yy in ((x,y),(x-.6*rx,y),(x+.6*rx,y),(x,y-.65*ry)):
                    if not (0<=xx<width and 0<=yy<height):continue
                    hit=query(xx,yy)
                    if hit:cap_gain=min(cap_gain,(hit[1]-.02*units)/z)
            gain=min(desired,cap_gain)
            report.append(dict(**key,desired=desired,cap=float(cap_gain),gain=float(gain),samples=len(estimates)))
            if gain<1.12:continue
            for i in range(start,end):apply_gain(t['frames'][i],cams[i],gain)
            lower=fixed_lower_length(t['frames'],cams,segment,
                lambda cam:make_caster(s,alignment,cam),width,height)
            if lower:report[-1]['lower_extent']=lower
            decisions.append((start,end,gain))
        if decisions:
            t['furniture_depth_applied']=decisions
            # Refresh whole-shot world holds from the nearest preceding source
            # or first reliable source. Never translate held poses along the new camera.
            observed=[i for i,f in enumerate(t['frames']) if f.get('position_source')!='cross_shot_world_hold']
            for i,f in enumerate(t['frames']):
                if f.get('position_source')!='cross_shot_world_hold':continue
                anchor=max((j for j in observed if j<i),default=observed[0])
                if not any(a<=anchor<b for a,b,_ in decisions):continue
                source=t['frames'][anchor]
                for field in ('head_anchor_world','proxy_center_world','position_world','shoulder_world',
                              'pelvis_world','render_radius','render_head_radius'):
                    if field in source:f[field]=source[field]
    tmp=output.with_suffix('.furniture.tmp')
    tmp.write_text(json.dumps(actors,allow_nan=False));tmp.replace(output)
    (output.parent/'furniture_depth_report.json').write_text(json.dumps(report,allow_nan=False))
    return report

if __name__=='__main__':
    print('FURNITURE_DEPTH',fit(Path(sys.argv[-1])))
