from pathlib import Path
import math
import bpy,sys,json
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit_body_edge import fit_body_edge
from fit_furniture_depth import fit as fit_furniture_depth
p,w=map(Path,sys.argv[-2:])
def read(path):return json.loads(path.read_text())
repo=Path.cwd()
sys.path.insert(0,str(repo/'tools'))
src=Path(__file__).with_name('import_clip_animation.py')
code=src.read_text().replace('primitive_cylinder_add(vertices=24','primitive_cylinder_add(vertices=64').replace('raise ValueError("Verified camera has changing pixel aspect")','pass')
namespace={'__name__':'multishot_import','__file__':str(src)}
exec(compile(code,str(src),'exec'),namespace)
c=read(p/'camera_track.json');a=read(p/'actor_tracks.json');shots=read(p/'shots.json')
actor_file=p/'actor_tracks.json'
if any(t.get('furniture_occlusion_samples') for t in a['tracks']):
    render_actor_file=w/'render_actor_tracks.json'
    decisions=fit_furniture_depth(p,actors=a,output=render_actor_file)
    if decisions:actor_file=render_actor_file
from shot_motion import refine
exits=refine(a,c,shots)
from shot_presence import apply as enforce_presence, identity_rows
policy=read(p/'visibility.json') if (p/'visibility.json').is_file() else a.get('visibility_plan')
if policy is not None:
    enforce_presence(a,c,policy)
    from stable import solve
    from occlusion import prepare
    ids,report=solve(a,c,shots,identity_rows(read(p/'identity.json'),policy),read(w/'evidence.json'))
    report['geometry']=prepare(a,c,shots)
    print('SOLVED',report,flush=True)
    (w/'quality.json').write_text(json.dumps(report))
    (w/'resolved_identity.json').write_text(json.dumps(ids))
actor_file=w/'motion_actor_tracks.json'
actor_file.write_text(json.dumps(a,allow_nan=False))
print('MOTION_EXITS',exits,flush=True)
from fractions import Fraction
fps=float(Fraction(read(p/'timeline.json')['fps'])) if (p/'timeline.json').exists() else read(Path(shots[0]['bundle'])/'render_job.json')['timeline']['fps']
sys.argv=['blender','--','--camera-track',str(p/'camera_track.json'),'--actor-tracks',str(actor_file),'--output-blend',str(p/'sequence.blend'),'--metadata',str(p/'import.json'),'--no-save-blend','--fps',str(fps)]
layout=c['scene_frame']
for name in layout['hide_collections']:
    sys.argv.extend(['--hide-collection',name])
namespace['keyframe_near_architecture']=lambda *_:report['geometry']['cutaways']
namespace['main']()
for name in layout['show_collections']:
    col=bpy.data.collections[name]
    assert not col.hide_render and not col.hide_viewport
    assert any(o.visible_get() and not o.hide_render for o in col.all_objects if o.type=='MESH')
    print('TABLE VERIFIED',name,flush=True)
for name in layout['hide_collections']:
    if name in bpy.data.collections:assert bpy.data.collections[name].hide_render

s=bpy.context.scene;h=a['proxy_convention']['height_world'];count=len(c['frames'])
cuts=set();offset=0
for shot in shots:
    s.timeline_markers.new(Path(shot['key']).stem,frame=offset+1)
    offset+=shot['hi']-shot['lo']+1
    cuts.add(offset)
assert offset==s.frame_end==count
co=bpy.data.collections['ClipActors'];parts={}
for t in a['tracks']:
    tid=t['track_id'];root=bpy.data.objects[f'ClipActor_{tid:04d}']
    parts[tid]=[bpy.data.objects[root.name+tail] for tail in ('_Head','_Facing','_Body')]
    for o in parts[tid]:
        o.color=o.data.materials[0].diffuse_color
    for poly in parts[tid][2].data.polygons:poly.use_smooth=len(poly.vertices)==4
assert len(parts)*4==len(co.objects)
for i,cam in enumerate(c['frames']):
    s.frame_set(i+1)
    k=cam['intrinsics'];ratio=k[0][0]/k[1][1]
    s.camera.data['measured_fx_fy']=ratio
    s.camera.data.keyframe_insert(data_path='["measured_fx_fy"]',frame=i+1)
    s.camera.data.shift_y=(k[1][2]-c['resolution']['height']/2)*ratio/c['resolution']['width']
    s.camera.data.keyframe_insert(data_path='shift_y',frame=i+1)
    for t in a['tracks']:
        item=t['frames'][i];head,band,body=parts[t['track_id']]
        r=item['render_head_radius'];cap=.5*h-2*r
        body.scale=(item['render_radius']/.2,item['render_radius']/.2,max(.02,item.get('render_lower_extent',item['render_height'])-2*r)/(h-.22))
        body.location=(0,0,cap-.5*(h-.22)*body.scale.z)
        head.scale=(r/.11,r/.11,1.08*r/.11)
        rot=head.rotation_quaternion.to_matrix()
        extent=max(-(rot @ Vector([v.co[j]*head.scale[j] for j in range(3)])).z for v in head.data.vertices)
        head.location=(0,0,cap+extent-.08*r)
        band.location=head.location;band.scale=head.scale
        for o in (head,band,body):
            for key in ('location','scale'):o.keyframe_insert(data_path=key,frame=i+1)
            assert min(o.scale)>0 and not o.hide_render and o.visible_get()
for block in [s,s.camera,s.camera.data,*co.objects]:
    if not block.animation_data or not block.animation_data.action:continue
    act=block.animation_data.action
    curves=act.fcurves if hasattr(act,'fcurves') else [fc for layer in act.layers for strip in layer.strips for bag in strip.channelbags for fc in bag.fcurves]
    for fc in curves:
        for pt in fc.keyframe_points:pt.interpolation='CONSTANT' if round(pt.co.x) in cuts else 'LINEAR'
s.frame_set(1);s.render.engine='BLENDER_WORKBENCH'
s.render.resolution_x=960;s.render.resolution_y=540;s.render.resolution_percentage=100
s.display.shading.light='STUDIO';s.display.shading.color_type='TEXTURE'
s.display.shading.show_shadows=False;s.display.shading.show_cavity=False;s.display.shading.show_specular_highlight=False
s.render.image_settings.file_format='JPEG';s.display.render_aa='OFF'
band_shapes={t['track_id']:[tuple(v.co) for v in parts[t['track_id']][1].data.vertices]
             for t in a['tracks'] if any('eye_band_offset' in f for f in t['frames'])}
visible_ids=[]
cutaways=report['geometry']['cutaways']
changed={name for _,_,names in cutaways for name in names}
maxerr=0.
for i in range(count):
    s.frame_set(i+1)
    for start,end,hidden in cutaways:
        if start==i:
            for name in changed:bpy.data.objects[name].hide_render=name in hidden
    ratio=s.camera.data['measured_fx_fy']
    s.render.pixel_aspect_x=max(1.,1/ratio)
    s.render.pixel_aspect_y=max(1.,ratio)
    K=c['frames'][i]['intrinsics']
    W,H=c['resolution']['width'],c['resolution']['height']
    mat=s.camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),
                x=s.render.resolution_x,y=s.render.resolution_y,
                scale_x=s.render.pixel_aspect_x,scale_y=s.render.pixel_aspect_y)
    for xx,yy in ((0,0),(W,H)):
        u=mat@Vector(((xx-K[0][2])/K[0][0],(K[1][2]-yy)/K[1][1],-1.,1.))
        err=max(abs(.5*W*(1+u.x/u.w)-xx),abs(.5*H*(1-u.y/u.w)-yy))
        if err>.5:raise ValueError(('camera reprojection error',i,err))
        maxerr=max(maxerr,err)
    for track in a['tracks']:
        item=track['frames'][i]
        tid=track['track_id']
        # Set visibility on every rendered frame, including re-entry.
        absent=bool(item.get('render_absent'))
        for part in parts[tid]:
            part.hide_render=absent
        if absent:
            continue
        if tid in band_shapes:
            band=parts[tid][1]
            shift=item.get('eye_band_offset',0.)
            for vertex,(x,y,z) in zip(band.data.vertices,band_shapes[tid]):
                radial=math.hypot(x,y)
                radius=math.hypot(radial,z)
                angle=math.atan2(z,radial)+shift
                factor=radius*math.cos(angle)/max(radial,1e-8)
                vertex.co=(x*factor,y*factor,radius*math.sin(angle))
            band.data.update()
        edge=item.get('visible_shoulder_edge')
        if edge:
            body=parts[track['track_id']][2]
            cam_matrix=s.camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),
                x=s.render.resolution_x,y=s.render.resolution_y,
                scale_x=s.render.pixel_aspect_x,scale_y=s.render.pixel_aspect_y) @ s.camera.matrix_world.inverted()
            gain,_,_=fit_body_edge(body,cam_matrix,edge,.68*item['render_head_radius']/item['render_radius'])
            if gain<1.:
                body.scale.x*=gain
                body.scale.y*=gain
                body.keyframe_insert(data_path='scale',frame=i+1)
                bpy.context.view_layer.update()
    assert all(all(o.hide_render==bool(t['frames'][i].get('render_absent')) for o in parts[t['track_id']]) for t in a['tracks'])
    visible_ids.append(sorted(t for t,objects in parts.items() if not objects[0].hide_render))
    s.render.filepath=str(w/'solid'/f'{i+1:06d}.jpg')
    bpy.ops.render.render(write_still=True)
report['camera_max_error_px']=maxerr
(w/'quality.json').write_text(json.dumps(report))
(w/'visibility_check.json').write_text(json.dumps(visible_ids))
