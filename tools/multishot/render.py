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
src=repo/'tools/import_clip_animation.py'
code=src.read_text().replace('primitive_cylinder_add(vertices=24','primitive_cylinder_add(vertices=64').replace('raise ValueError("Verified camera has changing pixel aspect")','pass')
namespace={'__name__':'multishot_import','__file__':str(src)}
exec(compile(code,str(src),'exec'),namespace)
c=read(p/'camera_track.json');a=read(p/'actor_tracks.json');shots=read(p/'shots.json')
actor_file=p/'actor_tracks.json'
if any(t.get('furniture_occlusion_samples') for t in a['tracks']):
    render_actor_file=w/'render_actor_tracks.json'
    decisions=fit_furniture_depth(p,actors=a,output=render_actor_file)
    if decisions:actor_file=render_actor_file
camera_file=p/'camera_track.json'
if a.get('render_views'):
    from reviewed_view import apply_views
    from season_contract import digest
    apply_views(a,c,shots,digest(camera_file))
    camera_file=w/'render_camera_track.json'
    camera_file.write_text(json.dumps(c,allow_nan=False))
from visibility import solve, cutaway_keys, stable_cutaways
cutaways={}
rosters,visibility_report=solve(bpy.context.scene,c,a,shots,read(p/'identity.json'),read(p/'association_input.json'),cutaways)
(p/'visibility_report.json').write_text(json.dumps(visibility_report))
if visibility_report or a.get('render_views'):
    actor_file=w/'render_actor_tracks.json'
    actor_file.write_text(json.dumps(a,allow_nan=False))
from fractions import Fraction
fps=float(Fraction(read(p/'timeline.json')['fps'])) if (p/'timeline.json').exists() else read(Path(shots[0]['bundle'])/'render_job.json')['timeline']['fps']
sys.argv=['blender','--','--camera-track',str(camera_file),'--actor-tracks',str(actor_file),'--output-blend',str(p/'sequence.blend'),'--metadata',str(p/'import.json'),'--no-save-blend','--fps',str(fps)]
namespace['main']()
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
# Bake the union. Changing a flag between frame_set calls is insufficient
# because Blender evaluates visibility curves again during the render.
original=read(p/'import.json')['near_camera_cutaways']
cutaways=stable_cutaways(cutaways,original,count)
(p/'camera_cutaways.json').write_text(json.dumps(cutaways))
for name,keys in cutaway_keys(cutaways,original,count).items():
    obj=s.objects[name]
    for frame,hide in keys:
        for prop in ('hide_render','hide_viewport'):
            setattr(obj,prop,hide)
            obj.keyframe_insert(data_path=prop,frame=frame)
for i in range(count):
    s.frame_set(i+1)
    ratio=s.camera.data['measured_fx_fy']
    s.render.pixel_aspect_x=max(1.,1/ratio)
    s.render.pixel_aspect_y=max(1.,ratio)
    for track in a['tracks']:
        item=track['frames'][i]
        tid=track['track_id']
        absent=tid not in rosters[i]
        for part in parts[tid]:
            part.hide_render=absent
        if absent:continue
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
    s.render.filepath=str(w/'solid'/f'{i+1:06d}.jpg')
    bpy.ops.render.render(write_still=True)
