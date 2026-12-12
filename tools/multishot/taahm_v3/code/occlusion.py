"""Evaluate cutaway geometry on the unanimated set, prior to actor import."""
import numpy as np
from mathutils import Vector
import bpy
from crop_geometry import projected_head
from fit_furniture_depth import apply_gain

def prepare(a,c,shots):
    scene=bpy.context.scene
    for kind in ['show','hide']:
        for name in c['scene_frame'][kind+'_collections']:
            col=bpy.data.collections.get(name)
            if col:col.hide_viewport=col.hide_render=kind=='hide'
    bpy.context.view_layer.update()
    w,h=[c['resolution'][k] for k in ('width','height')]
    align=np.asarray(c['scene_frame']['world_to_blender'])
    cams=c['frames'];changes=[];depths=[];warnings=[]
    for shot in shots:
        l=shot['lo']-shots[0]['lo'];r=l+shot['hi']-shot['lo']+1
        hidden=set()
        def ray(cam):
            tr=align[:3,:3]@np.asarray(cam['world_to_camera_rotation']).T@np.linalg.inv(cam['intrinsics'])
            center=Vector(align[:3,:3]@cam['camera_center']+align[:3,3])
            deps=bpy.context.evaluated_depsgraph_get()
            def cast(x,y):
                d=Vector(tr@[x,y,1.])
                ok,p,_,_,obj,_=scene.ray_cast(deps,center,d.normalized())
                if ok:return obj,(p-center).length/d.length
                return None,1e6
            return cast
        # Use the union over the shot, including secondary walls exposed
        # behind the first cutaway. Never toggle an object during a pan.
        for layer in range(5):
            add=set()
            for i in sorted(set([*range(l,r,6),r-1])):
                query=ray(cams[i]);hits={}
                for y in (.075,.28,.5,.72,.925):
                    for x in (.05,.20,.35,.5,.65,.80,.95):
                        obj,z=query(x*w,y*h)
                        if obj and z<1.65:hits.setdefault(obj,[]).append(z)
                for obj,z in hits.items():
                    name=obj.name.casefold()
                    wall=any(tag in name for tag in ('wall','short return','pier','partition','hall return','doorway','jamb','pantry','poster','skirting','baseboard','casing','trim','patio ','light switch'))
                    if (wall and (len(z)>=2 or min(z)<1.1)) or (len(z)>=13 and np.median(z)<1.14) or (len(z)>=3 and min(z)<.48):
                        if obj.visible_get() and not obj.hide_render:add.add(obj)
            if not add:break
            for obj in add:obj.hide_set(True)
            hidden.update(add)
            bpy.context.view_layer.update()
        changes.append([l,r,sorted(o.name for o in hidden)])
        # Bound depth with static geometry only along supported head rays.
        # A common scale preserves the face projection and avoids z-order pops.
        for t in a['tracks']:
            fs=t['frames'];bounds=[];obs=[]
            for i in range(l,r):
                f=fs[i]
                if f.get('render_absent'):continue
                cam=cams[i];head=projected_head(f,cam)
                if head is None:continue
                x,y,rx,ry=head
                if not (.01*w<x<.99*w and .01*h<y<.99*h):continue
                if f.get('mask_fill',1)<.18:continue
                obs.append(i)
                if len(obs)%2!=1 and i<r-1:continue
                q=ray(cam)
                z=(np.array(cam['world_to_camera_rotation'])@f['head_anchor_world']+cam['world_to_camera_translation'])[2]
                probes=[q(x+dx*rx,y+dy*ry)[1] for dx,dy in ((0,0),(-.45,0),(.45,0),(0,-.46))]
                bounds.append((np.min(probes)-.07)/max(z,.1))
                # A full silhouette continuing below a counter/oven is evidence
                # of the actor standing in front of it. Ignore tables and seats
                # when the original silhouette terminates above the frame edge.
                if f.get('silhouette_bottom',0)>=.975*h and f.get('mask_fill',0)>.31:
                    for yy in [y+2.9*ry,y+4.7*ry,y+6.4*ry,.77*h,.86*h]:
                        if yy>=h*.95 or yy<y+2.5*ry:continue
                        obj,depth=q(x,yy)
                        if obj and depth<z and depth>.55*z and any(s in obj.name.lower() for s in
                            ('round top','table runner','base','worktop','slab','appliance','counter','range','stove','oven','fridge','geometry_','dishwasher')):
                            bounds.append((depth-.05)/z)
            if not bounds:continue
            gain=float(np.percentile(bounds,1))
            if gain>=.996:continue
            if gain<.48:
                warnings.append([t['track_id'],l,'deep_obstruction',gain])
                # Sparse masks behind a foreground person must not jump forward.
                if np.mean([fs[i].get('mask_fill',1)<.24 for i in range(l,r)])>.25:continue
            gain=max(.46,gain)
            for i in range(l,r):
                f=fs[i]
                if not f.get('render_absent'):
                    apply_gain(f,cams[i],gain)
                    f['render_lower_extent']=gain*f.get('render_lower_extent',f['render_height'])
            depths.append([t['track_id'],l,gain])
        for o in hidden:o.hide_set(False)
        bpy.context.view_layer.update()
    return dict(cutaways=changes,depth=depths,review=warnings)
