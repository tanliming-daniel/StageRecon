"""Fit cylinder radius against visible torso scanlines in the evaluated shot camera."""
import numpy as np

def fit_body_edge(body, camera_matrix, evidence, min_factor):
    verts = np.array([(*v.co,1.) for v in body.data.vertices])
    edges = np.array([tuple(e.vertices) for e in body.data.edges])
    matrix = np.asarray(camera_matrix @ body.matrix_world)
    left = evidence['side'] == 'left'
    def residual(factor):
        points = (verts * [factor,factor,1.,1.]) @ matrix.T
        if np.min(points[:,3]) <= 1.e-5: return None
        uv = points[:,:2] / points[:,3,None]*[.5,-.5]+[.5,.5]
        a,b = uv[edges[:,0]],uv[edges[:,1]]
        errors = []
        for y,target in evidence['rows']:
            cross=(a[:,1]>y)!=(b[:,1]>y)
            if not np.any(cross): continue
            p,q=a[cross],b[cross]
            xs=p[:,0]+(q[:,0]-p[:,0])*(y-p[:,1])/(q[:,1]-p[:,1])
            errors.append(xs.max()-target if left else target-xs.min())
        return float(np.median(errors)) if len(errors)>=4 else None
    before=residual(1.)
    if before is None or before<=.004: return 1.,before,before
    lo,hi=min(1.,min_factor),1.
    if residual(lo) is None: return 1.,before,before
    for _ in range(16):
        mid=(lo+hi)/2
        err=residual(mid)
        if err is None:return 1.,before,before
        if err>0:hi=mid
        else:lo=mid
    return hi,before,residual(hi)
