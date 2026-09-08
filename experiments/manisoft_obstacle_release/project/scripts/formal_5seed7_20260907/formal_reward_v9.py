"""State-only reward candidates; no expert actions, waypoint phase, or policy input changes."""
import numpy as np

def route_distance(state):
    """XY shortest path around the wall enlarged by tip radius+.05m.

    Visibility graph over two endpoints and four rectangle corners. For points
    already inside the enlarged rectangle, project to its nearest boundary and
    add the escape distance, keeping the potential finite. This is a tip-path
    heuristic, not a whole-arm collision checker or motion planner.
    """
    state=np.asarray(state)
    shape=state.shape[:-1]
    flat=state.reshape(-1,62).astype(np.float64)
    results=[]
    for start in range(0,len(flat),4096):
        s=flat[start:start+4096];n=len(s)
        point=s[:,30:32].copy();obj=s[:,54:57];goal=s[:,51:54]
        direction=goal[:,:2]-obj[:,:2]
        direction=direction/np.maximum(np.linalg.norm(direction,axis=-1,keepdims=True),1e-8)
        # Same cube half-size and contact shell as this fixed formal task.
        offset=.04*np.abs(direction).sum(-1)+.8*.045
        approach=obj[:,:2]-offset[:,None]*direction
        low=s[:,45:47]-.095;high=s[:,48:50]+.095
        escape=np.zeros(n)
        for endpoint in (point,approach):
            inside=((endpoint>low)&(endpoint<high)).all(-1)
            distances=np.stack((endpoint[:,0]-low[:,0],high[:,0]-endpoint[:,0],endpoint[:,1]-low[:,1],high[:,1]-endpoint[:,1]),-1)
            side=distances.argmin(-1)
            for index in range(4):
                mask=inside&(side==index)
                coordinate=index//2
                edge=low if index%2==0 else high
                escape[mask]+=distances[mask,index]
                endpoint[mask,coordinate]=edge[mask,coordinate]
        corners=np.stack((low,np.stack((high[:,0],low[:,1]),-1),high,np.stack((low[:,0],high[:,1]),-1)),1)
        nodes=np.concatenate((point[:,None],approach[:,None],corners),1)
        delta=nodes[:,None,:,:]-nodes[:,:,None,:]
        distance=np.linalg.norm(delta,axis=-1)
        a=nodes[:,:,None,:]
        parallel=np.abs(delta)<1e-12
        safe_delta=np.where(parallel,1.,delta)
        t1=(low[:,None,None,:]+1e-7-a)/safe_delta
        t2=(high[:,None,None,:]-1e-7-a)/safe_delta
        near=np.minimum(t1,t2);far=np.maximum(t1,t2)
        outside=(a<=low[:,None,None,:]+1e-7)|(a>=high[:,None,None,:]-1e-7)
        near=np.where(parallel,-np.inf,near);far=np.where(parallel,np.inf,far)
        blocked=(np.maximum(near.max(-1),0)<np.minimum(far.min(-1),1))&~(parallel&outside).any(-1)
        distance=np.where(blocked,np.inf,distance)
        distance[:,np.arange(6),np.arange(6)]=0
        for k in range(6):distance=np.minimum(distance,distance[:,:,k,None]+distance[:,None,k,:])
        xy=distance[:,0,1]+escape
        # Goal lies beyond this wall in this task. Reject unsupported geometry.
        if not np.isfinite(xy).all():
            bad=int(np.flatnonzero(~np.isfinite(xy))[0])
            raise ValueError(f'Unreachable route endpoint: p={point[bad]}, approach={approach[bad]}, low={low[bad]}, high={high[bad]}, state={s[bad,45:]}')
        results.append(np.hypot(xy,s[:,32]-obj[:,2]))
    return np.concatenate(results).reshape(shape).astype(np.float32)

def reward_components(s,ns,success,failure,version='legacy'):
    s=np.asarray(s);ns=np.asarray(ns)
    old_goal=np.linalg.norm(s[...,54:56]-s[...,51:53],axis=-1)
    new_goal=np.linalg.norm(ns[...,54:56]-ns[...,51:53],axis=-1)
    contact=(ns[...,61]>.5)&(s[...,61]<.5)
    if version=='route':
        old_distance=route_distance(s)*(s[...,61]<.5)
        new_distance=route_distance(ns)*(ns[...,61]<.5)
        approach=100*(old_distance-new_distance)
    else:
        old_tip=np.linalg.norm(s[...,30:33]-s[...,54:57],axis=-1)
        new_tip=np.linalg.norm(ns[...,30:33]-ns[...,54:57],axis=-1)
        approach=20*(old_tip-new_tip)*(s[...,61]<.5)
    return dict(step=np.full_like(old_goal,-.02),approach=approach,
                object_progress=1000*(old_goal-new_goal),contact=10*contact.astype(np.float32),
                success=100*np.asarray(success,dtype=np.float32),
                failure=-(10 if version=='legacy' else 100)*np.asarray(failure,dtype=np.float32))

def reward(s,ns,success,failure,version='legacy'):
    if version not in ('legacy','failure100','route'):raise ValueError(version)
    return sum(reward_components(s,ns,success,failure,version).values()).astype(np.float32)
