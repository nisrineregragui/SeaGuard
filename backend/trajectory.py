"""Short-horizon displacement model in vessel-relative coordinates."""
from pathlib import Path
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / 'models' / 'trajectory.npz'
H = np.arange(30,301,30)
FIELDS = ['timestamp_sec','lon_raw','lat_raw','speed_raw','course_raw']


def features(history):
    t,x,y,s,c = history.T
    if len(t)<3 or t[-1]-t[0]<60 or not 1<=s[-1]<=35:
        return
    if not (37.4<=y[-1]<=38.1 and 22.95<=x[-1]<=24):
        return
    idx = np.searchsorted(t,t[-1]-np.array([15,30,60]),side='right')-1
    age = t[-1]-t[idx]
    if (age>[45,60,90]).any() or np.diff(t[idx[-1]:]).max()>45:
        return
    if not np.isfinite(history[idx[-1]:]).all() or (s[idx[-1]:]>40).any():
        return
    angle = np.radians(c[-1])
    sn,cs = np.sin(angle),np.cos(angle)
    dx = (x[-1]-x[idx])*60*np.cos(np.radians(y[-1]))*3600/age
    dy = (y[-1]-y[idx])*60*3600/age
    if np.hypot(dx,dy).max()>45:
        return
    dc = np.radians(c[-1]-c[idx])
    return np.r_[s[-1],s[-1]-s[idx],s[-1]*np.sin(dc),s[-1]*(1-np.cos(dc)),
                 dx*sn+dy*cs-s[-1],dx*cs-dy*sn,age]


def load_model(path=MODEL):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def predict(model, inputs):
    # Vectorised tree traversal. Leaves point back to themselves.
    trees = np.arange(len(model['feature']))[:,None]
    node = np.zeros((len(trees),len(inputs)),dtype=int)
    for _ in range(9):
        f = model['feature'][trees,node]
        left = inputs[np.arange(len(inputs)),f] <= model['threshold'][trees,node]
        node = np.where(left,model['left'][trees,node],model['right'][trees,node])
    return model['values'][trees,node].mean(axis=0).reshape(-1,len(H),2)


def paths(model, queues, now, minutes=5):
    ids, rows, inputs = [],[],[]
    for mid,q in queues.items():
        r = q[-1]
        if not 0<=now-r['timestamp_sec']<=30 or r['speed_raw']<1:
            continue
        history = np.array([[v[k] for k in FIELDS] for v in q
                            if v['timestamp_sec']>=r['timestamp_sec']-100],dtype=float)
        z = features(history)
        if z is not None:
            ids.append(str(mid))
            rows.append(r)
            inputs.append(z)
    if not ids:
        return {}
    out = {}
    for mid,r,delta in zip(ids,rows,predict(model,np.array(inputs))):
        angle = np.radians(r['course_raw'])
        sn,cs = np.sin(angle),np.cos(angle)
        ahead,side = delta.T
        ahead = ahead+r['speed_raw']*H*(minutes/5)/3600
        lat = r['lat_raw']
        xy = np.c_[r['lon_raw']+(ahead*sn+side*cs)/(60*np.cos(np.radians(lat))),
                   lat+(ahead*cs-side*sn)/60]
        if np.isfinite(xy).all():
            out[mid] = [[r['lon_raw'],lat], *xy.tolist()]
    return out

def encounters(vessels, forecasts, now):
    """Closest distance on synchronized, piecewise-linear paths. No extrapolation past 180s."""
    from itertools import combinations
    from seaguard.safety.collision_detector import CollisionDetector
    if not forecasts:
        return []
    detector = CollisionDetector()
    eligible = {}
    for v in vessels:
        if not detector.is_valid(v,now) or now-v['timestamp']>30:
            continue
        mid = v['vessel_id']
        age = now-v['timestamp']
        if mid in forecasts:
            xy = np.asarray(forecasts[mid][:7],float)
        else:
            xy = np.array([[a['longitude'],a['latitude']] for a in
                           (detector.align_position(v,v['timestamp']+i*30) for i in range(7))])
        eligible[mid] = v, np.arange(7)*30-age, xy, abs(xy-xy[0]).max(axis=0)
    alerts = []
    for a,b in combinations(eligible,2):
        if a not in forecasts and b not in forecasts:
            continue
        va,ta,pa,da = eligible[a]
        vb,tb,pb,db = eligible[b]
        # Reject pairs too far apart to meet even at the largest predicted displacement.
        scale = np.array([60*np.cos(np.radians((va['latitude']+vb['latitude'])/2)),60])
        if np.any(abs((pa[0]-pb[0])*scale) >
                  .5+(da+db)*scale):
            continue
        times = np.union1d(np.union1d(ta,tb),[0])
        times = times[(times>=0)&(times<=min(ta[-1],tb[-1]))]
        xa = np.column_stack([np.interp(times,ta,col) for col in pa.T])
        xb = np.column_stack([np.interp(times,tb,col) for col in pb.T])
        r = (xa-xb)*scale
        dr = np.diff(r,axis=0)
        f = np.clip(-(r[:-1]*dr).sum(axis=1)/np.maximum((dr*dr).sum(axis=1),1e-15),0,1)
        dist = np.linalg.norm(r[:-1]+dr*f[:,None],axis=1)
        i = int(dist.argmin())
        cpa = float(dist[i])
        current = float(np.linalg.norm(r[0]))
        if cpa>.5 or current-cpa<.01:
            continue
        seconds = float(times[i]+f[i]*(times[i+1]-times[i]))
        def segment(x):
            p = x[i]+f[i]*(x[i+1]-x[i])
            return x[:i+1].tolist()+[p.tolist()]
        sa,sb = segment(xa),segment(xb)
        alerts.append(dict(vessel_a=a,vessel_b=b,pair_id=':'.join(sorted([a,b])),
            timestamp=now,current_distance_nm=current,cpa_nm=cpa,tcpa_minutes=seconds/60,
            risk_level=detector.classify_risk(cpa,seconds/60),alert_type='collision_risk',
            position_a=sa[0],position_b=sb[0],predicted_position_a=sa[-1],predicted_position_b=sb[-1],
            path_a=sa,path_b=sb,collision_center=np.mean([sa[-1],sb[-1]],axis=0).tolist(),
            prediction_timestamp=now+seconds,projection_minutes=seconds/60,
            course_a=va['course'],course_b=vb['course'],speed_a=va['speed'],speed_b=vb['speed'],
            method='ML' if a in forecasts and b in forecasts else 'ML + CPA'))
    return alerts


def merge(physical, learned):
    """Keep the physical warning if it is more severe or earlier at equal severity."""
    rank = {'critical':0,'high':1,'warning':2}
    def key(a):
        return rank[a['risk_level']], (0 if a['alert_type']=='dangerous_proximity'
                                      else a['tcpa_minutes'])
    pairs = {a['pair_id']:a for a in physical}
    for a in learned:
        old = pairs.get(a['pair_id'])
        detail = dict(distance=a['cpa_nm'],minutes=a['tcpa_minutes'],method=a['method'])
        chosen = min([old,a],key=key) if old else a
        pairs[a['pair_id']] = dict(chosen, learned=detail,
            physical=({'distance':old['cpa_nm'],'minutes':old['tcpa_minutes'],
                       'level':old['risk_level']} if old else None))
    return sorted(pairs.values(),key=key)
