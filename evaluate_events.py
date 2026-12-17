"""Offline diagnostics. No live AIS subscription."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
    confusion_matrix,roc_auc_score,average_precision_score,precision_recall_curve,roc_curve,auc)
from backend.replay_service import REPLAY_PATH
from seaguard.simulation.scenario_builder import ScenarioBuilder
from seaguard.inference.hybrid_engine import HybridDetectionEngine
from seaguard.safety.collision_detector import CollisionDetector
from backend.trajectory import paths, load_model, merge, encounters


def metrics(y,p,s=None):
    result={k:float(f(y,p,zero_division=0)) for k,f in
            [('precision',precision_score),('recall',recall_score),('f1',f1_score)]}
    result.update(n=len(y),accuracy=accuracy_score(y,p),matrix=confusion_matrix(y,p,labels=[0,1]).tolist())
    if s is not None:
        prec,rec,_=precision_recall_curve(y,s)
        fp,tp,_=roc_curve(y,s)
        result.update(roc=roc_auc_score(y,s),ap=average_precision_score(y,s),pr=auc(rec,prec),
                      rocCurve=np.c_[fp,tp].tolist(),prCurve=np.c_[rec,prec].tolist())
    return result


def anomalies():
    engine=HybridDetectionEngine()
    y,ai,scores,phys=[],[],[],[]
    for seed in (42,77,109):
        scenario=ScenarioBuilder(REPLAY_PATH,seed=seed).build()
        truth=scenario['ground_truth']
        obs,windows=engine.detect(scenario['modified'])
        for r in windows.itertuples():
            def inside(df):
                return ((df.vessel_id_int==r.vessel_id_int)&(df.trip_id.astype(str)==str(r.trip_id))&
                        df.timestamp_sec.between(r.start_timestamp,r.end_timestamp))
            y.append(bool(inside(truth).any()))
            ai.append(bool(r.ai_anomaly))
            scores.append(float(r.ai_score))
            phys.append(bool(obs.loc[inside(obs),'physical_anomaly'].any()))
    return {'Transformer':metrics(y,ai,scores),'Physical':metrics(y,phys),
            'Hybrid':metrics(y,np.logical_or(ai,phys))}


def collisions(radius=.5):
    # Crossing and turning tracks. Future proximity labels use simulated positions only.
    rng=np.random.default_rng(92)
    model=load_model()
    det=CollisionDetector()
    y,base,mixed,leads=[],[],[],[]
    for _ in range(240):
        speeds=rng.uniform(5,20,2)
        angles=rng.uniform(0,2*np.pi,2)
        turn=rng.uniform(-.9,.9,2)
        crossing=rng.uniform(120,950)
        t=np.arange(-90,1801,5)
        courses=angles[:,None]+turn[:,None]*np.clip((t-60)/180,0,1)
        velocity=speeds[:,None,None]*np.stack([np.sin(courses),np.cos(courses)],-1)/3600
        pos=np.cumsum(velocity*5,axis=1)
        pos-=pos[:,18:19].copy()
        pos-=velocity[:,18:19]*crossing
        pos[1]+=rng.normal(0,.65,2)
        dist=np.linalg.norm(pos[0]-pos[1],axis=1)
        if dist[18]<=radius:
            continue
        hit=np.flatnonzero(dist[18:]<=radius)
        y.append(bool(len(hit)))
        found=None
        for second in range(0,181,30):
            j=18+second//5
            if len(hit) and second>=hit[0]*5:
                break
            tracks={}
            vessels=[]
            for i in (0,1):
                q=[dict(timestamp_sec=1000+int(t[k]),lon_raw=23.55+float(pos[i,k,0])/47.4,
                    lat_raw=37.8+float(pos[i,k,1])/60,speed_raw=float(speeds[i]),
                    course_raw=float(np.degrees(courses[i,k])%360)) for k in range(j-17,j+1)]
                tracks[i]=q
                r=q[-1]
                vessels.append(dict(vessel_id=str(i),timestamp=r['timestamp_sec'],latitude=r['lat_raw'],
                    longitude=r['lon_raw'],speed=r['speed_raw'],course=r['course_raw']))
            now=1000+second
            original=det.detect(vessels,now)
            for a in original:a['pair_id']='0:1'
            enhanced=merge(original,encounters(vessels,paths(model,tracks,now),now))
            if second==0:
                base.append(bool(original))
                mixed.append(bool(enhanced))
            if enhanced:
                found=second
                break
        if len(hit) and found is not None:
            leads.append(int(hit[0]*5-found))
    return dict(CPA=metrics(y,base),Combined=metrics(y,mixed),
                medianLeadSeconds=float(np.median(leads)),alertsWithLead=len(leads))


if __name__=='__main__':
    out=Path('frontend/src/results')
    c=collisions()
    print(c,flush=True)
    (out/'collision.json').write_text(json.dumps(c))
    (out/'collision1.json').write_text(json.dumps(collisions(1.0)))
    a=anomalies()
    (out/'anomaly.json').write_text(json.dumps(a))
    print({k:v['matrix'] for k,v in a.items()})
