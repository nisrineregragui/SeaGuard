"""Rebuild with scikit-learn. Inference needs only NumPy."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from backend.trajectory import FIELDS, features, predict
from pathlib import Path


def samples(H):
    for shard in (98,99):
        df = pd.read_parquet(f'data/shard_{shard}.parquet')
        for (mid,_),g in df.groupby(['vessel_id_int','trip_id']):
            a = g.sort_values('timestamp_sec').drop_duplicates('timestamp_sec')[FIELDS].to_numpy(float)
            t,x,y,s,c = a.T
            for i in np.flatnonzero((s>=1)&(t<=t[-1]-H[-1])):
                j = t.searchsorted(t[i]+H[-1])
                future = a[i:j+1]
                if not np.isfinite(future).all() or np.diff(future[:,0]).max()>45:
                    continue
                z = features(a[t.searchsorted(t[i]-100):i+1])
                if z is None:
                    continue
                dx = (np.interp(t[i]+H,t,x)-x[i])*60*np.cos(np.radians(y[i]))
                dy = (np.interp(t[i]+H,t,y)-y[i])*60
                if (np.hypot(dx,dy)>45*H/3600).any():
                    continue
                sn,cs = np.sin(np.radians(c[i])),np.cos(np.radians(c[i]))
                yield mid,z,np.c_[dx*sn+dy*cs-s[i]*H/3600,dx*cs-dy*sn].ravel()


def export(forest,MODEL):
    nodes = [e.tree_ for e in forest.estimators_]
    arrays = {}
    for key in ['left','right','feature','threshold','values']:
        blocks=[]
        for tree in nodes:
            if key=='values':
                value=tree.value[:,:,0]
            elif key in ('left','right'):
                child=getattr(tree,'children_'+key)
                value=np.where(child<0,np.arange(tree.node_count),child)
            else:
                value=getattr(tree,key)
            blocks.append(value)
        size=max(map(len,blocks))
        arrays[key]=np.stack([np.pad(v,[(0,size-len(v))]+[(0,0)]*(v.ndim-1)) for v in blocks])
    np.savez_compressed(MODEL,**arrays)


def train(x,y):
    return ExtraTreesRegressor(n_estimators=48,max_depth=9,min_samples_leaf=15,
                               random_state=42,n_jobs=2).fit(x,y)


if __name__=='__main__':
    report={}
    for minutes in [5,10,15,30]:
        steps=np.arange(1,11)*minutes*6
        groups,x,y=map(np.array,zip(*samples(steps)))
        n=len(set(groups))
        pred=np.zeros_like(y)
        for tr,te in GroupKFold(n_splits=min(5,n)).split(x,groups=groups):
            assert not set(groups[tr]) & set(groups[te])
            pred[te]=train(x[tr],y[tr]).predict(x[te])
        row=dict(vessels=n,windows=len(x),folds=min(5,n))
        for name,diff in [('constant',y),('ml',y-pred)]:
            e=np.linalg.norm(diff[:,-2:],axis=1)*1852
            row[name]=[round(float(z),1) for z in (e.mean(), np.median(e),np.percentile(e,90),
                np.mean([e[groups==g].mean() for g in np.unique(groups)]))]
        model=train(x,y)
        dest=Path(f'models/horizon_{minutes}.npz')
        export(model,dest)
        with np.load(dest,allow_pickle=False) as data:
            assert np.allclose(predict(dict(data),x[:100]).reshape(-1,20),model.predict(x[:100]))
        report[minutes]=row
        print(minutes,row,flush=True)
        Path('models/horizons.json').write_text(json.dumps(report,indent=2))
