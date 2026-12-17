"""Rebuild with scikit-learn. Inference needs only NumPy."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from backend.trajectory import FIELDS, H, MODEL, features, predict, load_model


def samples():
    for shard in (98,99):
        df = pd.read_parquet(f'data/shard_{shard}.parquet')
        for (mid,_),g in df.groupby(['vessel_id_int','trip_id']):
            a = g.sort_values('timestamp_sec').drop_duplicates('timestamp_sec')[FIELDS].to_numpy(float)
            t,x,y,s,c = a.T
            for i in np.flatnonzero((s>=1)&(t<=t[-1]-300)):
                j = t.searchsorted(t[i]+300)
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


def export(forest):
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


if __name__=='__main__':
    groups,x,y=map(np.array,zip(*samples()))
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(x,groups=groups))
    assert not set(groups[tr]) & set(groups[te])
    train=ExtraTreesRegressor(n_estimators=48,max_depth=9,min_samples_leaf=15,
                              random_state=42,n_jobs=2).fit(x[tr],y[tr])
    export(train)
    p=predict(load_model(),x[te])
    assert np.allclose(p.reshape(len(te),-1),train.predict(x[te]))
    target=y[te].reshape(p.shape)
    report={'training_windows':len(tr),'test_windows':len(te),
            'training_vessels':len(set(groups[tr])),'test_vessels':len(set(groups[te]))}
    for name,diff in [('constant',target),('ml',target-p)]:
        err=np.linalg.norm(diff,axis=2)*1852
        report[name]={str(h):[round(float(v),1) for v in (e.mean(),np.median(e),np.percentile(e,90))]
                      for h,e in zip(H,err.T)}
    print(report)
    MODEL.with_suffix('.json').write_text(json.dumps(report,indent=2))
