"""Permutation SHAP on the held-out longitudinal residual, plus a split-conformal distance radius."""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from train_horizons import samples

if __name__=='__main__':
    groups,x,y=map(np.array,zip(*samples(np.arange(30,181,30))))
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=73).split(x,groups=groups))
    def fit(ids):
        return ExtraTreesRegressor(n_estimators=48,max_depth=9,min_samples_leaf=15,
                                   random_state=73,n_jobs=2).fit(x[ids],y[ids])
    model=fit(train)
    subset=np.random.default_rng(73).choice(test,min(256,len(test)),replace=False)
    rng=np.random.default_rng(901)
    # Monte Carlo interventional Shapley values, 32 random paths per example.
    bg=x[rng.choice(train,(32,len(subset)))].reshape(-1,x.shape[1]).copy()
    target=np.tile(x[subset],(32,1))
    order=rng.random(bg.shape).argsort(axis=1)
    rows=np.arange(len(bg))
    prev=model.predict(bg)[:,-2]
    start=prev.copy()
    contrib=np.zeros_like(bg)
    for col in order.T:
        bg[rows,col]=target[rows,col]
        score=model.predict(bg)[:,-2]
        contrib[rows,col]=score-prev
        prev=score
    assert np.allclose(contrib.sum(axis=1),prev-start)
    vals=contrib.reshape(32,len(subset),-1).mean(axis=0)
    names=['Speed']+[f'{name} · {n}s' for name in ('Speed change','Turn sine × speed',
        'Turn curvature × speed','Forward drift','Side drift','Lag age') for n in (15,30,60)]
    scores=np.abs(vals).mean(axis=0)*1852
    result={'features':sorted(zip(names,scores.tolist()),key=lambda item:-item[1])[:7]}
    # Empirical calibration using disjoint vessels. Windows are dependent.
    tr,cal=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=17)
                .split(x[train],groups=groups[train]))
    model=fit(train[tr])
    def error(ids):
        return np.linalg.norm((y[ids]-model.predict(x[ids]))[:,-2:],axis=1)*1852
    q=float(np.quantile(error(train[cal]),.9,method='higher'))
    result.update(q90=q,coverage=float(np.mean(error(test)<=q)),calibration=len(cal))
    print(result)
    Path('frontend/src/results/explain.json').write_text(json.dumps(result))
