"""Independent comparison on the same grouped holdout, without changing live weights."""
from pathlib import Path
import json,time
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from train_horizons import samples

OUT=Path('frontend/src/results')
torch.set_num_threads(2)
torch.manual_seed(73)
np.random.seed(73)


class Predictor(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.embed=nn.Linear(7,32)
        self.pos=nn.Parameter(torch.randn(1,3,32)*.02)
        if kind=='Transformer':
            self.net=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,.1,batch_first=True),2)
        else:
            self.net=getattr(nn,kind)(32,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,12))

    def forward(self,x):
        h=self.net(self.embed(x)+self.pos)
        return self.head((h if self.kind=='Transformer' else h[0])[:,-1])


def run():
    g,x,y=map(np.array,zip(*samples(np.arange(30,181,30))))
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=73).split(x,groups=g))
    assert not set(g[tr]) & set(g[te])
    mu=x[tr].mean(0)
    sd=x[tr].std(0).clip(.001)
    scale=y[tr].std(0).clip(.001)
    z=((x-mu)/sd).clip(-6,6)
    # Same seven inputs at each of the three past offsets (oldest first).
    seq=np.concatenate([np.repeat(z[:,:1,None],3,axis=2),z[:,1:].reshape(-1,6,3)],1)
    X=torch.tensor(seq[:,:,::-1].transpose(0,2,1).copy(),dtype=torch.float32)
    Y=torch.tensor(y/scale,dtype=torch.float32)
    result={'train':len(tr),'test':len(te),'ships':[len(set(g[tr])),len(set(g[te]))],'metrics':[]}
    def score(name,predict):
        predict()
        start=time.perf_counter()
        for _ in range(5):
            p=predict()
        ms=(time.perf_counter()-start)*200/len(te)
        err=(p-y[te]).reshape(-1,6,2)*1852
        distances=np.linalg.norm(err,axis=2)
        row=dict(model=name,ade=distances.mean(),fde=distances[:,-1].mean(),
                 mae=np.abs(err).mean(),rmse=np.sqrt((err**2).mean()),
                 p90=np.percentile(distances[:,-1],90),ms=ms)
        result['metrics'].append({k:round(float(v),6) if k!='model' else v for k,v in row.items()})
        print(result['metrics'][-1],flush=True)
    score('Constant',lambda:np.zeros((len(te),12)))
    forest=ExtraTreesRegressor(n_estimators=48,max_depth=9,min_samples_leaf=15,
                                random_state=73,n_jobs=2).fit(x[tr],y[tr])
    score('ExtraTrees',lambda:forest.predict(x[te]))
    for kind in ('LSTM','GRU','Transformer'):
        model=Predictor(kind)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        for epoch in range(12):
            for ids in torch.tensor(tr)[torch.randperm(len(tr))].split(256):
                opt.zero_grad()
                loss=nn.functional.smooth_l1_loss(model(X[ids]),Y[ids])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
        model.eval()
        with torch.no_grad():
            score(kind,lambda:model(X[te]).numpy()*scale)
        torch.save(dict(weights=model.state_dict(),mean=torch.tensor(mu),std=torch.tensor(sd),
                        scale=torch.tensor(scale)),f'evaluation/{kind}.pt')
    (OUT/'motion.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
