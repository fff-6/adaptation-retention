from pathlib import Path
import os, sys, json, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path(os.environ.get('ADRD_REPO',Path(__file__).resolve().parents[2]))
DATA=Path(os.environ.get('ADRD_DATA',str(ROOT/'data')))
LEGRES=ROOT/'legacy'/'results'
OUT=Path(__file__).resolve().parent.parent
for name in ['results','trajectories','logs','figures']:(OUT/name).mkdir(exist_ok=True)
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'legacy'),str(ROOT/'third_party/TSB-AD')]
import numpy as np
import pandas as pd
from TSB_AD.evaluation.basic_metrics import basic_metricor,generate_curve
from driftgate.latents import windows_to_pointwise,windows_to_pointwise_causal_hold
CONFIGS=('static_knn','frozen_anchor','rolling_knn','memstream_beta','raw_static_knn','raw_rolling_knn')
RAW={p.name:p for p in Path(os.environ.get('ADRD_TSBAD_RAW',str(DATA/'raw'/'TSB-AD-U'))).rglob('*.csv')}
def load(stem):
    d=pd.read_csv(RAW[stem+'.csv']);return d.iloc[:,-2].to_numpy(float),d.iloc[:,-1].to_numpy(int)
def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def fast_vus(labels,score,sw,thre=250):
    """Same VUS-PR algebra; replace repeated threshold masks by weighted rank sums."""
    y=np.asarray(labels,int);score=np.asarray(score,float)
    if len(y)<2 or not y.any() or y.all():return float('nan')
    if not np.all(np.isfinite(score)):raise ValueError('nonfinite score')
    m=basic_metricor();seq=m.range_convers_new(y)
    order=np.argsort(score,kind='stable')[::-1];ss=score[order]
    thresholds=ss[np.linspace(0,len(score)-1,thre).astype(int)]
    count=np.searchsorted(-ss,-thresholds,side='right')
    orig_tp=np.r_[0,np.cumsum(y[order],dtype=float)][count]
    P=float(y.sum());aps=[]
    for w in range(int(sw)+1):
        ext=m.sequencing(y,seq,w)
        tp=np.r_[0,np.cumsum(ext[order],dtype=float)][count]
        pnew=P+(tp-orig_tp)/2
        L=m.new_sequence(ext,seq,w)
        maxima=np.array([score[a:b+1].max() for a,b in L])
        exist=np.mean(maxima[:,None]>=thresholds[None,:],axis=0)
        recall=np.minimum(tp/pnew,1)*exist
        precision=tp/count
        aps.append(float(np.dot(np.diff(np.r_[0,recall]),precision)))
    return float(np.mean(aps))
def events(labels):
    ids=np.flatnonzero(labels)
    if not len(ids):return []
    cut=np.flatnonzero(np.diff(ids)>1)
    return list(zip(ids[np.r_[0,cut+1]],ids[np.r_[cut,len(ids)-1]]))
def event_rows(stem,cfg,protocol,labels,point,threshold,start=0,end=None):
    end=len(labels) if end is None else end;rows=[]
    for j,(a,b) in enumerate(events(labels)):
        if a<start or b>=end:continue
        hit=np.flatnonzero(point[a:b+1]>threshold)
        delay=int(hit[0]) if len(hit) else -1
        rows.append(dict(file=stem,config=cfg,protocol=protocol,event_id=j,event_start=int(a),event_end=int(b),detected=delay>=0,delay=delay))
    normal=labels[start:end]==0
    fpr=float(np.mean(point[start:end][normal]>threshold)) if normal.any() else np.nan
    return rows,fpr,int(normal.sum())
def mappings(scores,starts,n,K):
    ix=np.arange(n);ja=np.searchsorted(starts+512,ix,side='right')-1;jc=np.searchsorted(starts,ix,side='right')-1
    a=windows_to_pointwise_causal_hold(scores,starts,n,32,512)
    cs=np.r_[0,np.cumsum(scores,dtype=float)]
    def avg(j):
        jj=np.clip(j,0,len(scores)-1);lo=np.maximum(0,jj-K+1)
        return (cs[jj+1]-cs[lo])/(jj-lo+1)
    b=avg(ja);b[ja<0]=scores[0]
    c=scores[np.clip(jc,0,len(scores)-1)]
    d=windows_to_pointwise(scores,starts,n,32,512)
    dk=avg(jc)
    return dict(A=a,B=b,C=c,D=d,D_K=dk)
