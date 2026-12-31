from common import *
from threadpoolctl import threadpool_limits,threadpool_info
import m4_p0_audit2 as A
import argparse

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--all',action='store_true');args=ap.parse_args()
    errors=json.loads((OUT/'logs/errors.json').read_text());rows=[]
    corrected=pd.read_csv(LEGRES/'section4_corrected/CORRECTED_PER_SERIES_RESULTS.csv').set_index('file')
    ref=pd.read_csv(LEGRES/'r042_p0_audit2_per_series.csv').set_index('file')
    for e in errors:
        stem=e['file']
        if 'mismatch' not in e['error']:continue
        if not args.all and not stem.startswith('531_'):continue
        x,y=load(stem);z=np.load(ROOT/f'data/tsbadu_latents/{stem}.npz');lat=z['lat'];st=z['starts'];sw=int(ref.loc[stem,'meta__sw'])
        ids=np.flatnonzero(st+512<=np.flatnonzero(y)[0]);cfg='raw_static_knn' if '/raw_' in e['error'] else 'static_knn'
        rep=np.stack([x[s:s+512] for s in st]).astype(float) if cfg.startswith('raw') else lat.mean(axis=1)
        if cfg.startswith('raw'):rep=(rep-rep.mean(axis=1,keepdims=True))/(rep.std(axis=1,keepdims=True)+1e-8)
        init=rep[ids][-32:] if len(ids) else rep[:32]
        oldscore=None
        for threads in [1,2,4,8,16]:
            with threadpool_limits(limits=threads):score=A.latent_knn_score(rep,init,k=5)
            if oldscore is None:oldscore=score
            point=windows_to_pointwise_causal_hold(score,st,len(y),32,512)
            v=fast_vus(y,point,sw);official=generate_curve(y,point,sw,'opt',250)[-1] if threads==1 and stem.startswith('531_') else np.nan
            row=dict(file=stem,config=cfg,threads=threads,vus=v,reference=float(corrected.loc[stem,f'c_{cfg}__causal']),official=official,max_score_difference=float(np.max(np.abs(score-oldscore))),score_min=float(score.min()),score_max=float(score.max()),nearzero=int(np.sum(np.abs(score)<1e-6)),n_scores=len(score))
            rows.append(row);print(row,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'results/recovery_numerical_diagnosis.csv',index=False)
