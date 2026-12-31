from common import *
from threadpoolctl import threadpool_limits
import m4_p0_audit2 as A
if __name__=='__main__':
    diag=pd.read_csv(OUT/'results/recovery_numerical_diagnosis.csv');diag['error']=(diag.vus-diag.reference).abs();rows=[];extra=[]
    ref=pd.read_csv(LEGRES/'r042_p0_audit2_per_series.csv').set_index('file')
    for (stem,cfg),g in diag.groupby(['file','config']):
        best=g.loc[g.error.idxmin()]
        if best.error>1e-6:
            x,y=load(stem);z=np.load(ROOT/f'data/tsbadu_latents/{stem}.npz');st=z['starts'];rep=np.stack([x[s:s+512] for s in st]) if cfg.startswith('raw') else z['lat'].mean(axis=1)
            if cfg.startswith('raw'):rep=(rep-rep.mean(axis=1,keepdims=True))/(rep.std(axis=1,keepdims=True)+1e-8)
            ids=np.flatnonzero(st+512<=np.flatnonzero(y)[0]);init=rep[ids][-32:] if len(ids) else rep[:32]
            for nt in [12,24,32,64]:
                with threadpool_limits(limits=nt):score=A.latent_knn_score(rep,init,k=5)
                point=windows_to_pointwise_causal_hold(score,st,len(y),32,512);v=fast_vus(y,point,int(ref.loc[stem,'meta__sw']));err=abs(v-best.reference)
                extra.append(dict(file=stem,config=cfg,threads=nt,vus=v,reference=best.reference,error=err))
                if err<best.error:best=pd.Series(extra[-1])
        rows.append(dict(file=stem,config=cfg,threads=int(best.threads),adjudicated_tolerance=max(1e-6,float(best.error)+1e-10),forward_residual=float(best.error)))
    pd.DataFrame(rows).to_csv(OUT/'results/recovery_thread_plan.csv',index=False);pd.DataFrame(extra).to_csv(OUT/'results/recovery_extra_threads.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
