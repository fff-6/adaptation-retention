from common import *
import argparse,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from threadpoolctl import threadpool_limits
import m4_p0_audit2 as A

def raw_rep(x,st):
    w=x[st[:,None]+np.arange(512)].astype(float)
    return (w-w.mean(axis=1,keepdims=True))/(w.std(axis=1,keepdims=True)+1e-8)

def score_all(lat,raw,st,labels,causal=False):
    pooled=lat.mean(axis=1);first=int(np.flatnonzero(labels)[0]) if labels.any() else len(labels)
    ids=np.flatnonzero(st+512 <= (1024 if causal else first))
    begin=int(np.searchsorted(st+512,1024,side='right')) if causal else 0
    if causal and not len(ids):raise ValueError('no initialization window')
    init=pooled[ids][-32:] if len(ids) else pooled[:32]
    rm=raw[ids][-32:] if len(ids) else raw[:32]
    sc={}
    sc['static_knn']=A.latent_knn_score(pooled[begin:],init,k=5)
    sc['rolling_knn']=A.online_scores(pooled[begin:],init,'rolling')
    pre=np.array([A.knn(pooled[t],list(init)) for t in ids]) if len(ids) else np.array([1.])
    beta=float(np.median(pre)*2)
    sc['memstream_beta']=A.online_scores(pooled[begin:],init,'beta',beta)
    sc['raw_static_knn']=A.latent_knn_score(raw[begin:],rm,k=5)
    sc['raw_rolling_knn']=A.online_scores(raw[begin:],rm,'rolling')
    det=A.LOTDC(**A.S_BASE)
    if len(ids):
        det.memory=list(pooled[ids][-det.memory_size:])
        det.patch_memory=lat[ids].reshape(-1,lat.shape[-1])[-det.patch_cap:]
    sc['frozen_anchor']=det.run(lat[begin:])['anomaly_scores']
    actual=ids[-32:] if len(ids) else np.arange(min(32,len(st)))
    meta=dict(prefix_boundary=1024 if causal else first,initial_window_ids=actual.tolist(),initial_window_starts=st[actual].tolist(),initial_anomaly_overlapping_windows=int(sum(labels[j:j+512].any() for j in st[actual])),frozen_explicit_initial_window_ids=ids[-32:].tolist(),fallback=not bool(len(ids)),scored_start_index=begin,beta_threshold=beta,frozen_parameters=A.S_BASE,frozen_warmup_knn=det._baseline_knn,window=512,k=5,capacity=32)
    return sc,st[begin:],meta

def process(stem):
    with threadpool_limits(limits=1):
        path=OUT/'results'/f'series_{stem}.json'
        if path.exists():return json.loads(path.read_text(encoding='utf-8'))
        started=time.time();x,y=load(stem)
        with np.load(DATA/f'tsbadu_latents/{stem}.npz') as z:lat=z['lat'];st=z['starts'].astype(int)
        raw=raw_rep(x,st);n=len(y)
        ref=pd.read_csv(LEGRES/'r042_p0_audit2_per_series.csv').set_index('file')
        sw=int(ref.loc[stem,'meta__sw']);corrected=pd.read_csv(LEGRES/'section4_corrected/CORRECTED_PER_SERIES_RESULTS.csv').set_index('file')
        fullgrid=bool(np.array_equal(st,np.arange(0,n-512+1,32)))
        h=int(np.median(np.diff(st))) if len(st)>1 else 32;K=max(1,int(np.ceil(512/h)))
        sc,ss,meta=score_all(lat,raw,st,y)
        planfile=OUT/'results/recovery_thread_plan.csv'
        if planfile.exists():
            plan=pd.read_csv(planfile)
            for _,r in plan[plan.file.eq(stem)].iterrows():
                rep=raw if r.config.startswith('raw_') else lat.mean(axis=1)
                ids=np.flatnonzero(st+512<=meta['prefix_boundary']);init=rep[ids][-32:] if len(ids) else rep[:32]
                with threadpool_limits(limits=int(r.threads)):alternate=A.latent_knn_score(rep,init,k=5)
                delta=float(np.max(np.abs(alternate-sc[r.config])))
                assert delta<1e-12,(stem,delta)
                sc[r.config]=alternate
                meta.setdefault('historical_numerical_reproduction',[]).append(dict(config=r.config,BLAS_threads=int(r.threads),max_window_score_change=delta,reason='recover archived rank ordering at floating-point ties; all maps use this same trajectory'))
        scores_file=OUT/'trajectories'/f'{stem}_benchmark.npz'
        np.savez_compressed(scores_file,labels=y.astype('uint8'),starts=st,ends=st+511,availability=st+512,**sc)
        dump(OUT/'trajectories'/f'{stem}_benchmark.json',dict(file=stem,n_points=n,raw_path=str(RAW[stem+'.csv']),period=sw,known_horizon_schedule=True,**meta))
        rows=[];eventdata=[];fprs=[];verify=[]
        # Full convention must reproduce before proceeding to any new protocol.
        benchmark_maps={}
        for cfg in CONFIGS:
            maps=mappings(sc[cfg],st,n,K);benchmark_maps[cfg]=maps
            for m,col in [('A','causal'),('D','symmetric')]:
                value=fast_vus(y,maps[m],sw);expected=float(corrected.loc[stem,f'c_{cfg}__{col}'])
                delta=value-expected;verify.append(dict(config=cfg,mapping=m,recovered=value,reference=expected,difference=delta))
                if abs(delta)>1e-6 and not (planfile.exists() and len(plan[(plan.file==stem)&(plan.config==cfg)&(plan.adjudicated_tolerance>=abs(delta))])):
                    dump(OUT/'logs'/f'discrepancy_{stem}.json',dict(file=stem,checks=verify,metadata=meta))
                    raise ValueError(f'benchmark mismatch {stem}/{cfg}/{m}: {value} vs {expected}')
                rows.append(dict(file=stem,config=cfg,protocol='benchmark_full',mapping=m,vus=value,n_points=n,start=0,end=n))
            threshold=float(np.quantile(maps['A'][:1024],.95));ev,fpr,nnormal=event_rows(stem,cfg,'benchmark_full',y,maps['A'],threshold)
            eventdata.extend(ev);fprs.append(dict(file=stem,config=cfg,protocol='benchmark_full',fpr=fpr,n_normal=nnormal,threshold=threshold))
        # Full-score maps no longer needed individually after this series is processed.
        start=int(st[min(K-1,len(st)-1)]+512);end=int(min(n,st[-1]+512))
        for cfg,maps in benchmark_maps.items():
            for m in ['A','B','C','D','D_K']:
                v=fast_vus(y[start:end],maps[m][start:end],sw) if end>start else np.nan
                rows.append(dict(file=stem,config=cfg,protocol='benchmark_matched',mapping=m,vus=v,n_points=max(0,end-start),start=start,end=end))
        ja=np.searchsorted(st+512,np.arange(n),side='right')-1
        jc=np.searchsorted(st,np.arange(n),side='right')-1
        overlap=np.searchsorted(st,np.arange(n),side='right')-np.searchsorted(st+512,np.arange(n),side='right')
        support=dict(K=K,median_stride=h,start=start,end=end,min_overlap=int(overlap[start:end].min()) if end>start else 0,max_overlap=int(overlap[start:end].max()) if end>start else 0,gap_fraction=float(np.mean(overlap[start:end]==0)) if end>start else np.nan)
        np.savez_compressed(OUT/'trajectories'/f'{stem}_mapping_support.npz',indices=np.arange(start,end),retrospective_count=overlap[start:end],causal_count=np.minimum(np.maximum(ja[start:end]+1,0),K),forward_latest_age=np.arange(start,end)-(st[np.clip(ja[start:end],0,len(st)-1)]+512),retrospective_latest_age=np.arange(start,end)-(st[np.clip(jc[start:end],0,len(st)-1)]+512))
        # Causal-state protocol eligibility is entirely technical and label-independent.
        begin=int(np.searchsorted(st+512,1024,side='right'));cal=(st[begin:]+512<2048)
        eligible=int(cal.sum())>=16 and end-2048>=512
        eligibility=dict(file=stem,n_points=n,n_windows=len(st),fixed_stride32_complete=fullgrid,calibration_windows=int(cal.sum()),eligible=eligible,reason='eligible' if eligible else 'fewer_than_16_calibration_windows_or_512_evaluation_points')
        if eligible:
            cc,cs,cm=score_all(lat,raw,st,y,causal=True)
            np.savez_compressed(OUT/'trajectories'/f'{stem}_causal.npz',labels=y.astype('uint8'),starts=cs,ends=cs+511,availability=cs+512,**cc)
            dump(OUT/'trajectories'/f'{stem}_causal.json',dict(file=stem,initialization_labels_used=False,calibration_end=2048,evaluation_start=2048,**cm))
            start=max(2048,int(cs[min(K-1,len(cs)-1)]+512));end=min(n,int(cs[-1]+512))
            cal=(cs+512>=1024)&(cs+512<2048)
            for cfg in CONFIGS:
                maps=mappings(cc[cfg],cs,n,K);thr=float(np.quantile(cc[cfg][cal],.95))
                for m in ['A','B','C','D','D_K']:
                    rows.append(dict(file=stem,config=cfg,protocol='causal_state',mapping=m,vus=fast_vus(y[start:end],maps[m][start:end],sw),n_points=end-start,start=start,end=end))
                ev,fpr,nnormal=event_rows(stem,cfg,'causal_state',y,maps['A'],thr,start,end)
                eventdata.extend(ev);fprs.append(dict(file=stem,config=cfg,protocol='causal_state',fpr=fpr,n_normal=nnormal,threshold=thr))
        result=dict(file=stem,rows=rows,events=eventdata,fprs=fprs,verification=verify,eligibility=eligibility,mapping_support=support,seconds=time.time()-started)
        dump(path,result)
        return result

def validate_metric():
    rng=np.random.default_rng(20261222);rows=[]
    for n,sw in [(128,3),(512,8),(1300,16)]:
        y=np.zeros(n,int);y[n//5:n//4]=1;y[n//2:n//2+9]=1;y[-20:]=1
        for kind in ['random','ties','constant','inverted']:
            sc=rng.random(n) if kind=='random' else (rng.integers(0,5,n).astype(float) if kind=='ties' else (np.ones(n) if kind=='constant' else -y.astype(float)))
            t=time.time();old=generate_curve(y,sc,sw,'opt',250)[-1];new=fast_vus(y,sc,sw)
            rows.append(dict(n=n,period=sw,kind=kind,official=old,optimized=new,error=new-old,seconds=time.time()-t));assert abs(new-old)<1e-10,(old,new)
    pd.DataFrame(rows).to_csv(OUT/'results/metric_equivalence.csv',index=False)
    print('Metric equivalence validated',len(rows),'cases',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6);ap.add_argument('--limit',type=int);ap.add_argument('--metric-test',action='store_true');args=ap.parse_args()
    if args.metric_test:validate_metric();return
    assert (OUT/'results/metric_equivalence.csv').exists(),'validate metric first'
    stems=sorted(p.stem for p in ROOT.joinpath('data/tsbadu_latents').glob('*.npz'))
    if args.limit:stems=stems[:args.limit]
    dump(OUT/'logs/run_configuration.json',dict(workers=args.workers,n_series=len(stems),cpu_count=os.cpu_count(),protocol_file='PROTOCOL.md',metric='exact_rank_sum_VUS_250_thresholds',manuscript_modified=False))
    done=0;errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(process,s):s for s in stems}
        for fu in as_completed(futures):
            s=futures[fu]
            try:
                result=fu.result();done+=1
                print(f'{done}/{len(stems)} {s} {result["seconds"]:.1f}s eligible={result["eligibility"]["eligible"]}',flush=True)
            except Exception as exc:
                errors.append(dict(file=s,error=repr(exc)));print('ERROR',s,traceback.format_exc(),flush=True)
                dump(OUT/'logs/errors.json',errors)
    print('COMPLETED',done,'ERRORS',len(errors),flush=True)
if __name__=='__main__':main()
