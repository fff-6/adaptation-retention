"""Aggregate immutable trajectories; paired inference uses shared series draws."""
from common import *
from scipy.stats import wilcoxon
import hashlib
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)

def holm(p):
    p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def wp(d):
    return float(wilcoxon(d,zero_method='wilcox').pvalue) if np.any(d!=0) else 1.

def restore_events():
    old=pd.read_csv(LEGRES/'section4_supplementary/EVENT_DETECTION_PER_EVENT.csv')
    corrected={r['file']:r for r in map(json.loads,(LEGRES/'section4_corrected/corrected_results.jsonl').read_text().splitlines())}
    rows=[];changed=0
    for (f,c),g in old.groupby(['file','config'],sort=False):
        g=g.sort_values('event_id').copy();key=c+'__causal__per_event';ds=corrected[f].get(key)
        if ds is not None:
            assert len(ds)==len(g),(f,c,len(ds),len(g));before=g.delay_points.fillna(-1).to_numpy()
            g['delay_points']=np.array(ds);g['detected']=np.array(ds)>=0;changed+=int(np.sum(before!=np.array(ds)))
        rows.append(g)
    out=pd.concat(rows,ignore_index=True);out['delay']=out.delay_points.fillna(-1).astype(int);out['protocol']='benchmark_restored'
    out.to_csv(OUT/'results/benchmark_events_restored.csv',index=False)
    dump(OUT/'results/event_restoration.json',dict(rows=len(out),n_events=out[['file','event_id']].drop_duplicates().shape[0],changed_outcomes_or_delays=changed,source_files=['EVENT_DETECTION_PER_EVENT.csv','corrected_results.jsonl']))
    return out

def summarize():
    files=sorted(OUT.joinpath('results').glob('series_*.json'));data=[json.loads(p.read_text(encoding='utf-8')) for p in files]
    assert len(data)==350,f'Only {len(data)}/350 complete; do not present as full350'
    per=pd.DataFrame([r for d in data for r in d['rows']]);ev=pd.DataFrame([r for d in data for r in d['events']]);fpr=pd.DataFrame([r for d in data for r in d['fprs']]);elig=pd.DataFrame([d['eligibility'] for d in data])
    ver=pd.DataFrame([dict(file=d['file'],**r) for d in data for r in d['verification']]);sup=pd.DataFrame([dict(file=d['file'],**d['mapping_support']) for d in data])
    per.to_csv(OUT/'results/per_series_mapping.csv',index=False);ev.to_csv(OUT/'results/new_per_event.csv',index=False);fpr.to_csv(OUT/'results/normal_fpr_per_series.csv',index=False);elig.to_csv(OUT/'results/causal_eligibility.csv',index=False);ver.to_csv(OUT/'results/benchmark_verification.csv',index=False);sup.to_csv(OUT/'results/mapping_support_per_series.csv',index=False)
    elig['source']=elig.file.str.split('_').str[1]
    coverage=[]
    for name,g in [('all350',elig),('causal_state',elig[elig.eligible]),('fixed_stride_cached',elig[elig.fixed_stride32_complete]),('fixed_stride_causal',elig[elig.fixed_stride32_complete&elig.eligible])]:
        for src,n in g.source.value_counts().items():coverage.append(dict(subset=name,source=src,n=int(n),subset_total=len(g)))
    pd.DataFrame(coverage).to_csv(OUT/'results/subset_source_coverage.csv',index=False)
    fixed=set(elig.loc[elig.fixed_stride32_complete&elig.eligible,'file']);q=per[(per.protocol=='causal_state')&per.file.isin(fixed)].copy();q.protocol='fixed_stride_causal';per=pd.concat([per,q],ignore_index=True)
    q=ev[(ev.protocol=='causal_state')&ev.file.isin(fixed)].copy();q.protocol='fixed_stride_causal';ev=pd.concat([ev,q],ignore_index=True)
    q=fpr[(fpr.protocol=='causal_state')&fpr.file.isin(fixed)].copy();q.protocol='fixed_stride_causal';fpr=pd.concat([fpr,q],ignore_index=True)
    per.to_csv(OUT/'results/per_series_mapping_all_protocols.csv',index=False)
    ev.to_csv(OUT/'results/new_per_event_all_protocols.csv',index=False)
    fpr.to_csv(OUT/'results/normal_fpr_all_protocols.csv',index=False)
    means=[];contrasts=[];detector=[];paired=[];exclusions=[];ranks=[]
    reused=pd.read_csv(ROOT/'results'/'shared'/'temporal_paired_inference.csv').set_index('detector')
    for protocol,g in per.groupby('protocol',sort=False):
        wide=g.pivot(index='file',columns=['mapping','config'],values='vus').sort_index();mask=wide.notna().all(axis=1);bad=wide.index[~mask]
        exclusions.extend(dict(protocol=protocol,file=f,reason='VUS undefined: no positive/negative class or no interval') for f in bad)
        wide=wide[mask];n=len(wide);rng=np.random.default_rng(20261222);ix=rng.integers(0,n,(20000,n))
        maps=list(g.mapping.unique());arrays={m:wide[m][list(CONFIGS)].to_numpy() for m in maps}
        boots={m:np.stack([a[ix,j].mean(axis=1) for j in range(6)],axis=1) for m,a in arrays.items()}
        for m,a in arrays.items():
            mu=a.mean(axis=0);lo,hi=np.quantile(boots[m],[.025,.975],axis=0);rank=pd.Series(mu).rank(ascending=False,method='min').to_numpy()
            winners=boots[m]==boots[m].max(axis=1,keepdims=True);freq=(winners/winners.sum(axis=1,keepdims=True)).mean(axis=0)
            for j,c in enumerate(CONFIGS):
                means.append(dict(protocol=protocol,mapping=m,config=c,n=n,mean=mu[j],ci95_low=lo[j],ci95_high=hi[j],rank=rank[j],bootstrap_first_frequency=freq[j]))
                ranks.append(dict(protocol=protocol,mapping=m,config=c,n=n,bootstrap_first_frequency=freq[j]))
            tests=[]
            for j in [2,3]:
                delta=a[:,j]-a[:,0];dist=boots[m][:,j]-boots[m][:,0];l,h=np.quantile(dist,[.025,.975]);p=wp(delta)
                sd=delta.std(ddof=1);tests.append(dict(protocol=protocol,mapping=m,contrast=CONFIGS[j]+' minus static_knn',n=n,mean_difference=delta.mean(),ci95_low=l,ci95_high=h,paired_dz=delta.mean()/sd if sd else np.nan,wilcoxon_p=p))
            hp=holm([r['wilcoxon_p'] for r in tests])
            for r,p in zip(tests,hp):r['holm_p']=p;detector.append(r)
        for hi,low in [('B','A'),('C','A'),('D','B'),('D','A'),('D','C'),('D_K','B'),('D_K','D')]:
            if hi not in arrays or low not in arrays:continue
            tests=[]
            for j,c in enumerate(CONFIGS):
                a=arrays[low][:,j];b=arrays[hi][:,j];delta=b-a;dist=boots[hi][:,j]-boots[low][:,j];l,h=np.quantile(dist,[.025,.975]);rel=(boots[hi][:,j]/boots[low][:,j]-1)*100;rl,rh=np.quantile(rel,[.025,.975]);p=wp(delta);cisource='new shared-index paired bootstrap'
                if protocol=='benchmark_full' and (hi,low)==('D','A'):
                    old=reused.loc[c];assert abs(old.mean_paired_retro_minus_forward-delta.mean())<1e-6
                    l,h=old.bootstrap_95_ci_low,old.bootstrap_95_ci_high;cisource='reused temporal_paired_inference.csv absolute CI; relative CI new'
                tests.append(dict(protocol=protocol,contrast=hi+' minus '+low,config=c,n=n,baseline=a.mean(),comparison=b.mean(),absolute_difference=delta.mean(),relative_pct=(b.mean()/a.mean()-1)*100,ci95_low=l,ci95_high=h,relative_ci95_low=rl,relative_ci95_high=rh,wilcoxon_p=p,CI_source=cisource))
                paired.extend(dict(protocol=protocol,contrast=hi+' minus '+low,file=f,config=c,difference=float(d)) for f,d in zip(wide.index,delta))
            hp=holm([r['wilcoxon_p'] for r in tests])
            for r,p in zip(tests,hp):r['holm_p']=p;contrasts.append(r)
    for name,obj in [('mapping_macro_summary',means),('mapping_paired_inference',contrasts),('detector_paired_inference',detector),('per_series_paired_differences',paired),('metric_exclusions',exclusions),('bootstrap_rank_frequency',ranks)]:pd.DataFrame(obj).to_csv(OUT/f'results/{name}.csv',index=False)
    restored=restore_events();key=['file','config','event_id'];chk=ev[ev.protocol.eq('benchmark_full')].merge(restored[key+['delay']],on=key,suffixes=('_recovered','_restored'),validate='one_to_one')
    chk['agrees']=chk.delay_recovered==chk.delay_restored;chk.to_csv(OUT/'results/recovered_vs_restored_event_check.csv',index=False)
    all_ev=pd.concat([ev,restored[['file','config','protocol','event_id','event_start','event_end','detected','delay']]],ignore_index=True)
    eventsummary=[];budgets=[]
    for (p,c),g in all_ev.groupby(['protocol','config']):
        by=g.groupby('file');miss=(g.delay<0);frac=by.delay.apply(lambda a:np.mean(a<0))
        fg=fpr[(fpr.protocol==p)&(fpr.config==c)];valid=fg[np.isfinite(fg.fpr)]
        microfpr=np.average(valid.fpr,weights=valid.n_normal) if len(valid) else np.nan
        eventsummary.append(dict(protocol=p,config=c,n_series_with_events=g.file.nunique(),n_events=len(g),misses=int(miss.sum()),micro_missed_fraction=miss.mean(),macro_missed_fraction=frac.mean(),normal_fpr_micro=microfpr,normal_fpr_macro=valid.fpr.mean() if len(valid) else np.nan,n_normal=int(valid.n_normal.sum()),n_series_fpr=len(valid)))
        for b in [0,32,128,512]:
            good=(g.delay>=0)&(g.delay<=b);macro=g.assign(good=good).groupby('file').good.mean().mean()
            budgets.append(dict(protocol=p,config=c,budget_points=b,n_events=len(g),n_detected_in_budget=int(good.sum()),micro_detection_rate=good.mean(),macro_detection_rate=macro))
    pd.DataFrame(eventsummary).to_csv(OUT/'results/event_fpr_summary.csv',index=False);pd.DataFrame(budgets).to_csv(OUT/'results/event_detection_budgets.csv',index=False)
    boundaries=[]
    for d in data:
        y=np.load(OUT/'trajectories'/f'{d["file"]}_benchmark.npz')['labels'];segments=events(y)
        r=next((r for r in d['rows'] if r['protocol']=='causal_state'),None)
        if r:
            s,e=r['start'],r['end'];boundaries.append(dict(file=d['file'],start=s,end=e,all_events=len(segments),included=sum(a>=s and b<e for a,b in segments),excluded_onset_before_start=sum(a<s for a,b in segments),crossing_start=sum(a<s<=b for a,b in segments),excluded_end_after_or_at_boundary=sum(a>=s and b>=e for a,b in segments)))
    pd.DataFrame(boundaries).to_csv(OUT/'results/event_boundary_exclusions.csv',index=False)
    protected=json.loads((OUT/'results/protected_manuscript_hashes.json').read_text(encoding='utf-8'));changes=[]
    for p,h in protected.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:changes.append(p)
    dump(OUT/'results/final_integrity.json',dict(n_completed=len(data),verified_cells=len(ver),max_absolute_vus_difference=ver.difference.abs().max(),event_checks=len(chk),event_agreement_rate=chk.agrees.mean(),causal_eligible=int(elig.eligible.sum()),causal_excluded=int((~elig.eligible).sum()),fixed_stride_complete=int(elig.fixed_stride32_complete.sum()),fixed_stride_causal=len(fixed),manuscript_changes=changes,protected_files=len(protected)))
    print((OUT/'results/final_integrity.json').read_text(),flush=True)
    print(pd.DataFrame(means).to_string(index=False),flush=True)

if __name__=='__main__':summarize()
