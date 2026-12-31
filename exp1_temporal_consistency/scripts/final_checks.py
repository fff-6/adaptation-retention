from common import *
import hashlib

def main():
    per=pd.read_csv(OUT/'results/per_series_mapping.csv');elig=pd.read_csv(OUT/'results/causal_eligibility.csv');ex=[];tech=[];init=[]
    for f in elig.file:
        with np.load(OUT/'trajectories'/f'{f}_benchmark.npz') as z:y=z['labels'];st=z['starts']
        ninit=int(np.sum(st+512<=1024));cal=int(np.sum((st+512>1024)&(st+512<2048)));end=min(len(y),int(st[-1]+512));reasons=[]
        if ninit<1:reasons.append('no initialization window')
        if cal<16:reasons.append('fewer than16 calibration windows')
        if end-2048<512:reasons.append('fewer than512 evaluation points')
        tech.append(dict(file=f,initial_windows=ninit,calibration_windows=cal,evaluation_points=max(0,end-2048),eligible=not bool(reasons),exclusion_reasons='; '.join(reasons)))
        for p,g in per[per.file.eq(f)].groupby('protocol'):
            r=g.iloc[0];s,e=int(r.start),int(r.end);lab=y[s:e];pos=int(lab.sum());neg=len(lab)-pos
            if not np.isfinite(g.vus).all():ex.append(dict(protocol=p,file=f,start=s,end=e,n_points=len(lab),n_positive=pos,n_negative=neg,reason='empty interval' if not len(lab) else ('no anomalies in evaluated interval' if not pos else 'all points anomalous; official metric has no defined sequence')))
        if (OUT/'trajectories'/f'{f}_causal.json').exists():
            m=json.loads((OUT/'trajectories'/f'{f}_causal.json').read_text(encoding='utf-8'));init.append(dict(file=f,initial_windows=len(m['initial_window_ids']),initial_anomaly_overlapping_windows=m['initial_anomaly_overlapping_windows'],initialization_labels_used=m['initialization_labels_used'],last_initial_availability=max(m['initial_window_starts'])+512))
    pd.DataFrame(tech).to_csv(OUT/'results/eligibility_diagnostics.csv',index=False);pd.DataFrame(ex).to_csv(OUT/'results/metric_exclusions_detailed.csv',index=False);pd.DataFrame(init).to_csv(OUT/'results/causal_initialization_diagnostics.csv',index=False)
    assert set(elig.loc[elig.eligible,'file'])==set(r['file'] for r in tech if r['eligible'])
    assert all(not r['initialization_labels_used'] and r['last_initial_availability']<=1024 for r in init)
    scorechecks=[]
    for p in sorted((OUT/'trajectories').glob('*_benchmark.npz')):
        with np.load(p) as z:
            lengths=[len(z[c]) for c in CONFIGS];assert len(set(lengths+[len(z['starts'])]))==1
            assert np.array_equal(z['availability'],z['starts']+512)
            scorechecks.append(dict(file=p.stem[:-10],n_windows=len(z['starts']),six_scores_finite=all(np.isfinite(z[c]).all() for c in CONFIGS)))
    pd.DataFrame(scorechecks).to_csv(OUT/'results/trajectory_integrity.csv',index=False)
    histories=[]
    for p in sorted((LEGRES).glob('r032*.csv')):
        d=pd.read_csv(p);histories.append(dict(file=str(p.relative_to(ROOT)),n_rows=len(d),n_streams=int(d.file.nunique()) if 'file' in d else None,columns=list(d.columns),parameter_sets=d[[c for c in ['h0','alpha'] if c in d]].drop_duplicates().to_dict('records') if any(c in d for c in ['h0','alpha']) else 'default or source-specific',note='R032b completion-switch and row-level grid summaries must not replace original cell-mean coverage' if 'r032b' in p.name else 'historical variant; preserve separate sample and policy definitions'))
    dump(OUT/'results/controller_history.json',histories)
    print('Technical and trajectory checks passed; label-based metric exclusions:',len(ex),flush=True)

if __name__=='__main__':main()
