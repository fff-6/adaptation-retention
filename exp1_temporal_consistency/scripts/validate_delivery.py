"""Independent checks of saved results and report links, without rerunning detectors."""
from common import *
import re,hashlib
def main():
    checks={}
    v=pd.read_csv(OUT/'results/benchmark_verification.csv');assert len(v)==4200 and v.file.nunique()==350 and v.difference.abs().max()<1e-6;checks['4200_benchmark_cells_within_1e6']=True
    es=pd.read_csv(OUT/'results/recovered_vs_restored_event_check.csv');assert len(es)==97848 and es.agrees.all();checks['97848_event_records_exact']=True
    b=pd.read_csv(OUT/'results/event_detection_budgets.csv');e=pd.read_csv(OUT/'results/event_fpr_summary.csv')
    for (p,c),g in b.groupby(['protocol','config']):
        g=g.sort_values('budget_points');assert np.all(np.diff(g.micro_detection_rate)>=0)
        q=e[(e.protocol==p)&(e.config==c)].iloc[0];assert g.n_events.eq(q.n_events).all() and g.micro_detection_rate.max()<=1-q.micro_missed_fraction+1e-12
    checks['event_budgets_include_all_events_and_are_monotonic']=True
    t=pd.read_csv(OUT/'results/threshold_only_per_seed.csv');assert len(t)==20 and t.state_identical.all() and t.score_identical.all() and t.trajectory_sha256_A.eq(t.trajectory_sha256_B).all()
    for f in t.file:
        with np.load(OUT/'trajectories'/f'{f}_threshold_only.npz') as z:
            assert np.array_equal(z['calibration_query_ids'],np.arange(16))
            tail=z['tail_ids'];r=t[t.file==f].iloc[0]
            assert np.mean(z['scores'][tail]>z['threshold16'])==r.tail_recall16
            assert abs(np.mean(z['scores'][tail]>z['threshold8'])-r.tail_recall8)<1e-15
            pre=z['memory_ids_pre'];post=z['memory_ids_post']
            for i in range(16,len(pre)):assert np.array_equal(post[i],np.r_[pre[i,1:],i])
    checks['20_threshold_only_shared_trajectory_and_FIFO_states']=True
    fpr=pd.read_csv(OUT/'results/normal_fpr_per_series.csv');n=0
    for p in (OUT/'trajectories').glob('*_causal.npz'):
        stem=p.stem[:-7]
        with np.load(p) as z:
            av=z['availability'];assert (av>1024).all();cal=(av<2048);assert cal.sum()>=16
            for cfg in CONFIGS:
                expected=float(np.quantile(z[cfg][cal],.95));record=fpr[(fpr.file==stem)&(fpr.config==cfg)&(fpr.protocol=='causal_state')].iloc[0]
                assert abs(expected-record.threshold)<1e-12
        n+=1
    assert n==200;checks['200_causal_thresholds_use_only_pre_evaluation_scores']=True
    f=pd.read_csv(OUT/'results/figure2_faithful_replay.csv');assert len(f)==10 and f.seed.nunique()==5 and f.max_archived_score_error.max()<1e-6;checks['Figure2_both_arms_all5seeds_match_archive']=True
    old=json.loads((OUT/'results/protected_manuscript_hashes.json').read_text(encoding='utf-8'));assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in old.items());checks['19_protected_manuscript_files_unchanged']=True
    links=0
    for p in OUT.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            if target.startswith(('http','#')):continue
            assert (p.parent/target).exists(),(p.name,target);links+=1
    checks['local_report_links_exist']=links
    checks['git_diff']='Workspace has no git repository; compare original protected-file SHA256 snapshot instead'
    dump(OUT/'results/delivery_checks.json',checks);print(json.dumps(checks,indent=2),flush=True)
if __name__=='__main__':main()
