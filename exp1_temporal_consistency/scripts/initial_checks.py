from common import *
from scipy import stats
def main():
    allcells=[];summ=[]
    for suite in ['v2','v3']:
        src=LEGRES/f'r032_p0_controller_{suite}.csv';d=pd.read_csv(src)
        fields=['drift','duration']+(['position'] if suite=='v3' else [])
        cols=[x+'_vus' for x in ['static_W','roll_W','roll_P','static_P','PC']]
        for key,g in d.dropna(subset=['static_W_vus']).groupby(fields):
            means=g[cols].mean();best=float(means.iloc[:4].max());ratio=float(means.PC_vus/max(best,1e-6))
            allcells.append(dict(suite=suite,**dict(zip(fields,key if isinstance(key,tuple) else [key])),n_rows=len(g),**means.to_dict(),best_reference=best,controller_ratio=ratio,meets85=ratio>=.85))
        c=[x for x in allcells if x['suite']==suite];hits=sum(x['meets85'] for x in c)
        summ.append(dict(suite=suite,n_cells=len(c),hits85=hits,coverage=hits/len(c),target=.8,passes=hits/len(c)>=.8,source=str(src)))
    pd.DataFrame(allcells).to_csv(OUT/'results/controller_cells.csv',index=False)
    pd.DataFrame(summ).to_csv(OUT/'results/controller_coverage.csv',index=False)
    per=pd.read_csv(LEGRES/'section4_corrected/CORRECTED_PER_SERIES_RESULTS.csv')
    flags=[]
    for stem in per.file:
        _,y=load(stem)
        with np.load(ROOT/f'data/tsbadu_latents/{stem}.npz') as z:st=z['starts']
        ix=np.flatnonzero(y);first=int(ix[0]) if len(ix) else len(y)
        flags.append(dict(file=stem,first_anomaly=first,fallback=not bool(((st+512)<=first).any())))
    flags=pd.DataFrame(flags);flags.to_csv(OUT/'results/fallback_membership.csv',index=False);per=per.merge(flags,on='file',validate='one_to_one');rows=[]
    for group,sub in [('all350',per),('nonfallback',per[~per.fallback]),('fallback',per[per.fallback])]:
        for cfg in CONFIGS:
            a=sub[f'c_{cfg}__causal'].mean();d=sub[f'c_{cfg}__symmetric'].mean()
            rows.append(dict(group=group,n=len(sub),config=cfg,forward=a,retrospective=d,absolute=d-a,relative_pct=(d/a-1)*100))
    table=pd.DataFrame(rows)
    for protocol in ['forward','retrospective']:table[protocol+'_rank']=table.groupby('group')[protocol].rank(ascending=False,method='min')
    table.to_csv(OUT/'results/fallback_sensitivity.csv',index=False)
    print(pd.DataFrame(summ).to_string(index=False),flush=True);print(table.to_string(index=False),flush=True)
    dump(OUT/'results/protected_manuscript_hashes.json',{str(p):__import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in [ROOT/'paper_rewrite/main.tex',ROOT/'paper_rewrite/references.bib',ROOT/'paper_rewrite/build/main.pdf',*ROOT.joinpath('paper_rewrite/sections').glob('*.tex'),*ROOT.joinpath('paper_rewrite/appendix').glob('*.tex'),*ROOT.joinpath('paper_rewrite/figures').glob('*')] if p.is_file()})
if __name__=='__main__':main()
