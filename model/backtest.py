import sys, json, itertools
sys.path.insert(0, '/cursor/stores/store-32caf9da-4f9f-443b-8ee5-990ebcbe7855/data-scientist/model')
import numpy as np, pandas as pd
from dc_model import *
import os; D=os.environ.get('FD_DIR','/workspace/fd/')
seasons=['2223','2324','2425','2526','2627']
allm=pd.concat([load_fd_csv(f'{D}E0_{s}.csv',s) for s in seasons]).sort_values('Date').reset_index(drop=True)
train_pool=allm[allm.season!='2223']   # model trained on 2023-24 onward
prev={'2324':'2223','2425':'2324','2526':'2425','2627':'2526'}

def priors_for(season):
    pairs=[(s,prev[s]) for s in prev if s<season]
    pa,pdn,nt=estimate_promoted_prior(allm,pairs)
    return {t:(pa,pdn) for t in promoted_teams(allm,season,prev[season])},(pa,pdn,nt)

def run(window, xi, lam, alpha):
    P=[];R=[];Mk=[]
    season=window.season.iloc[0]; pri,_=priors_for(season)
    for dt,grp in window.groupby(window.Date.dt.to_period('W-THU')):
        ref=grp.Date.min()
        m=DixonColes(xi,lam,alpha,pri).fit(train_pool,ref)
        for _,r in grp.iterrows():
            mk=markets(m.score_matrix(r.HomeTeam,r.AwayTeam)[0])
            P.append([mk['p_home'],mk['p_draw'],mk['p_away']]);R.append(r.FTR)
            o=np.array([r.AvgCH,r.AvgCD,r.AvgCA]);Mk.append((1/o)/(1/o).sum())
    return np.array(P),np.array(R),np.array(Mk)

if __name__=='__main__':
    out={}
    val=allm[allm.season=='2526'].tail(100)
    grid=[]
    for xi,lam in itertools.product([0.001,0.002,0.003,0.005,0.0075,0.01],[0.3,1,3,10]):
        P,R,_=run(val,xi,lam,1.0); ll,br=logloss_brier(P,R); grid.append((xi,lam,ll,br)); print('val',xi,lam,round(ll,4),round(br,4),flush=True)
    best=min(grid,key=lambda g:g[2]); print('best',best)
    out['validation']={'window':'last 100 matches of 2025-26 PL','grid':grid,'best':{'xi':best[0],'lam':best[1]}}
    hold=allm[allm.season=='2627'].tail(100)
    pre=train_pool[train_pool.Date<hold.Date.min()]
    base=np.array([(pre.FTR==k).mean() for k in 'HDA'])
    res={}
    for a in [1.0,0.5]:
        P,R,Mk=run(hold,best[0],best[1],a); res[f'model_alpha{a}']=logloss_brier(P,R)
    res['baseline_base_rate']=logloss_brier(np.tile(base,(len(R),1)),R)
    res['baseline_uniform']=logloss_brier(np.full((len(R),3),1/3),R)
    ok=~np.isnan(Mk).any(1); res['market_closing_avg_REFERENCE_ONLY']=logloss_brier(Mk[ok],R[ok]); res['n_market']=int(ok.sum())
    res['n']=len(R); res['base_rates']=base.tolist(); res['holdout_dates']=[str(hold.Date.min().date()),str(hold.Date.max().date())]
    res['holdout_actual_rates']=[float((R==k).mean()) for k in 'HDA']
    out['holdout']=res; print(json.dumps(res,indent=1))
    json.dump(out,open(D+'backtest_results.json','w'),indent=1,default=float)
