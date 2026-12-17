"""Post-review diagnostics from frozen BAFT evidence; no training or tuning."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse, json, hashlib, platform
from statistics_functions import evaluate
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

MODELS=['aggregate_gbdt','gru','transformer','time_transformer','baft_latent','baft_accounting','baft_full']
SEEDS=list(range(20260819,20260824))
LABEL={'aggregate_gbdt':'GBDT','gru':'GRU','transformer':'Transformer','time_transformer':'Time-aware Transformer','baft_latent':'BAFT latent','baft_accounting':'BAFT accounting','baft_full':'BAFT full'}
COL={'transformer':'#536879','time_transformer':'#995BB0','baft_latent':'#C58C12','baft_accounting':'#26936E','baft_full':'#D8492F','aggregate_gbdt':'#2471A3'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':125,'savefig.dpi':180,'pdf.fonttype':42})

def run(package, out, B=5000):
    P=Path(package).resolve(); O=Path(out).resolve();O.mkdir(parents=True,exist_ok=True)
    T=O/'tables';F=O/'figures';T.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
    meta=json.loads((P/'inputs/cohort_metadata.json').read_text());services=meta['target_services'];K=len(services)
    hashes={}
    for rel,e in json.loads((P/'included_source_hashes.json').read_text()).items():
        f=P/rel
        if not f.is_file(): raise FileNotFoundError(f'Missing input: {rel}')
        v=hashlib.sha256(f.read_bytes()).hexdigest();assert v==e,rel;hashes[rel]=v
    seed_rows=[]; paired_events={}
    cohort=np.load(P/'inputs/cohort_index.npz')
    all_runs={};metric_rows=[];signed_rows=[];cand_rows=[];class_rows=[];sensitivity=[];count_rows=[]
    verified=0
    for model in MODELS:
        for seed in SEEDS:
            f=P/f'inputs/predictions/{model}_seed{seed}_gold_test_predictions.npz'
            z=np.load(f);ids=z['index'];users=z['user_code'];y=z['y'];n=len(y);ix=np.arange(n)
            if not all_runs: ref_ids=ids.copy();ref_users=users.copy();ref_y=y.copy()
            for x,r in [(ids,ref_ids),(users,ref_users),(y,ref_y)]:np.testing.assert_array_equal(x,r)
            np.testing.assert_array_equal(y,cohort['target_service'][ids]);np.testing.assert_array_equal(users,cohort['user_code'][ids])
            prediction={key:z[key] for key in z.files}
            prediction['target_direction']=cohort['target_direction'][ids]
            eta=float(np.ravel(prediction['selected_eta'])[0])
            for condition in ['validation_gate_native','validation_gate_hard_projection']:
                events,points=evaluate(prediction,eta,condition=='validation_gate_hard_projection',K)
                seed_rows.extend({'model':model,'seed':seed,'condition':condition,'metric':key,'value':value}
                                 for key,value in points.items())
                if model in ['baft_full','transformer'] and condition=='validation_gate_native':
                    paired_events[(model,seed)]=events
            actual_debit=cohort['target_direction'][ids]==meta['debit_id']
            cur=z['current_balance'].astype(float);a=z['amount'].astype(float);fee=z['fee'].astype(float);b=z['balance'].astype(float);q=z['p_debit'].astype(float)
            assert a.shape==(8850,10) and all(np.isfinite(v).all() for v in [a,fee,b,q,cur]);assert ((q>=0)&(q<=1)).all()
            penalty=z['p_debit']*np.maximum(z['amount']+z['fee']-np.maximum(cur,0)[:,None],0)/(np.maximum(cur,0)[:,None]+10)
            chosen=(z['logits']-float(z['selected_eta'][0])*np.clip(penalty,0,25)).argmax(1)
            d=q>=.5;hard=cur[:,None]+(1-2*d.astype(int))*a-d*fee;r=b-hard
            re=b-(cur[:,None]+(1-2*q)*a-q*fee);excess=np.maximum(a+fee-np.maximum(cur,0)[:,None],0)
            un=d&(excess>.01);strict=np.maximum(.1,.01*np.maximum(np.maximum(cur,0),1));prior=np.maximum(1,.05*np.maximum(np.maximum(cur,0),1))
            if model in ['baft_full','baft_accounting']:
                assert np.abs(re).max()<=50.002
                assert (np.abs(r)<=50+a+fee/2+.002).all()
            metrics={};scopes={}
            for scope in ['selected','observed','non_target','all']:
                if scope in ['selected','observed']:
                    s=chosen if scope=='selected' else y
                    sr=r[ix,s][:,None];su=un[ix,s][:,None];se=(excess*d)[ix,s][:,None];sd=d[ix,s][:,None]
                else:
                    mask=(np.arange(K)[None,:]!=y[:,None]) if scope=='non_target' else np.ones((n,K),bool)
                    width=K-1 if scope=='non_target' else K
                    sr=r[mask].reshape(n,width);su=un[mask].reshape(n,width);se=(excess*d)[mask].reshape(n,width);sd=d[mask].reshape(n,width)
                vals={'residual_mae':np.abs(sr).mean(1),'accounting_violation_pct':100*(np.abs(sr)>strict[:,None]).mean(1),'unaffordable_pct':100*su.mean(1),'debit_excess_mean':se.mean(1)}
                for key,v in vals.items():metrics[scope+'__'+key]=v
                row={'model':model,'seed':seed,'scope':scope,'n_sequences':n,'candidates_per_sequence':sr.shape[1],**{k:float(v.mean()) for k,v in vals.items()}}
                row.update({'abs_residual_'+nm:float(np.quantile(np.abs(sr),qt)) for nm,qt in [('p50',.5),('p90',.9),('p95',.95),('p99',.99)]})
                row['abs_residual_max']=float(np.abs(sr).max());metric_rows.append(row)
                scopes[scope]=sr
            sr=r[ix,chosen];sd=d[ix,chosen];su=un[ix,chosen];correct=chosen==y
            selected_soft=re[ix,chosen];selected_switch=((d.astype(int)-q)*(2*a+fee))[ix,chosen]
            np.testing.assert_allclose(sr,selected_soft+selected_switch,atol=1e-9,rtol=1e-9)
            metrics['accuracy_pct']=100*correct.astype(float);metrics['fva_pct']=100*(correct&~su).astype(float)
            for masklabel,mask in [('predicted_debits',sd),('actual_debits',actual_debit),('actual_and_predicted_debits',sd&actual_debit)]:
                rr=sr[mask];tt=strict[mask]
                def quant(arr,q):return float(np.quantile(arr,q)) if len(arr) else np.nan
                pos=rr>tt;neg=rr< -tt
                signed_rows.append({'model':model,'seed':seed,'subgroup':masklabel,'n':len(rr),'positive_beyond_tol_pct':100*pos.mean(),'negative_beyond_tol_pct':100*neg.mean(),'within_tol_pct':100*(~(pos|neg)).mean(),'signed_mean':rr.mean(),'soft_residual_mean':selected_soft[mask].mean(),'hard_direction_adjustment_mean':selected_switch[mask].mean(),'signed_p05':quant(rr,.05),'signed_p50':quant(rr,.5),'signed_p95':quant(rr,.95),'positive_violation_mean_magnitude':rr[pos].mean() if pos.any() else np.nan,'negative_violation_mean_magnitude':(-rr[neg]).mean() if neg.any() else np.nan})
            for name,tol in [('existing_strict',strict),('existing_prior',prior)]:
                sensitivity.append({'model':model,'seed':seed,'tolerance':name,'violation_pct':100*np.mean(np.abs(sr)>tol)})
            for c,svc in enumerate(services):
                obs=y==c;non=y!=c
                cand_rows.append({'model':model,'seed':seed,'service':svc,'non_target_n':int(non.sum()),'non_target_residual_mae':np.abs(r[non,c]).mean(),'non_target_unaffordable_pct':100*un[non,c].mean(),'non_target_accounting_violation_pct':100*(np.abs(r[non,c])>strict[non]).mean()})
                class_rows.append({'model':model,'seed':seed,'service':svc,'support':int(obs.sum()),'recall_pct':100*correct[obs].mean(),'correct_contribution_pp':100*correct[obs].sum()/n})
            all_runs[(model,seed)]={'metrics':metrics,'selected_residual':sr,'pred_debit':sd,'actual_debit':actual_debit,'non_target_residual':scopes['non_target'].reshape(-1),'correct':correct}
    # Actual saved per-sequence latent observations, not regenerated states.
    latent=pd.read_parquet(P/'inputs/latent/latent_stability_events.parquet');latent_seed=latent.groupby(['model','seed'],as_index=False).mean(numeric_only=True);latent_rows=[]
    lm=['latent_acceleration_mse','bound_excess_mse','bound_excess_mean','bound_violation_rate']
    for (model,seed),g in latent.groupby(['model','seed']):
        g=g.set_index('index').loc[ref_ids];np.testing.assert_array_equal(g.user_code,ref_users)
        row={'model':model,'seed':seed}
        for key in lm:
            arr=g[key].to_numpy(float);target=latent_seed[(latent_seed.model==model)&(latent_seed.seed==seed)][key].iloc[0]
            np.testing.assert_allclose(arr.mean(),target,rtol=3e-6,atol=1e-7)
            outkey='latent__'+key;all_runs[(model,seed)]['metrics'][outkey]=arr*(100 if key=='bound_violation_rate' else 1)
            row[key]=target
            for nm,qt in [('p50',.5),('p95',.95),('p99',.99)]:row[key+'_sequence_'+nm]=np.quantile(arr,qt)
        all_runs[(model,seed)]['latent_sequence_excess']=g.bound_excess_mse.to_numpy(float);latent_rows.append(row)
    def save_seed_and_summary(rows,name,groups):
        df=pd.DataFrame(rows);df.to_csv(T/(name+'_per_seed.csv'),index=False)
        numeric=[c for c in df.select_dtypes(include='number').columns if c!='seed']
        agg=df.groupby(groups)[numeric].agg(['mean','std']);agg.columns=['_'.join(c) for c in agg.columns];agg.reset_index().to_csv(T/(name+'_summary.csv'),index=False);return df,agg.reset_index()
    fin,fin_sum=save_seed_and_summary(metric_rows,'financial',['model','scope'])
    sig,sig_sum=save_seed_and_summary(signed_rows,'signed_debits',['model','subgroup'])
    cand,cand_sum=save_seed_and_summary(cand_rows,'non_target_by_service',['model','service'])
    cls,cls_sum=save_seed_and_summary(class_rows,'service_recall',['model','service'])
    sen,sen_sum=save_seed_and_summary(sensitivity,'tolerance_sensitivity',['model','tolerance'])
    lat,lat_sum=save_seed_and_summary(latent_rows,'latent',['model'])
    for (model,seed),g in latent.groupby(['model','seed']):
        for key in ['latent_acceleration_mse','bound_excess_mse']:
            seed_rows.append({'model':model,'seed':int(seed),'condition':'latent_native','metric':key,'value':float(g[key].mean())})
    frozen=pd.DataFrame(seed_rows)
    frozen.to_csv(T/'computed_seed_metrics.csv',index=False)
    # Architecture parameter counts independently derived from declared layers and metadata.
    d=48;nin=len(meta['input_services']);nn=len(meta['numeric_features']);L=meta['history_length']
    parts={'embedding':len(meta['tabs'])*4+nin*16+nn*24+24+24*24+24+44*d+d+L*d+2*d,'block':2*d+d*3*d+3*d+d*d+d+2*d+d*96+96+96*d+d,'final_norm':2*d,'heads':(d+1)*K*6}
    for model in ['transformer','time_transformer','baft_latent','baft_accounting','baft_full']:
        count=sum(parts.values())+(0 if model=='transformer' else 64)
        for s in SEEDS:
            log=json.loads((P/f'inputs/model_runs/{model}_seed{s}.json').read_text());assert log['parameter_count']==count;assert not log['architecture']['behavior_profile']
        count_rows.append({'model':model,'parameters':count})
    counts=pd.DataFrame(count_rows);counts.to_csv(T/'parameter_counts.csv',index=False)
    bs=pd.read_csv(P/'training/results/reference/benchmarks/inference_benchmark_seed.csv');bs.to_csv(T/'historical_inference_per_seed.csv',index=False)
    timing=[]
    for model in counts.model:
        g=bs[(bs.model==model)&(bs['mode']=='batch1_latency')];assert len(g)==5
        vals=g.latency_ms_per_example_median.to_numpy()
        timing.append({'model':model,'parameters':int(counts.set_index('model').loc[model,'parameters']),'pipeline_ms_median':np.median(vals),'pipeline_ms_seed_q1':np.quantile(vals,.25),'pipeline_ms_seed_q3':np.quantile(vals,.75),'threads':int(g.fixed_cpu_threads.iloc[0]),'batch':1,'examples':int(g.benchmark_n.iloc[0]),'warmups':int(g.warmup_runs.iloc[0]),'repeats':int(g.measured_repeats.iloc[0])})
    pd.DataFrame(timing).to_csv(T/'capacity_and_historical_latency.csv',index=False)
    return dict(meta=meta, financial=fin_sum, signed=sig_sum, latent=lat_sum,
        latent_seed=latent_seed, runs=all_runs, frozen=frozen, cost=pd.DataFrame(timing),
        paired_events=paired_events, cohort=cohort, ids=ref_ids, users=ref_users,
        run_count=len(all_runs), hashes_checked=len(hashes))


def compute_paired_table(results, resamples=5000, seed=20260908):
    """Calculate Table 5 from paired predictions, using complete-user resampling."""
    from statistics_functions import centered_bootstrap_p, holm
    endpoints=['accuracy','financially_valid_accuracy','operational_accounting_residual_mae',
               'balance_mae','latent_acceleration_mse','bound_excess_mse']
    models=['baft_full','transformer']
    series={}
    for model in models:
        for metric in endpoints:
            if metric in ['latent_acceleration_mse','bound_excess_mse']:
                arrays=[results['runs'][(model,s)]['metrics']['latent__'+metric] for s in SEEDS]
            else:
                arrays=[results['paired_events'][(model,s)][metric] for s in SEEDS]
            series[(model,metric)]=np.mean(arrays,axis=0)
    user_ids,inverse=np.unique(results['users'],return_inverse=True)
    count=np.bincount(inverse); U=len(user_ids)
    keys=[(m,k) for m in models for k in endpoints]
    sums=np.column_stack([np.bincount(inverse,weights=series[key],minlength=U) for key in keys])
    rng=np.random.default_rng(seed)
    draws=np.empty((resamples,len(keys)))
    for start in range(0,resamples,100):
        end=min(start+100,resamples)
        sampled=rng.integers(0,U,size=(end-start,U))
        weights=np.stack([np.bincount(row,minlength=U) for row in sampled]).astype(float)
        draws[start:end]=(weights@sums)/(weights@count)[:,None]
    boot={key:draws[:,i] for i,key in enumerate(keys)}
    rows=[]
    metrics=results['frozen']
    for metric in endpoints:
        condition='latent_native' if metric.startswith('latent_') or metric=='bound_excess_mse' else 'validation_gate_native'
        selected=metrics[(metrics.condition==condition)&(metrics.metric==metric)]
        a=selected[selected.model=='baft_full'].set_index('seed').loc[SEEDS,'value'].to_numpy()
        b=selected[selected.model=='transformer'].set_index('seed').loc[SEEDS,'value'].to_numpy()
        delta=a-b;estimate=float(delta.mean())
        left,right=boot[('baft_full',metric)],boot[('transformer',metric)]
        lower,upper=np.quantile(left-right,[.025,.975])
        rows.append({'metric':metric,'difference':estimate,'ci_lower':lower,'ci_upper':upper,
                     'cohen_dz':estimate/delta.std(ddof=1),
                     'p_unadjusted':centered_bootstrap_p(left,right,estimate)})
    table=pd.DataFrame(rows)
    table['p_adjusted']=holm(table.p_unadjusted)
    return table

def compute_partitions(results):
    """Count eligible sequence records and distinct users in each split."""
    c=results['cohort'];rows=[]
    for split,label in enumerate(['Training','Validation','Test']):
        mask=(c['split']==split)&(c['gold_target']==1)
        rows.append({'Partition':label,'Sequences':int(mask.sum()),'Users':int(np.unique(c['user_code'][mask]).size)})
    return pd.DataFrame(rows)

def compute_timing(data_folder):
    """Summarize original epoch logs and raw measured optimizer-step observations."""
    data=Path(data_folder);rows=[]
    for model in MODELS[1:]:
        for seed in SEEDS:
            log=json.loads((data/f'inputs/timing/model_runs/{model}_seed{seed}.json').read_text())
            total=0.
            for epoch in log['epochs']:
                total+=float(epoch['seconds'])
                rows.append({'model':model,'seed':seed,'epoch':epoch['epoch'],'seconds':total})
    epochs=pd.DataFrame(rows).groupby(['model','epoch']).seconds.agg(
        cumulative_seconds_mean='mean',cumulative_seconds_sample_sd='std').reset_index()
    raw=pd.read_csv(data/'inputs/scaling/raw_step_timings.csv')
    trial=raw[raw.phase=='measured'].groupby(['model','seed','length']).step_seconds.median()*1000
    scaling=trial.groupby(['model','length']).agg(mean_trial_median_ms='mean',sample_sd_trial_median_ms='std').reset_index()
    scaling=scaling.rename(columns={'length':'history_length'})
    return epochs,scaling
