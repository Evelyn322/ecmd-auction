"""Multi-tolerance, multi-bidder-count ECMD search."""
from __future__ import annotations
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from artifacts import atomic_write_json, file_hash, content_hash
from auction_models import CompactAuction
from policy_refinement import TensorAuction, checked, polish, audit_blocks
from marginal_proposals import joint_proposal
from experiment_utils import atomic_arrays
from zero_origin import restore_from_zero
from local_search import constrained_trust_region_step


ROOT=Path(__file__).resolve().parents[1]




def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def symmetric_reference(game, iterations=50000):
    """Symmetric averaged BR; select by gap and projection distance, never R."""
    n,a=game.num_bidders,game.num_actions
    target=(n-1)/n*game.value_grids[0]
    projected=np.eye(a)[np.abs(target[:,None]-game.action_grid).argmin(-1)]
    best=None;history=[]
    for index,start in enumerate((projected,.9*projected+.1/a)):
        policy=start.copy()
        for step in range(1,iterations+1):
            z=game.priors[0]@policy;below=np.maximum(np.cumsum(z)-z,0.)
            win=sum(math.comb(n-1,t)*below**(n-1-t)*z**t/(t+1) for t in range(n))
            u=(game.value_grids[0,:,None]-game.action_grid[None])*win
            br=(u>=u.max(-1,keepdims=True)-1e-12).astype(float)
            br/=br.sum(-1,keepdims=True)
            policy+=(step+20)**(-.8)*(br-policy)
            policy/=policy.sum(-1,keepdims=True)
            if step%100==0 or step==iterations:
                zz=game.priors[0]@policy;lo=np.maximum(np.cumsum(zz)-zz,0.)
                w=sum(math.comb(n-1,t)*lo**(n-1-t)*zz**t/(t+1) for t in range(n))
                uu=(game.value_grids[0,:,None]-game.action_grid[None])*w
                gap=float(np.max(uu.max(-1)-np.sum(policy*uu,axis=-1)))
                score=(gap,float(np.linalg.norm(policy-projected)),len(history))
                history.append(dict(start=index,step=step,gap=gap))
                if best is None or score<best[0]:best=(score,policy.copy())
    q=np.tile(best[1],(n,1,1));metric,_=checked(game,q)
    if metric['gap']>.001:raise RuntimeError('first-price reference misses .001 gap gate')
    return q,dict(kind='verified_symmetric_finite_approximate_equilibrium',
        selection='minimum gap, then distance to projected analytic bid, then index; no revenue selection',
        iterations_per_start=iterations,history=history,analytic_bid_factor=(n-1)/n,
        continuous_equilibrium_revenue=(n-1)/(n+1),gap=metric['gap'],revenue=metric['revenue'])


def local_model(game,z,records):
    """Exact multilinear coefficient contractions, including active-report ties."""
    n,a=z.shape;k=game.num_types;m=n*a;e=n*k
    u=game.utilities(z);derivatives=np.zeros((n,k,a,n,a));gradient=np.zeros((n,a))
    for j in range(n):
        for b in range(a):
            fixed=z.copy();fixed[j]=0.;fixed[j,b]=1.
            gradient[j,b]=game.revenue(fixed)
            values=game.utilities(fixed)
            for r in range(n):
                if r!=j:derivatives[r,:,:,j,b]=values[r]
    base=np.zeros((n,m));weights=np.zeros((n,e));rows=[];indices=[]
    for r,record in enumerate(records):
        alpha=np.asarray(record['beta']);q=np.asarray(record['q'])
        base[r,r*a:(r+1)*a]=record['dual_column']
        base[r]-=np.einsum('k,kl,klja->ja',alpha,q,derivatives[r]).ravel()
        weights[r,r*k:(r+1)*k]=alpha
        active=u[r]>=u[r].max(-1,keepdims=True)-1e-10
        for t in range(k):
            for b in np.flatnonzero(active[t]):
                rows.append(derivatives[r,t,b].ravel());indices.append(r*k+t)
    return gradient,dict(base_coefficients=base,beta_matrix=weights,
        active_derivative_rows=np.asarray(rows),active_epigraph_indices=np.asarray(indices),
        epigraph_size=e,move_size=m)


def minimax_move(z,residuals,model,radius):
    n,a=z.shape;m=z.size;e=model['epigraph_size'];active=model['active_derivative_rows']
    idx=model['active_epigraph_indices'];scale=1e3
    row=sparse.hstack([sparse.csr_matrix(model['base_coefficients']),
        sparse.csr_matrix(model['beta_matrix']),-np.ones((n,1))],format='csr')
    ep=sparse.coo_matrix((-np.ones(len(idx)),(np.arange(len(idx)),idx)),shape=(len(idx),e))
    tied=sparse.hstack([sparse.csr_matrix(active),ep,sparse.csr_matrix((len(idx),1))],format='csr')
    sums=sparse.kron(sparse.eye(n),np.ones((1,a)),format='csr')
    eq=sparse.hstack([sums,sparse.csr_matrix((n,e+1))],format='csr')
    bounds=[(max(-float(v),-radius),min(1-float(v),radius)) for v in z.ravel()]
    bounds += [(None,None)]*e+[(0,None)]
    c=np.zeros(m+e+1);c[-1]=1.
    solved=linprog(c,A_ub=sparse.vstack([row,tied])*scale,
        b_ub=np.r_[-residuals,np.zeros(len(idx))]*scale,A_eq=eq,b_eq=np.zeros(n),
        bounds=bounds,method='highs-ds',options={'time_limit':10.,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    if not solved.success:return None,dict(status=int(solved.status),message=solved.message)
    return solved.x[:m].reshape(z.shape),dict(status=0,predicted_gap=float(solved.x[-1]),iterations=int(solved.nit))


def run_case(output,mechanism,n,c):
    output=Path(output);folder=output/f'{mechanism}_n{n}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():
        seal=read(folder/'COMPLETE.json');assert seal['config_sha256']==content_hash(c)
        for p,digest in seal['outputs'].items():assert file_hash(folder/p)==digest
        return read(folder/'summary.json')
    begin=time.perf_counter();game=TensorAuction() if mechanism=='regretnet_seed00' else CompactAuction(n,21,mechanism)
    pool=[];ledger=[];failures=[];inputs={};query_count=0;coupling_lps=0
    if mechanism=='regretnet_seed00':
        path=ROOT/'data/games/regretnet_seed00.npz'
        inputs[path.relative_to(ROOT).as_posix()]=file_hash(path)
    def add(q,label,source=None):
        metric,error=checked(game,q)
        row=dict(q=q.copy(),z=game.marginals(q),revenue=metric['revenue'],gap=metric['gap'],label=label,source=source,crosscheck_error=error)
        pool.append(row);return row
    def query(z,label):
        nonlocal query_count,coupling_lps
        query_count+=1
        q,_,records=game.recover(z,c);coupling_lps+=sum(len(r['solver_attempts']) for r in records)
        row=add(q,label);row['records']=records
        row['residuals']=np.asarray([r['eta'] for r in records]);return row
    def best(delta):
        eligible=[r for r in pool if r['gap']<=delta]
        return min(eligible,key=lambda r:r['revenue']) if eligible else None
    if mechanism=='first_price':
        reference,refmeta=symmetric_reference(game)
    else:reference=game.truthful_policy();refmeta=dict(kind='grid_quantized_truthful' if mechanism=='regretnet_seed00' else 'finite_truthful')
    ref=add(reference,'reference');initial_reference_revenue=ref['revenue']
    # Evaluate complete zero marginals, shade starts and random joint starts.
    zero=np.zeros((n,21));zero[:,0]=1.
    starts=[('zero_marginal',zero)]
    for factor in (0.,.25,.5,(n-1)/n,.9,1.):
        idx=np.clip(np.floor(factor*np.arange(21)+1e-12).astype(int),0,20)
        q=np.tile(np.eye(21)[idx],(n,1,1));starts.append((f'shade_{factor}',game.marginals(q)))
    for weight in (.01,.05,.2,.5,.8):starts.append((f'reference_zero_mix_{weight}',(1-weight)*ref['z']+weight*zero))
    initialization_seed=20261206000+n+(0 if mechanism=='first_price' else 100)
    rng=np.random.default_rng(initialization_seed)
    for j in range(8):starts.append((f'dirichlet_{j}',rng.dirichlet(np.full(21,.3),size=n)))
    for label,z in starts:
        try:query(z,label)
        except (RuntimeError,ValueError,AssertionError) as exc:failures.append(dict(stage='initialization',label=label,error=str(exc)))
    # Restore incentives from zero income with two independent update seeds.
    for seed in c['seeds']:
        local=dict(c,delta=min(c['deltas']),reference_revenue=initial_reference_revenue,
            initial_radius=.8,cap_fractions=c['zero_cap_fractions'],steps_per_cap=c['zero_steps_per_cap'],repair_seconds=c['zero_repair_seconds'])
        try:
            q,detail,states=restore_from_zero(game,local,20261206000+seed,recouple=bool(seed%2))
            for index,state in enumerate(states):add(state,f'zero_restore_seed{seed}_step{index}')
            ledger.append(dict(stage='zero_restore',seed=seed,detail=detail))
        except (RuntimeError,ValueError,AssertionError) as exc:failures.append(dict(stage='zero_restore',seed=seed,error=str(exc)))
    # LP marginal minimax paths supply a second restoration direction.
    for name in ('zero_marginal','dirichlet_0'):
        found=[r for r in pool if r['label']==name]
        if not found:continue
        current=found[0];radius=.12
        for iteration in range(12 if c['max_batches']>1 else 1):
            try:
                if 'records' not in current:current=query(current['z'],name+'_recouple')
                gradient,model=local_model(game,current['z'],current['records'])
                move,detail=minimax_move(current['z'],current['residuals'],model,radius)
                if move is None:break
                accepted=False
                for fraction in (1.,.5,.25,.125):
                    z=np.maximum(current['z']+fraction*move,0);z/=z.sum(-1,keepdims=True)
                    trial=query(z,f'marginal_restore_{name}_{iteration}')
                    if trial['gap']<current['gap']-1e-10:current=trial;accepted=True;break
                ledger.append(dict(stage='marginal_restore',start=name,iteration=iteration,accepted=accepted,**detail))
                radius=min(.25,radius*1.2) if accepted else radius*.4
                if current['gap']<=min(c['deltas']) or radius<1e-5:break
            except (RuntimeError,ValueError,AssertionError) as exc:failures.append(dict(stage='marginal_restore',error=str(exc)));break
    batches=[];stagnant=0;final_audits={}
    for batch in range(c['max_batches']):
        previous={str(d):None if best(d) is None else best(d)['revenue'] for d in c['deltas']}
        rng=np.random.default_rng(20261207000+n*1000+batch+(100000 if mechanism=='myerson' else 200000 if mechanism=='regretnet_seed00' else 0))
        for delta in c['deltas']:
            if best(delta) is None:continue
            settings=dict(search_seed=int(rng.integers(2**31)),joint_step_sizes=c['joint_step_sizes'],differential_weight=.5)
            for ordinal in range(c['proposals_per_gate_batch']):
                elite=sorted((r for r in pool if r['gap']<=delta),key=lambda r:r['revenue'])[:20]
                base=elite[0] if rng.random()<.7 else elite[int(rng.integers(len(elite)))]
                z,detail=joint_proposal(base['z'],[r['z'] for r in elite],ordinal,settings)
                try:
                    trial=query(z,f'batch{batch}_global_d{delta}_{ordinal}')
                    ledger.append(dict(stage='global',batch=batch,delta=delta,revenue=trial['revenue'],gap=trial['gap'],**detail))
                except (RuntimeError,ValueError,AssertionError) as exc:failures.append(dict(stage='global',error=str(exc)))
            # Constrained marginal revenue QP, always re-recovered and verified.
            current=best(delta)
            for step in range(c['local_steps_per_gate_batch']):
                try:
                    if 'records' not in current:current=query(current['z'],'local_recouple')
                    gradient,model=local_model(game,current['z'],current['records'])
                    proposal=constrained_trust_region_step(current['z'],gradient,np.zeros((n,n,21)),
                        current['residuals'],delta,c['local_radii'][step%len(c['local_radii'])],10.,max_iterations=80,envelope_model=model)
                    if 'trial' not in proposal:
                        ledger.append(dict(stage='revenue_qp',batch=batch,delta=delta,success=False,status=proposal.get('status')));continue
                    trial=query(proposal['trial'],f'batch{batch}_marginal_qp_d{delta}_{step}')
                    accepted=trial['gap']<=delta and trial['revenue']<current['revenue']
                    ledger.append(dict(stage='revenue_qp',batch=batch,delta=delta,success=True,accepted=accepted,revenue=trial['revenue'],gap=trial['gap']))
                    if accepted:current=trial
                except (RuntimeError,ValueError,AssertionError,KeyError) as exc:failures.append(dict(stage='revenue_qp',error=str(exc)))
            # Preserve the incumbent; try both the best and a distant feasible start.
            eligible=sorted((r for r in pool if r['gap']<=delta),key=lambda r:r['revenue'])
            polishing=[eligible[0]]
            other=next((r for r in eligible[1:] if np.abs(r['z']-eligible[0]['z']).sum()>1e-3),None)
            if other is not None:polishing.append(other)
            for j,start in enumerate(polishing):
                try:
                    q,trace,stable=polish(game,start['q'],rng,dict(c,delta=delta))
                    final=add(q,f'batch{batch}_block_d{delta}_{j}')
                    ledger.append(dict(stage='block',batch=batch,delta=delta,start_label=start['label'],revenue=final['revenue'],gap=final['gap'],stable=stable,blocks=trace))
                except (RuntimeError,ValueError,AssertionError) as exc:failures.append(dict(stage='block',delta=delta,error=str(exc)))
            final_audits[str(delta)]=audit_blocks(game,best(delta)['q'],dict(c,delta=delta))
        improvements={str(d):None if previous[str(d)] is None or best(d) is None else 100*(previous[str(d)]-best(d)['revenue'])/initial_reference_revenue for d in c['deltas']}
        stable_income=all(v is not None and v<c['stagnation_percentage_points'] for v in improvements.values())
        stagnant=stagnant+1 if stable_income else 0
        batches.append(dict(batch=batch,improvements_percentage_points=improvements,consecutive_stagnant_batches=stagnant,
            best={str(d):None if best(d) is None else dict(revenue=best(d)['revenue'],gap=best(d)['gap']) for d in c['deltas']}))
        atomic_write_json(folder/'progress.json',dict(batches=batches,failures=failures,elapsed_seconds=time.perf_counter()-begin))
        print(f"BATCH {mechanism} n={n} {batch+1} R="+','.join('NA' if best(d) is None else f"{best(d)['revenue']:.6f}" for d in c['deltas'])+f' stagnant={stagnant}',flush=True)
        if batch+1>=c['min_batches'] and stagnant>=c['stagnation_batches'] and all(v['coordinatewise_stable'] for v in final_audits.values()):break
    selected={};rows=[]
    for index,delta in enumerate(c['deltas']):
        row=best(delta)
        if row is None:
            rows.append(dict(delta=delta,found=False));continue
        metric,error=checked(game,row['q']);key=f'q_{index}';selected[key]=row['q']
        rows.append(dict(mechanism=mechanism,n=n,delta=delta,found=True,policy_key=key,
            reference_revenue=initial_reference_revenue,reference_gap=ref['gap'],revenue=metric['revenue'],gap=metric['gap'],
            downside_percent=100*(1-metric['revenue']/initial_reference_revenue),winner_label=row['label'],winner_source=row['source'],
            coordinate_audit=final_audits.get(str(delta)),crosscheck_error=error))
    selected['reference_q']=reference
    # A common plotting format, generated entirely by this run.
    selected_rows=[r for r in rows if r['found']]
    qs=np.asarray([reference]+[selected[r['policy_key']] for r in selected_rows])
    selected.update(q=qs,z=np.einsum('ik,sika->sia',game.priors,qs),
        deltas=np.asarray([0.]+[r['delta'] for r in selected_rows]),
        labels=np.asarray(['Reference']+[f"delta={r['delta']:g}" for r in selected_rows]),
        values=game.value_grids,priors=game.priors,actions=game.action_grid)
    atomic_arrays(folder/'policies.npz',**selected)
    atomic_write_json(folder/'ledger.json',dict(events=ledger,failures=failures))
    summary=dict(schema_version='table1-generated-starts/1.0.0',mechanism=mechanism,n=n,rows=rows,reference=refmeta,
        initialization=dict(source='generated',random_seed=initialization_seed,
            marginal_starts=[label for label,_ in starts],zero_restore_seeds=c['seeds']),
        batches=batches,search_stable=stagnant>=c['stagnation_batches'] and all(v['coordinatewise_stable'] for v in final_audits.values()),
        stop_reason='declared_stagnation_and_block_audit' if stagnant>=c['stagnation_batches'] and all(v['coordinatewise_stable'] for v in final_audits.values()) else 'maximum_batches',
        query_count=query_count,coupling_lp_attempts=coupling_lps,failures=failures,input_sha256=inputs,
        elapsed_seconds=time.perf_counter()-begin,config_sha256=content_hash(c))
    atomic_write_json(folder/'summary.json',summary)
    atomic_write_json(folder/'COMPLETE.json',dict(status='complete',config_sha256=content_hash(c),outputs={p:file_hash(folder/p) for p in ('policies.npz','summary.json','ledger.json')}))
    return summary

def config(smoke=False):
    c = read(ROOT / "configs/table1.json")
    c["source_sha256"] = {f"code/{p.name}": file_hash(p)
        for p in sorted((ROOT / "code").glob("*.py")) if not p.name.startswith("plot_")}
    if smoke:
        c.update(cases=[["first_price", 2]], seeds=[0], zero_repair_seconds=8.,
            zero_steps_per_cap=2, proposals_per_gate_batch=2, min_batches=1,
            max_batches=1, local_steps_per_gate_batch=1, max_sweeps=2)
    return c
