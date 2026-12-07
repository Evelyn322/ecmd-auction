"""Incentive restoration from zero-income strategies."""
from __future__ import annotations
import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from experiment_utils import evaluate as raw_evaluate
from policy_refinement import checked


VERSION="zero-origin-incentive-repair/1.0.0"


def linearize(game,q):
    """Exact Jacobian on the row-simplex tangent space, for any bidder count."""
    if hasattr(game,'raw') and game.num_bidders==3:
        return raw_evaluate(game.raw,q,True)
    n,k,a=q.shape;m=q.size
    z=game.marginals(q);u=game.utilities(z)
    deviations=u-np.sum(q*u,axis=-1)[...,None]
    jac=np.zeros((m,m));gradient=np.zeros_like(q)
    for i in range(n):
        for t in range(k):
            own=slice((i*k+t)*a,(i*k+t+1)*a)
            jac[own,own]=-u[i,t][None,:]
    for j in range(n):
        coefficients=np.empty((n,k,a,a));cost=np.empty(a)
        for b in range(a):
            fixed=z.copy();fixed[j]=0.;fixed[j,b]=1.
            coefficients[:,:,:,b]=game.utilities(fixed)
            cost[b]=game.revenue(fixed)
        gradient[j]=game.priors[j,:,None]*cost
        for i in range(n):
            if i==j:continue
            average=np.sum(q[i,:,:,None]*coefficients[i],axis=1)
            difference=coefficients[i]-average[:,None,:]
            block=difference[:,:,None,:]*game.priors[j][None,None,:,None]
            jac[i*k*a:(i+1)*k*a,j*k*a:(j+1)*k*a]=block.reshape(k*a,k*a)
    return dict(revenue=game.revenue(z),gap=float(max(0.,deviations.max())),
                deviations=deviations,utilities=u,z=z,jacobian=jac,revenue_gradient=gradient)


def weighted_gap(game,metric):
    return float(np.sum(game.priors*metric['gaps'])/game.num_bidders)


def repair_proposal(game,q,delta,radius,revenue_cap,rng,*,deadline=None):
    """Lexicographic minimax/mean-gap restoration, or income at the target.

The second LP preserves at least 99% of predicted minimax progress. Once the
linear model reaches delta, income becomes the secondary objective. Both LPs
cover every bidder, type, and report, including currently unused reports.
"""
    data=linearize(game,q);n,k,a=q.shape;m=q.size;types=n*k
    eye=sparse.eye(m,format='csr');zero=sparse.csr_matrix((m,m))
    type_rows=sparse.kron(sparse.eye(types),np.ones((1,a)),format='csr')
    report_types=type_rows.T
    scale=1000.
    # Variables: joint step d, |d|, positive typewise gap e, worst gap eta.
    gains=sparse.hstack([sparse.csr_matrix(data['jacobian'])*scale,zero,
                         -report_types*scale,sparse.csr_matrix((m,1))],format='csr')
    absolute=sparse.vstack([
        sparse.hstack([eye,-eye,sparse.csr_matrix((m,types+1))]),
        sparse.hstack([-eye,-eye,sparse.csr_matrix((m,types+1))])],format='csr')
    trust=sparse.hstack([sparse.csr_matrix((types,m)),type_rows,
                         sparse.csr_matrix((types,types+1))],format='csr')
    maximum=sparse.hstack([sparse.csr_matrix((types,2*m)),sparse.eye(types),
                           -np.ones((types,1))],format='csr')
    income=sparse.csr_matrix(np.r_[data['revenue_gradient'].ravel(),np.zeros(m+types+1)][None])*scale
    matrix=sparse.vstack([gains,absolute,trust,maximum,income],format='csr')
    rhs=np.r_[-data['deviations'].ravel()*scale,np.zeros(2*m),
               np.full(types,radius),np.zeros(types),(revenue_cap-data['revenue'])*scale]
    equality=sparse.hstack([type_rows,sparse.csr_matrix((types,m+types+1))],format='csr')
    bounds=[(max(-float(v),-radius/2),min(1-float(v),radius/2)) for v in q.ravel()]
    bounds += [(0.,None)]*(m+types)+[(max(0.,delta-1e-10),None)]
    objective=np.zeros(2*m+types+1);objective[-1]=1.
    options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10,
             'time_limit':min(20.,max(.05,deadline-time.perf_counter())) if deadline else 20.}
    attempts=[]
    primary=linprog(objective,A_ub=matrix,b_ub=rhs,A_eq=equality,b_eq=np.zeros(types),
                    bounds=bounds,method='highs-ds',options=options)
    attempts.append({'phase':'minimax','status':int(primary.status),'success':bool(primary.success)})
    if not primary.success:
        return None,dict(status='lp_failed',message=primary.message,lp_attempts=attempts)
    predicted_minimum=float(primary.x[-1]);progress=max(0.,data['gap']-predicted_minimum)
    allowance=min(1e-8,.01*progress)
    bounds[-1]=(bounds[-1][0],max(bounds[-1][0],predicted_minimum+allowance))
    objective[:]=0.
    # Perturb distance weights only to break optimizer ties, not evaluation.
    objective[m:2*m]=1e-5*rng.uniform(.99,1.01,m)/types
    if predicted_minimum<=delta+1e-9:
        objective[:m]=data['revenue_gradient'].ravel()
        objective[2*m:2*m+types]=1e-5*game.priors.ravel()/n
    else:
        objective[2*m:2*m+types]=game.priors.ravel()/n
        objective[:m]=1e-5*data['revenue_gradient'].ravel()
    secondary=linprog(objective,A_ub=matrix,b_ub=rhs,A_eq=equality,b_eq=np.zeros(types),
                      bounds=bounds,method='highs-ds',options=options)
    attempts.append({'phase':'tie_break','status':int(secondary.status),'success':bool(secondary.success)})
    solved=secondary if secondary.success else primary
    step=solved.x[:m].reshape(q.shape)
    prediction=float(max(0.,(data['deviations'].ravel()+data['jacobian']@step.ravel()).max()))
    return step,dict(status='solved',predicted_gap=prediction,best_model_gap=predicted_minimum,
        predicted_revenue=data['revenue']+float(np.sum(data['revenue_gradient']*step)),
        lp_attempts=attempts,rows=int(matrix.shape[0]),variables=int(matrix.shape[1]))


def restore_from_zero(game,config,seed,*,recouple=True,progress=None):
    """Raise a revenue allowance from a zero-income start and repair its gap."""
    rng=np.random.default_rng(seed)
    q=np.zeros((game.num_bidders,game.num_types,game.num_actions));q[:,:,0]=1.
    initial,error=checked(game,q)
    if abs(initial['revenue'])>1e-12:raise ValueError('the all-zero report is not a zero-income start')
    target=float(config['delta']);started=time.perf_counter()
    deadline=started+config['repair_seconds']
    records=[];states=[];ledger=[];failures=[];max_error=error
    def retain(point,origin,cap):
        nonlocal max_error
        metric,error=checked(game,point);max_error=max(max_error,error)
        records.append(dict(origin=origin,revenue=metric['revenue'],gap=metric['gap'],
                            mean_gap=weighted_gap(game,metric),cap=cap,
                            seconds=time.perf_counter()-started))
        states.append(point.copy())
        return metric
    current=retain(q,'zero_income_start',0.)
    radius=float(config['initial_radius']);finished=False
    total_iteration=0
    for cap_fraction in config['cap_fractions']:
        cap=float(cap_fraction)*config['reference_revenue']
        radius=max(radius,.2)
        for iteration in range(config['steps_per_cap']):
            if time.perf_counter()>=deadline:break
            if current['gap']<=target:finished=True;break
            tick=time.perf_counter()
            step,detail=repair_proposal(game,q,target,radius,cap,rng,deadline=deadline)
            total_iteration+=1
            accepted=False
            row=dict(iteration=total_iteration,cap=cap,radius=radius,**detail)
            if step is not None:
                for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
                    trial=np.maximum(q+alpha*step,0.);trial/=trial.sum(-1,keepdims=True)
                    metric,error=checked(game,trial);max_error=max(max_error,error)
                    gap_drop=current['gap']-metric['gap']
                    mean_drop=weighted_gap(game,current)-weighted_gap(game,metric)
                    legal_cap=metric['revenue']<=cap+1e-11
                    improves=(gap_drop>max(1e-12,1e-5*alpha*max(current['gap']-detail['predicted_gap'],0.))
                              or (abs(gap_drop)<=1e-11 and mean_drop>1e-10)
                              or metric['gap']<=target)
                    if legal_cap and improves:
                        q=trial;current=retain(q,'joint_incentive_repair',cap);accepted=True
                        row.update(alpha=alpha,revenue=current['revenue'],gap=current['gap'])
                        radius=min(1.,radius*1.2) if alpha==1 else max(.005,radius*.7)
                        break
                if not accepted:radius*=.4
            else:
                radius*=.4
                failures.append(dict(stage='joint_lp',**row))
            if accepted and recouple:
                try:
                    recovered,_,couplings=game.recover(game.marginals(q),config)
                    metric,error=checked(game,recovered);max_error=max(max_error,error)
                    preservation=abs(metric['revenue']-current['revenue'])
                    if preservation>1e-8:raise AssertionError('same-marginal recovery changed income')
                    coupling_accepted=metric['gap']<=current['gap']+1e-10 and metric['revenue']<=cap+1e-11
                    row['coupling']=dict(accepted=coupling_accepted,gap_before=current['gap'],
                        gap_after=metric['gap'],revenue_preservation_error=preservation,
                        lp_attempts=sum(len(r['solver_attempts']) for r in couplings))
                    if coupling_accepted:
                        q=recovered;current=retain(q,'same_marginal_ecmd_recovery',cap)
                except (ValueError,RuntimeError,AssertionError) as exc:
                    failures.append(dict(stage='coupling_recovery',iteration=total_iteration,error=str(exc)))
            row.update(accepted=accepted,seconds=time.perf_counter()-tick)
            ledger.append(row)
            if progress and total_iteration%3==0:progress(total_iteration,current)
            if radius<.005:break
        if current['gap']<=target:finished=True
        if finished or time.perf_counter()>=deadline:break
    feasible=[i for i,r in enumerate(records) if r['gap']<=target]
    chosen=(min(feasible,key=lambda i:records[i]['revenue']) if feasible
            else min(range(len(records)),key=lambda i:(records[i]['gap'],records[i]['revenue'])))
    return states[chosen],dict(schema_version='zero-origin-repair-path/1.0.0',version=VERSION,
        recouple=recouple,seed=seed,delta=target,initial_revenue=initial['revenue'],initial_gap=initial['gap'],
        feasible_found=bool(feasible),selected_index=chosen,
        stop_reason='verified_target_reached' if feasible else ('wall_budget' if time.perf_counter()>=deadline else 'local_restoration_or_step_budget'),
        records=records,ledger=ledger,failures=failures,max_crosscheck_error=max_error,
        first_feasible_seconds=(records[feasible[0]]['seconds'] if feasible else None),
        actual_joint_lp_attempts=sum(len(r.get('lp_attempts',[])) for r in ledger),
        actual_coupling_lp_attempts=sum(r.get('coupling',{}).get('lp_attempts',0) for r in ledger),
        seconds=time.perf_counter()-started),np.asarray(states)
