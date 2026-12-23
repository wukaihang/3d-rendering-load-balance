"""Offset before rendering vs. choice of delivery path. Use only archived measurements.
Input is an artificial release offset applied uniformly to all frames. It does not consume GPU.
Compare policies with perfect knowledge to establish the value of observing this extra variable.
Usage: python3 wait_sensitivity.py results > waits.csv
"""
import ablate as a
import csv,sys
from collections import defaultdict
import numpy as np
from statistics import median,mean

OFF=[0,4,8,12,16]
DEADLINES=[1000/30,50,100]
def evaluate(z,link,phase=0.):
    offset=np.array(OFF)[:,None]
    shape=(len(OFF),len(a.S))
    rd,en,tx,rx=[np.zeros(shape) for _ in range(4)]
    enc=[];sent=[];shown=[]
    for i in range(120):
        g,e,d,b=z[:,i,:4].T
        rd=np.maximum(rd,i*a.period+6+offset)+g
        en=np.maximum(rd,en)+e
        tx=a.send(np.maximum(en,tx),8*b,a.links[link])
        rx=np.maximum(tx+6,rx)+d
        enc.append(en);sent.append(tx);shown.append(np.ceil((rx-phase)/a.period-1e-8))
    en,tx,ticks=[np.stack(v,axis=-1) for v in (enc,sent,shown)]
    lead=np.concatenate((en[:,:,1:],np.full((*shape,1),np.inf)),axis=2)
    visible=np.concatenate((ticks[:,:,1:]!=ticks[:,:,:-1],np.ones((*shape,1),bool)),axis=2)
    h=a.K.index('previous')
    extra=z[:,:,6+h*4:10+h*4].reshape(1,len(a.S),120,2,2)
    ready=a.send(np.maximum(en+5,tx)[:,:,:,None],extra[:,:,:,:,1]*8,a.links[link])
    patch=np.where(ready<=np.minimum(lead,ticks*a.period+phase-6)[:,:,:,None],extra[:,:,:,:,0],0).max(axis=-1)
    total=z[0,:,4].sum()
    assert total>0 and (z[:,:,4]==z[0,:,4]).all()
    for deadline in DEADLINES:
        limit=np.floor((deadline-phase)/a.period+1e-8)+np.arange(120)
        ontime=ticks<=limit
        # A slot reserved at the last admissible tick for each frame is a valid assignment
        # because release ticks and deadlines all advance by one display interval per frame.
        eligible=ready<=np.minimum(lead,limit*a.period+phase-6)[:,:,:,None]
        repair_at_limit=np.where(eligible,extra[:,:,:,:,0],0).max(axis=-1)
        for k,sub in [('base',0),('previous',patch)]:
            v=np.where(visible&ontime,z[:,:,5]-sub,z[:,:,4]).sum(axis=-1)
            capped=np.where(ontime,z[:,:,5]-(0 if k=='base' else repair_at_limit),z[:,:,4]).sum(axis=-1)
            assert np.all(v>=capped) and np.all(capped>=0)
            yield round(deadline),k,'latest',v,total
            yield round(deadline),k,'reserved',capped,total

def summarize(rows):
    for deadline in [33,50,100]:
        for rule,policy in a.itertools.product(['base','previous'],['latest','reserved']):
            r=[x for x in rows if x['deadline']==deadline and x['rule']==rule and x['display']==policy and not x['phase_ms']]
            print(deadline,rule,policy,'conditions',len(r),'mean regretted pp / median / max / >1pp',
                  *[round(g(x['loss_pp'] for x in r),5) for g in (mean,median,max)],
                  sum(x['loss_pp']>1 for x in r),
                  'cases with no single plan optimal for all offsets',
                  sum(x['loss_pp']>1e-9 for x in r),file=sys.stderr)
if __name__=='__main__':
    a.patches=defaultdict(list)
    for r in csv.DictReader(open(a.P/'repair.csv')):
        a.patches[r['model'],r['trace'],r['mode'],int(r['frame'])].append(r)
    old={(r['model'],r['trace'],r['link'],round(float(r['deadline']))):r
         for r in csv.DictReader(open(a.P/'ablation.csv')) if r['setup']=='5'}
    paths=[' '.join(a.M[idx] for idx in row) for row in a.S]
    rows=[]
    for ds,tr in sorted(set(k[:2] for k in a.rows)):
        z=a.params(ds,tr)
        for link,phase in a.itertools.product(a.links,[0.,a.period/4,a.period/2,3*a.period/4]):
            for d,rule,policy,v,total in evaluate(z,link,phase):
                if phase==0 and policy=='latest':
                    assert int(v[0].min())==int(old[ds,tr,link,d][rule+'_both'])
                common=v.sum(axis=0).argmin()
                best=v.min(axis=1)
                regret=v[:,common]-best
                rec=dict(model=ds,trace=tr,link=link,deadline=d,rule=rule,display=policy,phase_ms=phase,
                    common=paths[common],shared_plan_error_pct=100*v[:,common].mean()/total,
                    conditional_error_pct=100*best.mean()/total,loss_pp=100*regret.mean()/total)
                for j,q in enumerate(OFF):
                    rec['path_'+str(q)]=paths[v[j].argmin()]
                    rec['best_pct_'+str(q)]=100*best[j]/total
                    rec['regret_pp_'+str(q)]=100*regret[j]/total
                rows.append(rec)
    summarize(rows)
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
