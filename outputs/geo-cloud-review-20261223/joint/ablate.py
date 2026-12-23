"""Joint offline enumeration. Checks every fixed path against the independent scalar replay."""
from replay import *
M=[m for m in modes if m.endswith('-60')]
S=np.array(list(itertools.product(range(4),repeat=4)),int)
K=['mse','bound','previous','margin']
def params(ds,tr):
    z=np.zeros((4,120,6+4*len(K)))
    for k,m in enumerate(M):
        fr=rows[ds,tr,m]
        z[k,:,0]=gpu[ds,tr,m.split('-')[0]]
        for j,col in enumerate(('encode_ms','decode_ms')):
            z[k,:,j+1]=statistics.median(float(a[col]) for a in fr)
        z[k,:,3]=[int(r['bytes']) for r in fr]
        for i in range(120):
            for r in patches[ds,tr,m,i]:
                z[k,i,4:6]=int(r['points']),int(r['wrong'])
                assert int(r['video_B'])==z[k,i,3]
                for u,key in enumerate(K):
                    a=6+u*4+2*(r['budget']=='2048')
                    z[k,i,a:a+2]=int(r[key+'_save']),int(r[key+'_B'])
    assert (z[:,:,4]==z[0,:,4]).all()
    return z[S[:,np.arange(120)//30],np.arange(120),:]
def test(ds,tr,z,ln):
    enc=[];tx=[];rx=[];rd=np.zeros(len(S));e=rd;t=rd;r=rd
    for i in range(120):
        g,en,de,b=z[:,i,:4].T
        rd=np.maximum(rd,i*period+6)+g
        e=np.maximum(rd,e)+en;enc.append(e)
        t=send(np.maximum(e,t),8*b,links[ln]);tx.append(t)
        r=np.maximum(t+6,r)+de;rx.append(r)
    enc,tx,rx=map(lambda a:np.array(a).T,(enc,tx,rx))
    arr=np.ceil(rx/period-1e-8)
    free=np.column_stack([enc[:,1:],np.full(len(S),np.inf)])
    shown=np.column_stack([arr[:,1:]!=arr[:,:-1],np.ones(len(S),bool)])
    point=z[:,:,4];total=point[0].sum()
    assert total>0
    packet=z[:,:,6:].reshape(len(S),120,len(K),2,2)
    for setup in [0,5,15]:
        ready=send(np.maximum(enc+setup,tx)[:,:,None,None],8*packet[:,:,:,:,1],links[ln])
        saved=np.where(ready<=np.minimum(free,arr*period-6)[:,:,None,None],
                       packet[:,:,:,:,0],0).max(axis=3)
        for deadline in [1000/30,50,100]:
            timely=shown&((arr-np.arange(120))*period<=deadline+1e-6)
            bad=np.where(timely,z[:,:,5],point).sum(axis=1)
            outcomes={'base':bad}
            for h,key in enumerate(K):
                outcomes[key]=bad-(timely*saved[:,:,h]).sum(axis=1)
            fixed=(S==S[:,:1]).all(axis=1)
            for i in np.flatnonzero(fixed):
                v=scalar[ds,tr,M[S[i,0]],ln,setup,round(deadline)]
                assert int(v['points'])==total and int(v['base_wrong'])+int(v['unseen'])==bad[i]
                assert all(outcomes[key][i]==bad[i]-int(v[key+'_save']) for key in K)
            rec=dict(model=ds,trace=tr,link=ln,setup=setup,deadline=deadline,points=int(total))
            for key,vals in outcomes.items():
                for label,valid in [('both',np.ones(len(S),bool)),('static',fixed),
                                    ('width_fixed',(S//2==S[:,:1]//2).all(axis=1)),
                                    ('crf_fixed',(S%2==S[:,:1]%2).all(axis=1))]:
                    rec[f'{key}_{label}']=int(vals[valid].min())
                rec[f'{key}_sequence']=' '.join(M[b] for b in S[vals.argmin()])
            yield rec
if __name__=='__main__':
    patches=defaultdict(list)
    for r in csv.DictReader(open(P/'repair.csv')):
        patches[r['model'],r['trace'],r['mode'],int(r['frame'])].append(r)
    scalar={(a['model'],a['trace'],a['mode'],a['link'],int(a['setup']),round(float(a['deadline']))):a
            for a in csv.DictReader(open(P/'delivery.csv'))}
    data=[]
    for ds,tr in sorted(set(k[:2] for k in rows)):
        z=params(ds,tr)
        for ln in links:data.extend(test(ds,tr,z,ln))
    with open(P/'ablation.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        writer.writeheader();writer.writerows(data)
