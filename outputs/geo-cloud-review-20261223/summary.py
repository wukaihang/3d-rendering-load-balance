import csv,sys,statistics
with open(sys.argv[1]) as f: rows=list(csv.DictReader(f))
assert len(rows)==2400
out=[]
for model in ['R1','R2']:
    for order in ['W2','pairs_first']:
        rr=[r for r in rows if r['model']==model and r['order']==order]
        assert [int(r['frame']) for r in rr]==list(range(600))
        new=[r for r in rr[1:] if not int(r['duplicate'])]
        x=dict(model=model,order=order,new_states=len(new),first_B=rr[0]['anchor_B'])
        assert all(r['anchor_B']==r['direct_B']==r['closure_B'] for r in rr[:1])
        for k in ('anchor_pixels','direct_pixels','closure_pixels','unknown_pixels','direct_bits','closure_bits','anchor_B','direct_B','closure_B'):
            x[k]=sum(int(r[k]) for r in new)
        x['extra_local_frames']=sum(int(r['direct_pixels'])>0 and int(r['closure_pixels'])==0 for r in new)
        x['all_local_new']=sum(int(r['closure_pixels'])==0 for r in new)
        for k in ('full_us','predict_us','masked_us','commit_us'):
            x[k]=round(statistics.median(float(r[k]) for r in new),3)
        out.append(x)
w=csv.DictWriter(sys.stdout,fieldnames=out[0],lineterminator='\n')
w.writeheader()
w.writerows(out)
