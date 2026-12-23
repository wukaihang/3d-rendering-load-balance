"""Recreate the review tables from the archived CSV without video/GPU dependencies."""
import statistics as st,csv,sys
from pathlib import Path
from collections import defaultdict
P=Path(sys.argv[1])
def read(k):return list(csv.DictReader((P/(k+'.csv')).open()))
def count(rr,k):return sum(int(a[k]) for a in rr)
oracle,ab,ev,rp,env,codec=[read(k) for k in ('oracle','ablation','effects','repair','envelope','codec')]
assert list(map(len,(oracle,ab,ev,rp,env,codec)))==[576,648,6616,9856,8640,10080]
print('Whole-image. Cases, median gain % over fixed and additive offline baselines')
for speed in ['1.0','0.25']:
    for age in ['0','100','150','200']:
        rr=[v for v in oracle if v['codec_scale']==speed and v['age_cap']==age and int(v['feasible'])]
        print(speed,age,len(rr),*[round(st.median(100*(1-float(a['best_err'])/float(a[k+'_err'])) for a in rr if a[k+'_err']),4) for k in ('fixed','add')])
print('Action support by mode. Nonempty events, majority failures, R1 failures, sampled PSNR>30 and majority, affected >=50 and majority')
for mode in ('1920-23-60','1920-37-60','960-23-60','960-37-60'):
    for op in ('view','cut','hide'):
        v=[a for a in ev if a['mode']==mode and a['op']==op and int(a['points'])]
        y=[a for a in v if 2*int(a['wrong'])>int(a['points'])]
        print(mode,op,len(v),len(y),sum(a['model']=='R1' for a in y),sum(float(a['sample_mse'])<65.025 for a in y),sum(int(a['points'])>=50 for a in y))
    for k in ('mse','norm','bound','previous','margin'):
        v=[a for a in rp if a['mode']==mode and a['budget']=='2048']
        print('2048',k,round(100*count(v,k+'_save')/count(v,'wrong'),3),count(v,k+'_majority'))
print('Equal-weight mean loss %, 72 cases. T, extra setup, protocols')
ks=['base_static','base_both','mse_both','bound_both','previous_static','previous_both','margin_width_fixed','margin_crf_fixed','margin_both']
print(' '.join(ks))
for d in [33,50,100]:
    for s in [0,5,15]:
        v=[a for a in ab if round(float(a['deadline']))==d and int(a['setup'])==s]
        assert len(v)==72
        print(d,s,*[round(st.mean(100*int(a[k])/int(a['points']) for a in v),4) for k in ks])
print('Chroma and lossless. Majority, B, prior missed, unique, exact correction B, bound B, full support B, previous B')
for mode in ('420_23','420_37','444_23','444_37','rgb_23','lossless'):
    v=[a for a in env if a['mode']==mode]
    assert len(v)==1440
    if mode.startswith('420'):
        mm='1920-'+mode.split('_')[1]+'-60'
        assert count(v,'base_B')==count([a for a in codec if a['mode']==mm],'bytes')
        assert count(v,'wrong')==count([a for a in ev if a['mode']==mm],'wrong')
    print(mode,*[count(v,k) for k in ('majority','base_B','previous_missed','unique_wrong','correct_B','bound_B','support_B','previous_B')])
print('Sequence sums in kB. Sparse RGB, RGB lossless, 420 CRF23 video only, plus selective, plus norm bound, plus all changed, best complete video+witness family')
for ds in ['R1','R2']:
    for tr in ['W1','W2','W5','W6','Motion','Relief']:
        group=[a for a in env if a['model']==ds and a['trace']==tr]
        modes={a['mode'] for a in group}
        by={m:[a for a in group if a['mode']==m] for m in modes}
        v=by['420_23']
        total=count(v,'base_B')
        j=min((count(a,'base_B')+count(a,'correct_B'),m) for m,a in by.items())
        print(ds,tr,*[round(val/1000,1) for val in (count(v,'sparse_lossless_B'),count(by['lossless'],'base_B'),total,total+count(v,'correct_B'),total+count(v,'bound_B'),total+count(v,'support_B'),j[0])],j[1])

if '--waits' in sys.argv:
    data=read('waits')
    assert len(data)==3456
    print('Previous-image rule, equal phase weights. Deadline, display, shared %, conditional %, gap pp')
    for d in [33,50,100]:
        for policy in ['latest','reserved']:
            subset=[r for r in data if r['rule']=='previous' and r['display']==policy and int(r['deadline'])==d]
            assert len(subset)==288
            assert all(float(r['loss_pp'])>=0 for r in subset)
            print(d,policy,*[round(st.mean(float(r[k]) for r in subset),5)
                             for k in ('shared_plan_error_pct','conditional_error_pct','loss_pp')])
