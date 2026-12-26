"""Ordinary per-device FIFO with a constant service time vs the frozen forecast."""
from layouts import ROOT, capacity, np, Path, sys, write_csv
import csv

prev=Path(__file__).resolve().parent.parent/'复评-7016cf8'


def read(name):
    with (prev/name).open() as f:
        return list(csv.DictReader(f))


def simple(n,service):
    lat=np.zeros((n,224))
    busy=[0.]*4
    for s in range(224):
        for t in range(n):
            g=t%4
            due=(s+t/n)*1000/60
            busy[g]=max(busy[g],due)+service
            lat[t,s]=busy[g]-due
    p=np.percentile(lat,95,axis=1)
    return max(p),int(((p<=1000/30)&((lat>1000/30).mean(axis=1)<=.05)).sum())


def check(out):
    cal=capacity.calibrate(capacity.load_rows(ROOT/'data/m00'))
    service=np.mean(list(cal.draw_ms.values()))
    rows=[]
    for a in read('forecast.csv'):
        n=int(a['tenants'])
        p,passed=simple(n,service)
        actual=[r for r in read('hot_rounds.csv') if int(r['tenants'])==n]
        hit=sum(int(r['passed'])==n for r in actual)
        rows.append(dict(n=n,fifo_ms=round(p,5),model_ms=float(a['predicted_worst_p95_ms']),
                         real_ms=np.median([float(r['worst_p95_ms']) for r in actual]),
                         fifo_pass=passed,model_pass=int(a['predicted_pass']),actual_pass_rounds=hit))
    write_csv(out,'capacity.csv',rows)
    print('service',service)
    for k in ['fifo','model']:
        err=np.array([abs(r[k+'_ms']-r['real_ms']) for r in rows])
        rel=err/np.array([r['real_ms'] for r in rows])
        print(k,'mae',err.mean(),'mape',rel.mean()*100,'N',max(r['n'] for r in rows if r[k+'_pass']==r['n']))


if __name__=='__main__':
    check(Path(sys.argv[1]))
