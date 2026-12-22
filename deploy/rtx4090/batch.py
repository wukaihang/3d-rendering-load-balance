"""Dry run by default. Launch only the selected predeclared groups on this node."""
from pathlib import Path
import os,sys,subprocess,csv,argparse,shutil,tempfile,time,hashlib
from prepare import prepare
from policy import synth,score
from summarize import aggregate

home=Path(__file__).resolve().parent
os.chdir(home)
p=argparse.ArgumentParser()
p.add_argument('--batch',choices=['V%02d'%i for i in range(1,10)],required=True)
p.add_argument('--dataset',choices=['R1','R2','both'],default='both')
p.add_argument('--execute',action='store_true')
p.add_argument('--cpu',action='store_true',help='small host check only; not a scheduled GPU measurement')
p.add_argument('--host',action='store_true',help='force staged transport')
args=p.parse_args()
base=home if (home/'runs.csv').exists() else home.parents[1]/'outputs'/'geo-matrix-20261222'
def locate(eng,zh):
    a=base/eng
    return a if a.exists() else base/zh
runs=locate('runs.csv','GPU回放清单.csv')
trace=locate('trace.csv','交互状态序列.csv')
names=['V03','V04'] if args.batch in ('V03','V04') else [args.batch]
with runs.open(encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if r['batch'] in names and args.dataset in ('both',r['dataset'])]
if not rows:raise SystemExit('No matching runs')
print('Linked batches',names,'planned GPU replays',len(rows),'logical frames',sum(int(r['frame_count']) for r in rows),flush=True)
if not args.execute:
    print('Preview only. Add --execute after preflight. V03 and V04 always share a calibration.')
    sys.exit(0)
folder=home/'results'
folder.mkdir(exist_ok=True)
root=Path(tempfile.mkdtemp(dir=folder,prefix=('cpu_' if args.cpu else 'gpu_')+'-'.join(names)+'_'))
print('OUTPUT',root,flush=True)
transport='host' if args.host else 'auto'
data=Path(os.environ.get('DATA','data')).resolve()
env=dict(os.environ)
built=set()
layout={'single':(1,1),'dual':(2,1),'data4':(4,1),'island22':(4,2),'screen4':(4,4),'km1':(4,1)}
def call(cmd,log,stdout=None):
    pretty=[str(x) for x in cmd]
    print('RUN',*pretty,file=log,flush=True)
    subprocess.run(pretty,env=env,stdout=stdout or log,stderr=log,check=True)
def compile_once(source,sz,log):
    binary=root/(source+str(sz))
    if binary not in built:
        if args.cpu:cc=['c++','-ffp-contract=off','-x','c++']
        else:cc=['nvcc','-arch='+os.environ.get('ARCH','sm_89'),'--fmad=false']
        call(cc+['-std=c++17','-O3','-DTILE='+str(sz),source+'.cu','-o',binary],log)
        built.add(binary)
    return binary
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
with (root/'batch.log').open('w') as log:
    print('transport',transport,'visible',env.get('CUDA_VISIBLE_DEVICES'),'manifest',sha(runs),'trace',sha(trace),file=log)
    for f in sorted(list(home.glob('*.cu'))+list(home.glob('*.py'))+[home/'geometry.hpp',home/'transfer.cuh']):
        print(f.name,sha(f),file=log)
    if not args.cpu:
        call(['nvcc','--version'],log)
        if shutil.which('nvidia-smi'):
            for cmd in [['nvidia-smi','-L'],['nvidia-smi','topo','-m']]:
                subprocess.run(cmd,stdout=log,stderr=log,check=False)
    for ds in sorted({r['dataset'] for r in rows}):
        members=['M'] if ds=='R1' else ['F','H']
        if not all((data/ds/(m+'.ts')).is_file() for m in members):prepare(ds,None,data)
        sub=root/ds;sub.mkdir()
        sel=[r for r in rows if r['dataset']==ds]
        if names==['V03','V04']:
            exe=compile_once('switch',32,log)
            n,reps=(8,1) if args.cpu else (600,5)
            cmd=[exe,data,ds,trace,320 if args.cpu else 1920,180 if args.cpu else 1080,n,reps,sub,transport]
            call(cmd+['fit'],log);synth(sub)
            call(cmd+['check'],log)
            if not args.cpu:call(cmd+['time'],log);score(sub)
            continue
        for r in sel:
            if args.cpu and r['phase']!='check':continue
            kind=r['kind'];sz=int(r['tile_px']);method=r['variant']
            name=r['run_id']
            if Path(name).name!=name:raise ValueError('bad run id')
            prefix=sub/name
            env['ZOOM']=r['zoom']
            width,height,n=(320,180,3) if args.cpu else (int(r['width']),int(r['height']),int(r['frame_count']))
            # CPU test retains the predefined owner vector, without interpreting preview costs.
            common=[data,ds,trace,r['trace'],n,width,height]
            part=home/'partitions'/(ds+'.part') if kind=='kmcache' or method=='km1' else '-'
            if kind=='layout':
                cmd=[compile_once('render',sz,log),*common,*layout[method],part]
            else:cmd=[compile_once('cache',sz,log),*common,part,method]
            print(name,flush=True)
            with prefix.with_suffix('.csv').open('w') as out:
                call(cmd+[r['phase'],prefix,transport],log,out)
            if r['phase']=='time':prefix.with_suffix('.ppm').unlink(missing_ok=True)
        call([sys.executable,'report.py',sub],log)
    with (root/'completed.csv').open('w',newline='') as f:
        if args.cpu:f.write('backend,scope\ncpu,preview_only\n')
        else:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if not args.cpu:aggregate(root)
print('OUTPUT',root)
