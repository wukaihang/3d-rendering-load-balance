"""Recompute the V-series measurements from raw records. Python 3.10+."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from itertools import product, accumulate
from pathlib import Path
from statistics import median, quantiles


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="NA", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(seq, q=.95):
    return sorted(seq)[math.ceil(len(seq)*q)-1]


def same(row, values):
    for k, v in values.items():
        require(math.isclose(float(row[k]), v, abs_tol=1e-8), (k, row[k], v))


def audit_switch(path, trace):
    raw = read(path/"pair_times.csv")
    cells = defaultdict(list)
    seen = set()
    for r in raw:
        key = tuple(int(r[k]) for k in ("previous", "state", "layout"))
        seen.add((int(r["rep"]), *key))
        t = float(r["ms"])
        require(math.isfinite(t) and t > 0, r)
        cells[key].append(t)
    require(len(raw) == 640 and seen == set(product(range(5), range(4), range(8), range(4))), path)
    cost = {k: round(median(v)*1e6) for k, v in cells.items()}
    policy = {}
    for line in (path/"policies.txt").read_text().splitlines():
        name, *vals = line.split()
        policy[name] = list(map(int, vals))
        require(len(vals) == 32 and set(policy[name]) <= set(range(4)), name)
    model = json.loads((path/"model.json").read_text())
    sep = json.loads((path/"separation.json").read_text())
    require(set(model["policies"]) == set(policy) and len(policy) == 8, path)
    online = defaultdict(list)
    for phase in ("check", "time"):
        data = read(path/(phase+"_online.csv"))
        require(len(data) == (4800 if phase == "check" else 24000), path)
        for r in data:
            require(r["phase"] == phase, r)
            online[r["policy"], int(r["rep"])].append(r)
    comparison = read(path/"comparison.csv")
    require(len(comparison) == 40, path)
    comp = {(r["policy"], int(r["rep"])): r for r in comparison}
    states = [int(x["action"].removeprefix("state")) for x in trace]
    dp = {0:0}
    for s in states:
        dp = {q:min(v+cost[a,s,q] for a,v in dp.items()) for q in range(4)}
    for (name, rep), rows in online.items():
        a = own = switches = 0
        for s, row in zip(states, rows, strict=True):
            q = policy[name][8*a+s]
            require((s, a, q) == tuple(int(row[x]) for x in ("state","previous","layout")), row)
            switches += int(q != a)
            own += cost[a,s,q]
            a = q
        if rep:
            p = model["policies"][name]
            gap = own-min(dp.values())
            bound = 600*p["rho"] + p["transient"]
            require(0 <= gap <= bound+1e-4, name)
            times = [float(x["ms"]) for x in rows]
            same(comp[name,rep], dict(switches=switches, model_regret_ms=gap/1e6,
                 model_bound_ms=bound/1e6, observed_p95_ms=pct(times), observed_total_ms=sum(times)))
    margins = [min(cost[a,s,q] for q in range(1,4))-cost[a,s,0]
               for a,s in product(range(4),range(8))]
    info = dict(dataset=path.name, transitions=len(raw), distinct_tables=model["tables"],
                single_best=sum(x>0 for x in margins), min_lead_ms=min(margins)/1e6,
                same_as_single=" ".join(k for k,v in policy.items() if v == [0]*32),
                cycle_rho_ns=model["policies"]["cycle"]["rho"],
                solver=sep["status"], solver_rho_ns=sep["rho_ns"])
    return online, cost, info


def verify(home, out, partial):
    runs = read(home/"runs.csv")
    require(len(runs) == len({x["run_id"] for x in runs}) == 490, "manifest")
    traces = defaultdict(list)
    for x in read(home/"trace.csv"):
        traces[x["dataset"], x["trace"]].append(x)
    log = (home/"logs/run.log").read_text().splitlines()
    accepted = [home/"results"/Path(x.split()[-1]).name for x in log if " ACCEPT " in x]
    require(accepted and len(set(accepted)) == len(accepted), "No accepted batches or duplicated paths")
    if not partial:
        require(len(accepted) == 8 and log[-1].endswith("EXIT 0"), "execution incomplete")
    probes = list((home/"results").glob("*_probe_*/links.csv"))
    require(len(probes) == 1, "probe")
    links = read(probes[0])
    require(len(links) == 12 and all(x["peer_enabled_count"] == "0" for x in links), "probe paths")
    uuids = re.findall(r"GPU-[0-9a-f-]{36}", (probes[0].parent/"system.txt").read_text())
    require(len(set(uuids)) == 4, "probe UUIDs")
    checked, timed, pairs, switches, events, ledger, cache_pairs = [], [], [], [], [], [], []
    ids = set()
    signatures = {}
    for root in accepted:
        records = read(root/"completed.csv")
        batches = {x["batch"] for x in records}
        require(records == [x for x in runs if x["batch"] in batches], root)
        batchlog = (root/"batch.log").read_text()
        require(f"manifest {sha(home/'runs.csv')} trace {sha(home/'trace.csv')}" in batchlog, root)
        require(re.findall(r"GPU-[0-9a-f-]{36}",batchlog) == uuids, root)
        require("-arch=sm_89 --fmad=false" in batchlog and "P2P enabled" not in batchlog and
                all(f"GPU {i} -> 0: host staged" in batchlog for i in range(1,4)),root)
        for name, digest in re.findall(r"^([\w.]+) ([0-9a-f]{64})$", batchlog,re.M):
            require(sha(home/name) == digest, name)
        if batches <= {"V01","V02"}:
            require(re.findall(r"^zoom=(\d+)$",batchlog,re.M) == [r["zoom"] for r in records],root)
        rollup = read(root/"replays.csv")
        by_id = {r["run_id"]:r for r in rollup}
        require(len(by_id) == len(rollup) == sum(r["phase"]=="time" for r in records), root)
        online = {}
        costs = {}
        if "V03" in batches:
            for ds in ["R1","R2"]:
                online[ds],costs[ds],info = audit_switch(root/ds,traces[ds,"W7"])
                switches.append(info)
        groups = defaultdict(dict)
        for r in records:
            name, b, d, tr, m, phase = (r[k] for k in ("run_id","batch","dataset","trace","variant","phase"))
            require(name not in ids, name)
            ids.add(name)
            ledger.append(dict(**r, directory=root.name, verified=1))
            if phase == "fit":
                require(b=="V03" and r["frame_count"]=="256", name)
                continue
            rep = int(r["repeat_id"])
            tile = int(r["tile_px"])
            key = b,d,tr,str(tile),r["zoom"]
            rows = online[d][m,rep] if b=="V04" else read(root/d/(name+".csv"))
            require(len(rows)==int(r["frame_count"])==600 and
                    all(int(x["frame"])==i for i,x in enumerate(rows)),name)
            require(all(x["wrong_pixels"]==("0" if phase=="check" and m!="single" else "NA") for x in rows),name)
            if b!="V04":
                require(all(x["backend"]=="cuda" and x["mode"]==phase and x["dataset"]==d and x["trace"]==tr
                            and x["width"]=="1920" and x["height"]=="1080" and x.get("method",m)==m
                            and int(x.get("tile",tile))==tile and x["action"]==t["action"]
                            for x,t in zip(rows,traces[d,tr],strict=True)), name)
            if r["kind"]=="layout":
                ng = int(r["gpu_count"])
                bands = {"screen4":4,"island22":2}.get(m,1)
                require(all(int(x["gpus"])==ng and int(x["bands"])==bands and
                        int(x["planned_remote_bytes"])==1920*1080*12*(ng-1)//bands for x in rows),name)
            cache = r["kind"] in ("cache","kmcache")
            def total(k):
                return sum(int(x[k]) for x in rows if x[k]!="NA")
            if cache:
                nt = math.ceil(1920/tile)*math.ceil(1080/tile)
                require(all(int(x["tiles"])==nt and 0<=int(x["reused"])<=nt and
                            int(x["payload_B"])==int(x["packets"])*(tile*tile*12+8) and
                            int(x["control_B"])==12+(3*nt if m!="H1" else 0) for x in rows),name)
                sign = [tuple(x[f] for f in ("anchor","reused","packets","payload_B","control_B","root_metadata_B")) for x in rows]
                if not rep:
                    signatures[key,m]=sign
                require(signatures[key,m]==sign,name)
            if phase=="check":
                item = dict(run_id=name,batch=b,dataset=d,trace=tr,method=m,tile_px=tile,frames=len(rows),
                            wrong_pixels=total("wrong_pixels") if m!="single" else "NA")
                if cache and m!="H1":
                    active = [x for x in rows if x["anchor"]=="0"]
                    require(active and all(x["false_accept"]=="0" and int(x["false_reject"])>=0
                            and (m!="C1" or x["false_reject"]=="0") for x in active),name)
                    item.update(anchor_frames=total("anchor"), audited_tiles=len(active)*nt,
                                reused=total("reused"), false_accept=total("false_accept"), false_reject=total("false_reject"))
                checked.append(item)
                continue
            t = [float(x.get("ms",x.get("draw_to_ready_ms"))) for x in rows]
            require(all(math.isfinite(v) and v>0 for v in t),name)
            stats = dict(frames=len(t),p50_ms=pct(t,.5),p95_ms=pct(t),total_ms=sum(t),first_ms=t[0],max_ms=max(t),
                         over30_pct=100*sum(v>1000/30 for v in t)/600,over60_pct=100*sum(v>1000/60 for v in t)/600)
            if cache:
                stats.update(logical_B=total("payload_B")+total("control_B"),root_metadata_B=total("root_metadata_B"),
                             reused=total("reused"),build_ms=sum(float(x["build_ms"]) for x in rows))
            elif b!="V04":
                stats.update(planned_B=total("planned_remote_bytes"))
            same(by_id[name],stats)
            extra = dict(max_frame=t.index(max(t)))
            if b=="V04":
                err = [abs(ms-costs[d][int(x["previous"]),int(x["state"]),int(x["layout"])]/1e6)
                       for ms,x in zip(t,rows)]
                extra.update(abs_error_p95_ms=pct(err),abs_error_p50_ms=pct(err,.5))
            if cache:
                extra.update(anchors=total("anchor"),packets=total("packets"),payload_B=total("payload_B"),
                             control_B=total("control_B"))
            item = dict(by_id[name], **extra)
            timed.append(item)
            groups[key,m][rep] = (item,t)
            strata = defaultdict(list)
            for i,desc in enumerate(traces[d,tr]):
                strata["action",desc["action"]].append(i)
                if tr=="W6":
                    strata["normal",desc["normal_xyz"]].append(i)
                if tr in ("W5","W6"):
                    strata["segment",desc["segment"]].append(i)
            for (dim,label),ix in strata.items():
                ev = [t[j] for j in ix]
                events.append(dict(run_id=name,dimension=dim,label=label,frames=len(ix),p95_ms=pct(ev),total_ms=sum(ev),
                        logical_B=sum(int(rows[j]["payload_B"])+int(rows[j]["control_B"]) for j in ix) if cache else "NA"))
        for key,m in list(groups):
            if key[0]=="V05" and m=="C1":
                require(signatures[key,"C1"]==signatures[key,"C0"],key)
            if m!="C1":
                continue
            flags = [int(x[0]) for x in signatures[key,"C1"]]
            require(flags == [int(x[0]) for x in signatures[key,"C0"]],key)
            for ref in ("H1","C0"):
                for rep in range(1,6):
                    c1,tc = groups[key,m][rep]
                    baseline,tb = groups[key,ref][rep]
                    for label,flag in (("all",None),("anchor",1),("non_anchor",0)):
                        ix = [i for i,f in enumerate(flags) if flag is None or f == flag]
                        cm,rm = [tc[i] for i in ix],[tb[i] for i in ix]
                        def logical(method):
                            return sum(int(signatures[key,method][i][3])+int(signatures[key,method][i][4]) for i in ix)
                        cache_pairs.append(dict(run_id=c1["run_id"],reference=ref,rep=rep,
                            c1_frame_group=label,frames=len(ix),c1_logical_B=logical(m),ref_logical_B=logical(ref),
                            delta_p95_ms=pct(cm)-pct(rm),delta_total_ms=sum(cm)-sum(rm),
                            delta_p95_pct=100*(pct(cm)/pct(rm)-1),delta_total_pct=100*(sum(cm)/sum(rm)-1)))
        comparisons = read(root/"paired.csv")
        require(len(comparisons)==len(groups),root)
        counted = set()
        for row in comparisons:
            key = tuple(row[k] for k in ("batch","dataset","trace","tile_px","zoom"))
            m = row["method"]
            ref = "single" if key[0] in ("V01","V02") else "greedy" if key[0]=="V04" else "H1"
            require(row["reference"]==ref and (key,m) not in counted,key)
            counted.add((key,m))
            a,z = groups[key,m],groups[key,ref]
            require(set(a)==set(z)==set(range(1,6)), key)
            def vals(col, group):
                return [float(group[i][0][col]) for i in range(1,6)]
            def delta(col):
                return [v-u for v,u in zip(vals(col,a),vals(col,z))]
            dp = delta("p95_ms")
            q1,mid,q3 = quantiles(dp,n=4,method="inclusive")
            same(row,dict(median_p95_ms=median(vals("p95_ms",a)),delta_p95_ms=mid,delta_p95_q1_ms=q1,
                          delta_p95_q3_ms=q3,delta_total_ms=median(delta("total_ms"))))
            v = dict(row)
            for col in ("total_ms","first_ms","max_ms","logical_B","build_ms","anchors","abs_error_p95_ms"):
                if col in a[1][0]:
                    v["median_"+col]=median(vals(col,a))
            v["p95_wins"] = sum(x<0 for x in dp)
            v["total_wins"] = sum(x<0 for x in delta("total_ms"))
            v["speedup_total"] = median(u/w for u,w in zip(vals("total_ms",z),vals("total_ms",a)))
            if "logical_B" in a[1][0]:
                v["logical_saving_pct"] = 100*(1-vals("logical_B",a)[0]/vals("logical_B",z)[0])
                if m!=ref:
                    for i in a:
                        cum = accumulate(x-y for x,y in zip(a[i][1],z[i][1]))
                        last = max((j for j,x in enumerate(cum,1) if x>0),default=0)
                        a[i][0]["payback_frame_1based"] = last+1 if last<600 else "unrecovered"
            pairs.append(v)
        print(root.name,len(records),"verified")
    if not partial:
        require(ids=={r["run_id"] for r in runs} and len(timed)==400 and len(checked)==80
                and len(pairs)==80 and len(switches)==2 and sum(int(r["frame_count"]) for r in ledger)==290560,
                "coverage incomplete")
    out.mkdir(exist_ok=True,parents=True)
    for dest,table in (("coverage",ledger),("checks",checked),("replays",timed),("paired",pairs),
                       ("switch",switches),("strata",events),("cache_pairs",cache_pairs)):
        if table:
            write(out/(dest+".csv"),table)
    print(Counter(x["phase"] for x in ledger),len(ids),"logical replays")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home",type=Path,help="Extracted raw experiment directory")
    p.add_argument("output",type=Path)
    p.add_argument("--partial",action="store_true",help="Verify only completed batches")
    args = p.parse_args()
    verify(args.home,args.output,args.partial)
