#!/usr/bin/env python3
"""Measure the local Metal MLP kernels and fit a latency-aware precision map.

The time model sums the medians of isolated projections at a fixed row count.
It excludes attention, normalization, the draft and acceptance. An estimate is
only a way to choose candidates for a paired whole-model experiment.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys

from bench_projection import compile_probe, measure
from m5_profiles import FIT, ARCH
from score_mlp import BASE, precision_grid, allocate
from tile_mac import LANES

KINDS=("gate","down")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe(packs, library, rows=16, passes=5, layers=12, reps=13):
    """Each pack need only supply an example of some formats.

    Reject V1 strips for Q3. New conversions use the v2 access pattern. Layer
    order and the numerical fit don't affect the dispatch for a given format.
    We keep the manifest hash for every matrix bank that supplied timings.
    """
    from bench_projection import fixtures
    if not (1<=rows<=1024 and 3<=passes<=32 and 1<=layers<=32 and 3<=reps<=256):
        raise ValueError("Expected rows 1–1024, passes 3–32, layers 1–32 and reps 3–256")
    synthetic=not packs
    choices={(k,f):(layers,None) for k in KINDS for f in FIT} if synthetic else {}
    for path in packs:
        path=path if path.exists() else BASE/"models"/path
        meta=json.loads((path/"blood.json").read_text())
        for code,fit in FIT.items():
            if fit.bits==3 and meta.get("layout")!=LANES:continue
            for kind in KINDS:
                try:
                    _,_,_,chosen=fixtures(path,kind,fit.bits,fit.group,layers)
                except ValueError as exc:
                    if str(exc).startswith(f"No {kind} projection with Q"):continue
                    raise
                key=kind,code
                if key not in choices or len(chosen)>choices[key][0]:
                    choices[key]=(len(chosen),path)
    missing=[(k,f) for k in KINDS for f in FIT if (k,f) not in choices]
    if missing:
        keys=", ".join(k+" "+FIT[f].key for k,f in missing)
        raise ValueError(f"Missing measured formats: {keys}. For Q3 use v2 lane packs.")
    rows_seen={k:{f:[] for f in FIT} for k in KINDS}
    fixtures_used={}
    device=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
    pending=list(choices)
    order=random.Random(1634031)
    sha=checksum(library)
    with compile_probe() as bench:
        for i in range(passes):
            order.shuffle(pending)
            for kind,code in pending:
                _,path=choices[kind,code]
                params=FIT[code]
                row=measure(argparse.Namespace(model=path,kind=kind,bits=params.bits,group=params.group,
                     bench=bench,rows=rows,layers=layers,reps=reps,json=True,library=library,
                     control=None,variant=[]))
                if row["shader_sha256"]!=sha:
                    raise ValueError("Metal library changed during calibration")
                key=kind+"-"+code
                result=row.pop("results")[0]
                if key in fixtures_used and fixtures_used[key]!=row:
                    raise ValueError("Projection inputs changed during calibration")
                fixtures_used[key]=row
                rows_seen[kind][code].append(result["ns"])
            print(f"Measured {i+1}/{passes} interleaved passes",file=sys.stderr,flush=True)
    return dict(schema="blood.m5.timings.v1",device=device,rows=rows,shape=list(ARCH),passes=passes,
                fixture="generated-v1" if synthetic else "original-pack",
                shader_sha256=sha,fixtures=fixtures_used,projection_ns=rows_seen)


def workload(terms):
    """Accumulate projection times for a prompt and its verification rounds.

    Calls count dispatches per projection. Keep the raw measurements in the
    receipt. Using different GPUs or shader revisions makes the sum invalid.
    """
    if not 2<=len(terms)<=16:
        raise ValueError("Use 2–16 distinct projection sizes")
    rows=set()
    identity=None
    exposures=[]
    total=0
    for calls,table in terms:
        if type(calls)!=int or not 1<=calls<=1_000_000 or not isinstance(table,dict):
            raise ValueError("Expected 1–1,000,000 calls and a timing table per shape")
        if table.get("schema")!="blood.m5.timings.v1":
            raise ValueError("Use individual Metal timing tables")
        read_costs(table)
        sig=table["device"],table["shader_sha256"],table.get("fixture")
        if identity is not None and sig!=identity:
            raise ValueError("Run the same kernels on the same device and fixture type")
        identity=sig
        n=table["rows"]
        if n in rows:
            raise ValueError(f"Combine the call counts for the {n}-row pass")
        rows.add(n)
        total+=n*calls
        exposures.append(dict(calls=calls,measurement=table))
    return dict(schema="blood.m5.workload.v1",device=identity[0],shader_sha256=identity[1],
                rows=total,shape=list(ARCH),passes_by_size=exposures)


def workload_costs(table):
    parts=table.get("passes_by_size")
    if not isinstance(parts,list) or not 2<=len(parts)<=16 or any(not isinstance(p,dict) for p in parts):
        raise ValueError("Invalid measurement parts")
    terms=[(p.get("calls"),p.get("measurement")) for p in parts]
    header=workload(terms)
    if any(table.get(k)!=header[k] for k in ("rows","device","shader_sha256","shape")):
        raise ValueError("Workload metadata and measured projections disagree")
    data=[(calls,read_costs(t)) for calls,t in terms]
    return {(stage,code):sum(calls*ns[stage,code] for calls,ns in data)
            for stage in KINDS for code in FIT}


def workload_shape(table):
    if table.get("schema")=="blood.m5.workload.v1":
        return [dict(calls=p["calls"],rows=p["measurement"]["rows"]) for p in table["passes_by_size"]]
    return [dict(calls=1,rows=table["rows"])]

def read_costs(table):
    """Accept complete tables only. Never substitute zero for an absent kernel."""
    if isinstance(table,dict) and table.get("schema")=="blood.m5.workload.v1":
        return workload_costs(table)
    if (not isinstance(table,dict) or table.get("schema")!="blood.m5.timings.v1" or
            table.get("shape")!=list(ARCH) or type(table.get("passes"))is not int or
            not 3<=table["passes"]<=32 or type(table.get("rows"))is not int or not 1<=table["rows"]<=1024 or
            not re.fullmatch(r"[a-f0-9]{64}",str(table.get("shader_sha256",""))) or
            not isinstance(table.get("device"),str) or not table["device"]):
        raise ValueError("Incompatible or incomplete Metal timings")
    data=table.get("projection_ns")
    if not isinstance(data,dict) or set(data)!=set(KINDS):
        raise ValueError("Expected gate and down measurements")
    costs={}
    for kind,values in data.items():
        if not isinstance(values,dict) or set(values)!=set(FIT):
            raise ValueError("Measure all precision formats on the same device")
        for code,samples in values.items():
            if (not isinstance(samples,list) or len(samples)!=table["passes"] or
                any(type(x)not in (int,float) or not 0<x<1e9 for x in samples)):
                raise ValueError(f"Invalid {kind}/{code} projection timing")
            costs[kind,code]=statistics.median(samples)
    return costs


def choose_latency(layers, space, allowed_pct, rounds=17):
    """Minimize measured cost subject to a byte cap and a loss tolerance.

    Solve an exact one-resource knapsack at each error price. Every solution
    respects the byte cap. A feasible solution must also satisfy the original
    calibration constraint. The dual supplies a lower bound on the runtime
    estimate, even when the discrete problem has an unsupported Pareto point.
    """
    if type(allowed_pct)not in (int,float) or not 0<=allowed_pct<=100:
        raise ValueError("Extra calibration loss must be between 0 and 100 percent")
    if not layers or any(not opts for opts in layers):
        raise ValueError("Empty precision grid")
    for opts in layers:
        for part in opts:
            if type(part.get("ns"))not in (int,float) or not 0 < part["ns"] < math.inf:
                raise ValueError("Bad measured projection cost")
    def cost(route):return sum(v["ns"] for v in route)
    def error(route):return sum(v["error"] for v in route)

    best=allocate(layers,space)["choices"]
    base_time=cost(best)
    base_loss=error(best)
    limit=base_loss*(1+allowed_pct/100)
    lower=0.
    def candidate(price):
        nonlocal best,lower
        priced=[
            [dict(bytes=x["bytes"], error=x["ns"]+price*x["error"],original=x) for x in items]
            for items in layers]
        route=[v["original"] for v in allocate(priced,space)["choices"]]
        elapsed=cost(route)
        loss=error(route)
        lower=max(lower,elapsed+price*(loss-limit))
        if loss>limit:
            return False
        if (elapsed,loss)<(cost(best),error(best)):best=route
        return True

    if not candidate(0.):
        low=0.
        high=base_time/max(base_loss,1e-15)
        for _ in range(30):
            if candidate(high):break
            low=high
            high*=2
        for _ in range(rounds):
            if cost(best)-lower<100:break
            price=(low+high)*.5
            if candidate(price):high=price
            else:low=price
    return dict(mlp_bytes=sum(step["bytes"]for step in best),choices=best,
                mean_relative_error=error(best)/len(layers),
                estimate=dict(reference_mlp_ns=base_time,mlp_ns=cost(best),
                    reference_error=base_loss/len(layers),allowed_error_pct=allowed_pct,
                    lower_bound_ns=min(cost(best),lower)))


def metal_budget(gb,table,allowed_pct,losses=None):
    calibration,grid,fixed,capacity=precision_grid(gb,losses)
    latency=read_costs(table)
    lookup={(v.bits,v.group):k for k,v in FIT.items()}
    def code(proj):
        return lookup[proj["bits"],proj["group"]]
    for layer in grid:
        for entry in layer:
            entry["ns"]=sum(latency[k,code(entry[k])]for k in KINDS)
    out=choose_latency(grid,capacity,allowed_pct)
    digest=hashlib.sha256(json.dumps(table,sort_keys=True,allow_nan=False).encode()).hexdigest()
    out["estimate"].update(device=table["device"],rows=table["rows"],profile_sha256=digest,
                           shader_sha256=table["shader_sha256"])
    out["estimate"]["workload"]=workload_shape(table)
    return dict(schema="blood.mlp-plan.v1",**{k:calibration[k]for k in
                ("source","revision","samples","calibration_sha256")},
                fixed_bytes=fixed,budget_gb=gb,tensor_bytes=fixed+out["mlp_bytes"],**out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_subparsers(dest="mode",required=True)
    capture=mode.add_parser("record",help="Measure existing M5 packs with the current Metal kernels")
    capture.add_argument("packs",type=Path,nargs="*",help="Optional local fitted checkpoints with all formats. With no packs, use seeded input matrices.")
    capture.add_argument("--library",type=Path,required=True)
    capture.add_argument("--rows",type=int,default=16)
    capture.add_argument("--passes",type=int,default=5)
    capture.add_argument("--layers",type=int,default=12)
    capture.add_argument("--reps",type=int,default=13)
    mix=mode.add_parser("mix",help="Combine measured shapes, e.g. 2 x 256-row prefill and 12 x 16-row verifier")
    mix.add_argument("--part",nargs=2,action="append",metavar=("CALLS","PROFILE"),required=True)
    plan=mode.add_parser("plan",help="Fit precision to this Metal profile and the BF16 loss table")
    plan.add_argument("timings",type=Path)
    plan.add_argument("--budget-gb",type=float,required=True)
    plan.add_argument("--extra-error-pct",type=float,required=True,help="Relative increase allowed in MLP calibration MSE")
    plan.add_argument("--losses",type=Path)
    for p in (capture,mix,plan):p.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    try:
        if args.out.exists():raise FileExistsError(f"Choose a new report path: {args.out}")
        if args.mode=="record":
            doc=observe(args.packs,args.library,args.rows,args.passes,args.layers,args.reps)
            read_costs(doc)
        elif args.mode=="mix":
            doc=workload([(int(times),json.loads(Path(file).read_bytes())) for times,file in args.part])
        else:
            doc=metal_budget(args.budget_gb,json.loads(args.timings.read_text()),args.extra_error_pct,args.losses)
            print(f'{doc["tensor_bytes"]/1e9:.4f} GB · MLP relative MSE {doc["mean_relative_error"]:.7f}')
            e=doc["estimate"]
            which=" + ".join(f"{part['calls']} × {part['rows']}"for part in e["workload"])
            print(f'{e["device"]} · {which} rows · MLP estimate '
                  f'{e["reference_mlp_ns"]/1e6:.3f} → {e["mlp_ns"]/1e6:.3f} ms')
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x")as f:
            json.dump(doc,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
    except (KeyError,OSError,TypeError,ValueError,subprocess.CalledProcessError)as err:
        parser.error(str(err))


if __name__=="__main__":
    main()
