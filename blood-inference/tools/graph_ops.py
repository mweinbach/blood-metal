#!/usr/bin/env python3
"""Inspect Blood decode plans and generate a matching kernel declaration and stub.

The installed executable owns the registry. Nothing here edits a live graph,
opens a checkpoint or submits work to Metal. Use audit-kernels after compiling.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = {"read": "Read", "write": "Write", "read-write": "ReadWrite",
          "affine": "Affine", "dense": "Dense", "vector": "Vector"}
SCALARS = ("uint", "int", "float", "bfloat", "half", "ushort", "uchar")


def expect(ok, message):
    if not ok:
        raise ValueError(message)


def registry(exe):
    run = subprocess.run([str(exe.resolve()), "kernels"], cwd=ROOT, capture_output=True,
                         text=True, timeout=30, check=True)
    return json.loads(run.stdout)


def matching(specs, op):
    signature = [LAYOUT[b.get("access", b.get("layout"))] for b in op["bindings"]]
    for spec in specs:
        if (spec["name"] == op["kernel"] and signature == spec["signature"]
                and len(op["constants"]) == spec["words"] and spec["threads"] in (0, op["threads"])):
            return spec
    raise ValueError(f"{op['kernel']} {signature} has no matching kernel signature")


def overlay(ranges, lo, hi, edges, current):
    """Subtract a new output view. Keep the producer of each surviving byte range."""
    result = []
    for a, b, owner in ranges:
        if b <= lo or a >= hi:
            result.append((a, b, owner))
        else:
            if owner is not None and owner != current:
                edges.add(owner)
            if a < lo:
                result.append((a, lo, owner))
            if b > hi:
                result.append((hi, b, owner))
    return result


def verify(plan, specs):
    """Independently reconstruct dependencies from the exported binding ranges.

    Readers observe the pre-dispatch state. Subsequent writes retain the last
    writer and all outstanding readers of the overwritten bytes as predecessors.
    """
    expect(plan["schema"] == "blood.decode.v1", "expected a Blood decode plan")
    expect(plan["slots"] and plan["ops"], "empty plan")
    slots = plan["slots"]
    written, readers = [], []
    for idx, slot in enumerate(slots):
        expect(slot["id"] == idx and slot["bytes"] > 0, f"bad allocation {idx}")
        written.append([(0, slot["bytes"], None)] if slot["external"] else [])
        readers.append([])
    for idx, op in enumerate(plan["ops"]):
        def check(ok, why):
            expect(ok, f"#{idx} {op['kernel']} ({op['stage']}): {why}")

        check(op["id"] == idx, "non-sequential ID")
        check(len(op["grid"]) == 2 and min(op["grid"]) > 0, "empty grid")
        check(0 < op["threads"] <= 1024 and not op["threads"] % 32, "invalid thread count")
        spec = matching(specs, op)
        deps, order, views = set(), set(), []
        cursor = 0
        for b, field in zip(op["bindings"], spec["signature"]):
            count = 2 if field == "Affine" else 1
            check(b["metal_slot"] == cursor and b["metal_count"] == count,
                  f"expected {count} argument(s) starting at Metal index {cursor}")
            cursor += count
            if field in ("Affine", "Vector", "Dense"):
                planes, n, k = b["shape"]
                parent, first = b["parent_rows"], b["first_row"]
                check(b["source"] in (0, 1) and b["matrix"] and min(planes, n, k) > 0,
                      "invalid model binding")
                check(planes == 1 or field == "Dense", "planes require a dense weight")
                check((first == parent == 0) or
                      (field == "Affine" and first >= 0 and first + n <= parent), "invalid row slice")
                if op["weight_bytes"]:
                    check(b["weight_offset"] >= 0, "unresolved matrix")
                    if count == 2:
                        check(b["affine_offset"] >= 0 and b["weight_offset"] != b["affine_offset"],
                              "unresolved affine scales")
                continue
            key, lo = b["slot"], b["offset"]
            hi = lo + b["bytes"]
            check(0 <= key < len(slots) and 0 <= lo < hi <= slots[key]["bytes"]
                  and not lo % 4, "allocation view out of bounds")
            views.append((field, key, lo, hi))
            if field != "Write":
                covered = 0
                for a, z, owner in written[key]:
                    overlap = min(hi, z) - max(lo, a)
                    if overlap > 0:
                        covered += overlap
                        if owner is not None:
                            deps.add(owner)
                check(covered == hi - lo, f"uninitialized input in slot {key} [{lo}:{hi}]")
        check(cursor + bool(spec["words"]) <= 7, "control buffer collision")
        check(op["buffer_count"] == cursor, "wrong Metal argument count")
        check(op["constants_slot"] == (cursor if spec["words"] else None), "wrong constants slot")
        for field, key, lo, hi in views:
            if field == "Read":
                readers[key].append((lo, hi, idx))
            else:
                written[key] = overlay(written[key], lo, hi, order, idx)
                readers[key] = overlay(readers[key], lo, hi, order, idx)
                written[key].append((lo, hi, idx))
        for name, edges in (("dependencies", deps), ("order_after", order - deps)):
            check(len(edges) == len(op[name]) and edges == set(op[name]),
                  f"{name} {op[name]} expected {sorted(edges)}")
    return len(plan["ops"])


def fusion_sites(plan, specs):
    """List adjacent, full scratch edges that a fusion pass could remove.

    Use value edges after checking their ranges against the live registry.
    A write followed by a read of a slice, two readers or an in-place view
    is deliberately excluded. Only structural candidates are reported. The
    tile mapping, true scalar types and numerical boundaries need a human
    decision. Byte counts describe the binding ranges, not device counters.
    """
    verify(plan, specs)
    ops = plan["ops"]
    users = [set() for _ in ops]
    for op in ops:
        for dep in op["dependencies"]:
            users[dep].add(op["id"])
    sites = []
    for left, right in zip(ops, ops[1:]):
        a, b = left["id"], right["id"]
        if users[a] != {b} or left["layer"] != right["layer"]:
            continue
        for w in left["bindings"]:
            if w.get("access") != "write":
                continue
            slot = w["slot"]
            if plan["slots"][slot]["external"]:
                continue
            def aliases(op):
                return [v for v in op["bindings"] if v.get("slot") == slot]
            targets = aliases(right)
            if len(aliases(left)) != 1 or len(targets) != 1:
                continue
            read = targets[0]
            if read["access"] != "read" or (read["offset"],read["bytes"]) != (w["offset"],w["bytes"]):
                continue
            # A dispatch with two removable edges receives one outline.
            if sites and sites[-1]["producer"] == a:
                sites[-1]["links"].append((w, read))
            else:
                sites.append(dict(producer=a, consumer=b, links=[(w,read)]))
    result = []
    for entry in sites:
        x, y = ops[entry["producer"]], ops[entry["consumer"]]
        links = entry["links"]
        keep = []
        for name, op in (("a",x),("b",y)):
            for k, arg in enumerate(op["bindings"]):
                if any(arg is t for link in links for t in link):
                    continue
                layout = arg.get("access", arg.get("layout"))
                keep.append((name+"_"+str(k),layout,arg["metal_count"]))
        words = len(x["constants"]) + len(y["constants"])
        slots = sum(c for _,_,c in keep) + int(words!=0)
        # Do not merge equal offsets, constants, or matrix arguments here.
        # They might differ across layers, even when equal in one trace.
        ms = (x["gpu_ns"] + y["gpu_ns"])/1e6 if x.get("gpu_ns") is not None and y.get("gpu_ns") is not None else None
        result.append(dict(producer=x["id"], consumer=y["id"], layer=x["layer"],
                           kernels=[x["kernel"],y["kernel"]], stages=[x["stage"],y["stage"]],
                           views=[dict(slot=u["slot"],label=plan["slots"][u["slot"]]["label"],
                                       offset=u["offset"],size=u["bytes"]) for u,_ in links],
                           pair_counter_ms=ms, binding_bytes=2*sum(u["bytes"] for u,_ in links),
                           parameters=[f"{name}:{kind}" for name,kind,_ in keep],
                           words=words, metal_slots=slots, fits_direct=slots<=7 and words<=1024,
                           threads=[x["threads"], y["threads"]], grids=[x["grid"],y["grid"]],
                           control=matching(specs,x)["control"] or matching(specs,y)["control"]))
    return result


def fusion_groups(sites):
    """Different quant layouts or argument contracts must not share a recipe."""
    groups = {}
    for site in sites:
        key = (tuple(site["kernels"]),tuple(site["stages"]),tuple(site["parameters"]),
               site["control"],site["words"],tuple(site["threads"]))
        item = groups.setdefault(key,dict(kernels=site["kernels"],stages=site["stages"],
            example=site["producer"], pairs=0, binding_bytes=0, pair_counter_ms=0.0,
            fits_direct=site["fits_direct"], metal_slots=site["metal_slots"]))
        item["pairs"] += 1
        item["binding_bytes"] += site["binding_bytes"]
        if site["pair_counter_ms"] is None:
            item["pair_counter_ms"] = None
        elif item["pair_counter_ms"] is not None:
            item["pair_counter_ms"] += site["pair_counter_ms"]
    return sorted(groups.values(), key=lambda v:(-v["binding_bytes"],v["example"]))


def fusion_boilerplate(site, name):
    """Convert both signatures with the private scratch edge omitted."""
    expect(site["fits_direct"], "External arguments exceed the reserved Metal slots or constant limit")
    blood, metal = scaffold(name, site["parameters"], site["words"], site["threads"][0], site["control"])
    sources = " + ".join(site["kernels"])
    header = (f"// Candidate #{site['producer']} and #{site['consumer']}: {sources}\n"
              f"// Original grids {site['grids']}, threadgroup widths {site['threads']}.\n"
              "// Reconcile grid and scalar types. Constants are concatenated in producer-first order.\n"
              "// Keep only if every downstream value and ordering edge is preserved.\n")
    return header+blood, header+metal


def show_fusions(groups, count):
    print("Full-view, single-reader edges. Logical bytes include the intermediate store and load.")
    print("Pair time is the sum of serialized counters. Reprofile the optimized graph to measure any gain.")
    print("  Start    Pairs    View MB    Pair ms    Slots  Stages")
    for row in groups[:count]:
        idx = row["example"]
        ms = "—" if row["pair_counter_ms"] is None else f"{row['pair_counter_ms']:.3f}"
        mark = "" if row["fits_direct"] else " (requires repacking)"
        print(f"  #{idx:<6} {row['pairs']:>5} {row['binding_bytes']/1e6:>10.2f} {ms:>10} "
              f"{row['metal_slots']:>8}  {' + '.join(row['stages'])}{mark}")
    if not groups:
        print("No adjacent private scratch pairs found.")


def explain(plan, idx, specs):
    expect(0 <= idx < len(plan["ops"]), "dispatch ID out of range")
    op = plan["ops"][idx]
    spec = matching(specs, op)
    print(f"#{idx} {op['stage']} · {op['kernel']} · layer {op['layer']} · {op['grid']} × {op['threads']}")
    print(f"   inputs {op['dependencies']}   ordering {op['order_after']}")
    for b in op["bindings"]:
        slot = b["metal_slot"]
        if "slot" in b:
            s = plan["slots"][b["slot"]]
            print(f"   [{slot}] {b['access']} {s['label']} [{b['offset']}:{b['offset'] + b['bytes']}]")
        else:
            source = ("target", "assistant")[b["source"]]
            offset = "" if "weight_offset" not in b else f" at {b['weight_offset']}"
            print(f"   [{slot}] {b['layout']} {source}.{b['matrix']}{offset} {b['shape']}")
            if b["metal_count"] == 2:
                print(f"   [{slot+1}] affine pairs" +
                      (f" at {b['affine_offset']}" if "affine_offset" in b else ""))
    if spec["words"]:
        print(f"   [{op['constants_slot']}] constants {op['constants']}")
    if spec["control"]:
        print("   [7] read-only round control")


def plan_metrics(plan, by):
    """Summarize materialized work. Traffic counts logical weight reads, not DRAM."""
    replay = plan["replay_ns"]
    timed = replay is not None
    if timed:
        expect(type(replay) is int and replay>0 and type(plan["counter_hz"]) is int
               and plan["counter_hz"]>0, "invalid replay or sampling frequency")
    else:
        expect(plan["counter_hz"] is None, "unexpected counter frequency on a static plan")
    groups = defaultdict(Counter)
    dispatch = 0
    for op in plan["ops"]:
        ns = op["gpu_ns"]
        expect((ns is not None) == timed, "partial profile")
        if timed:
            expect(type(ns) is int and ns>=0, "invalid GPU counter")
            dispatch += ns
        label = str(op[by])
        groups[label].update(calls=1, ns=ns or 0, weights=op["weight_bytes"],
                             edges=len(op["dependencies"]), hazards=len(op["order_after"]))
    totals = dict(replay_ns=replay,serialized_ns=dispatch if timed else None,
                  scratch_bytes=plan["scratch_bytes"],state_bytes=plan["state_bytes"],
                  weight_bytes=sum(g["weights"] for g in groups.values()),
                  calls=len(plan["ops"]),kernels=len({op["kernel"] for op in plan["ops"]}),
                  dependencies=sum(g["edges"] for g in groups.values()),
                  order_edges=sum(g["hazards"] for g in groups.values()))
    return totals, groups


def compare_graphs(left, right, by="stage", timings=True):
    """Compare verified plans, including fused or split stages with different lengths."""
    geometry=("name","rows","prior_tokens","context_rows","capacity")
    for field in geometry:
        if left[field] != right[field]:
            raise ValueError(f"Unmatched workload: {field} {left[field]!r} vs {right[field]!r}")
    a, x = plan_metrics(left, by)
    b, y = plan_metrics(right, by)
    measured=timings and a["replay_ns"] is not None and b["replay_ns"] is not None
    if measured:
        expect(left["counter_hz"]==right["counter_hz"],"different counter frequencies")
    def change(p,q):
        return dict(before=p,after=q,delta=q-p if p is not None and q is not None else None)
    shape={k:left[k] for k in geometry}
    totals={k:change(a[k],b[k]) for k in a}
    grid=[]
    for name in sorted(x.keys()|y.keys()):
        entry={"name":name}
        for field in ("calls","weights","edges","hazards","ns"):
            if field=="ns" and not measured:
                continue
            entry[field]=change(x[name][field],y[name][field])
        grid.append(entry)
    if not measured:
        for k in ("replay_ns","serialized_ns"):
            totals[k]["delta"]=None
    grid.sort(key=lambda d: (-abs(d["ns"]["delta"] if measured else d["weights"]["delta"]),
                            -abs(d["calls"]["delta"]),d["name"]))
    return dict(schema="blood.decode.delta.v1",workload=shape,measured=measured,group_by=by,
                metrics=totals,groups=grid,
                kernels_added=sorted({s["kernel"]for s in right["ops"]}-{s["kernel"]for s in left["ops"]}),
                kernels_removed=sorted({s["kernel"]for s in left["ops"]}-{s["kernel"]for s in right["ops"]}))


def show_delta(diff,limit):
    shape=diff["workload"]
    print(f"{shape['name']} · {shape['prior_tokens']} cached · {shape['rows']} rows")
    for key,fmt,units in (("calls",1,""),("kernels",1,""),("weight_bytes",1e6,"MB"),
                          ("scratch_bytes",1e6,"MB"),("dependencies",1,""),("order_edges",1,""),
                          ("replay_ns",1e6,"ms"),("serialized_ns",1e6,"ms")):
        pair=diff["metrics"][key]
        if pair["delta"] is None:continue
        a,b,d=(pair[k] for k in ("before","after","delta"))
        if units:
            print(f"{key:18s} {a/fmt:11.3f} → {b/fmt:11.3f}   {d/fmt:+11.3f} {units}")
        else:
            print(f"{key:18s} {a:11} → {b:11}   {d:+11}")
    for field in ("kernels_added","kernels_removed"):
        if diff[field]:
            print(field.replace("_"," ").capitalize()+": "+", ".join(diff[field]))
    if diff["measured"]:
        print("Timing uses candidate minus baseline. Serialized dispatch measurements are separate from replay.")
    else:
        print("Showing static differences only. Two measured profiles are required to compare GPU time.")
    print(f"{diff['group_by'].title():34} {'Δ calls':>9} {'Δ MB':>11} {'Δ GPU ms':>11} {'Δ edges':>10}")
    for g in diff["groups"][:limit]:
        ns=f"{g['ns']['delta']/1e6:+.3f}" if "ns" in g else "—"
        print(f"{g['name']:34} {g['calls']['delta']:+9d} {g['weights']['delta']/1e6:+11.2f} "
              f"{ns:>11} {g['edges']['delta']+g['hazards']['delta']:+10d}")


def prompt_series(plans, by="stage"):
    """Group like replays. Only new query rows contribute to the rate.

    A complete, uninstrumented graph replay sets the denominator. Dispatch
    percentages use only serialized samples from the same capture. Aggregate
    individual sample shares before taking the median across captures.
    """
    from statistics import median
    groups=defaultdict(list)
    for plan in plans:
        rows,prior,cap=plan["rows"],plan["prior_tokens"],plan["capacity"]
        expect(plan["name"].endswith((" prefill"," ingest")) and plan["context_rows"]==0
               and all(type(x) is int for x in (rows,prior,cap))
               and rows>1 and 0<=prior<=cap-rows, "expected a valid target prefill graph")
        totals,bins=plan_metrics(plan,by)
        ns=totals["serialized_ns"]
        expect(ns is not None and ns>0, "prefill requires measured GPU counters")
        # A weight pack, fusion, or a schedule change gets a separate row.
        # All kernel names/launches are part of the grouping key.
        shape=dict(name=plan["name"],rows=rows,prior_tokens=prior,capacity=cap,
                   tiled_attention=plan.get("tiled_attention",False),
                   weights=totals["weight_bytes"],dispatches=totals["calls"],
                   scratch=totals["scratch_bytes"],state=totals["state_bytes"])
        schedule=[(op["kernel"],op["stage"],op["threads"],op["grid"],op["weight_bytes"])
                  for op in plan["ops"]]
        from hashlib import sha256
        signature=sha256(json.dumps(schedule,separators=(",",":")).encode()).hexdigest()
        groups[(*shape.values(),signature)].append((shape,totals,bins))
    expect(groups,"no prefill profiles")
    result=[]
    for key,runs in groups.items():
        shape=runs[0][0]
        rate=median(t["replay_ns"] for _,t,_ in runs)
        rows=shape["rows"]
        costs=[]
        for label,items in runs[0][2].items():
            per_token=median(q[label]["ns"]/rows for _,_,q in runs)
            share=median(q[label]["ns"]/t["serialized_ns"] for _,t,q in runs)
            costs.append(dict(label=label,calls=items["calls"],ns_per_token=per_token,share=share))
        result.append(dict(**shape,series_sha256=key[-1],samples=len(runs),replay_ns=rate,
                           replay_tps=rows*1e9/rate,
                           groups=sorted(costs,key=lambda c:-c["ns_per_token"])))
    return sorted(result,key=lambda s:(s["prior_tokens"],s["rows"],s["series_sha256"]))


def show_ingest(records, limit):
    print("Median replay includes only the measured tile. Rows/s excludes cached KV.")
    print("Stage shares use serialized counters. They do not partition replay time.")
    print(f"{'Cached':>7} {'Rows':>5} {'Passes':>6} {'Replay ms':>10} {'Rows/s':>9} "
          f"{'Scratch MB':>10}  Leading costs in µs per new token")
    for row in records:
        hot="  ".join(f"{g['label']} {g['ns_per_token']/1e3:.1f} ({g['share']:.1%})"
                      for g in row["groups"][:limit])
        purpose="KV" if row["name"].endswith(" ingest") else "last"
        print(f"{row['prior_tokens']:7d} {row['rows']:5d} {row['samples']:6d} "
              f"{row['replay_ns']/1e6:10.3f} {row['replay_tps']:9.1f} "
              f"{row['scratch']/1e6:10.1f}  {purpose:4s}  {hot}")

def summary(plan, by, limit):
    ops = plan["ops"]
    timed = plan["replay_ns"] is not None
    expect(all((op["gpu_ns"] is not None) == timed for op in ops), "partial profile")
    rows = defaultdict(Counter)
    for op in ops:
        rows[op[by]].update(calls=1, ns=op["gpu_ns"] or 0, weights=op["weight_bytes"])
    print(f"{plan['name']} · {len(ops)} calls · {len({op['kernel'] for op in ops})} entry points · "
          f"{plan['prior_tokens']} cached · {plan['rows']} rows")
    if timed:
        print(f"Replay {plan['replay_ns']/1e6:.3f} ms · serialized counters "
              f"{sum(r['ns'] for r in rows.values())/1e6:.3f} ms")
    print(f"{by.title():36s} {'Calls':>6} {'GPU ms':>10} {'Weight MB':>11}")
    for label, item in sorted(rows.items(), key=lambda kv: -(kv[1]["ns"] if timed else kv[1]["calls"]))[:limit]:
        time = f"{item['ns'] / 1e6:10.3f}" if timed else "         —"
        print(f"{label:36} {item['calls']:6} {time} {item['weights']/1e6:11.2f}")


def critical_path(plan, reuse=True):
    """Longest sampled path or static edge depth, with a deterministic tie break.

    Counter sampling serializes Metal. Weighted depth is suitable for deciding
    where parallel scheduling could matter. It does not predict replay time.
    """
    ops=plan["ops"]
    timed=plan.get("replay_ns") is not None
    pred,weights,depth=[],[],[]
    for i,op in enumerate(ops):
        parents=list(op["dependencies"])
        if reuse:
            parents+=op["order_after"]
        expect(all(type(p) is int and 0<=p<i for p in parents),"need edges in dispatch order")
        prev=max(parents,key=weights.__getitem__,default=None)
        cost=op["gpu_ns"] if timed else 1
        expect(type(cost) is int and cost>=0,"need a cost per dispatch")
        pred.append(prev)
        depth.append(1+max((depth[p] for p in parents),default=0))
        weights.append((weights[prev] if prev is not None else 0)+cost)
    path=[]
    end=max(range(len(ops)),key=weights.__getitem__,default=None)
    while end is not None:
        path.append(end)
        end=pred[end]
    path.reverse()
    return dict(path=path,nodes=len(path),depth=max(depth,default=0),
                cost_ns=max(weights,default=0) if timed else None,
                includes_reuse=reuse)


def graph_dot(plan,focus=None,radius=1,reuse=True):
    """Unmodified graph semantics. Orange dashed edges are ordering constraints."""
    ops=plan["ops"]
    expect(type(radius) is int and radius>=0,"invalid graph radius")
    expect(focus is None or type(focus) is int and 0<=focus<len(ops),"op index out of range")
    arrows=[(j,i,kind) for i,o in enumerate(ops)
            for kind in (["dependencies","order_after"] if reuse else ["dependencies"]) for j in o[kind]]
    chosen=set(range(len(ops))) if focus is None else {focus}
    if focus is not None:
        for _ in range(min(len(ops),radius)):
            adjacent={j for a,b,_ in arrows if a in chosen or b in chosen for j in (a,b)}
            if adjacent<=chosen:break
            chosen.update(adjacent)
    chain=critical_path(plan,reuse)["path"]
    spine=set(zip(chain,chain[1:]))
    lines=['digraph dispatches {','  graph [rankdir=LR, bgcolor="#121316", pad="0.3"];',
           '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontcolor="#efeff2", color="#3d4049"];']
    for i in sorted(chosen):
        o=ops[i]
        device=f"{o['gpu_ns']/1000:.2f} µs" if o.get('gpu_ns') is not None else "static"
        label=json.dumps(f"#{i}   {o['stage']}\\n{o['kernel']}\\n{device}",ensure_ascii=False)
        tint="#9d2932" if i==focus else "#24262d"
        lines.append(f'  n{i} [label={label}, fillcolor="{tint}"];')
    for i,j,kind in arrows:
        if i not in chosen or j not in chosen:continue
        order=kind=="order_after"
        style="dashed" if order else "solid"
        tint="#ffbd78" if order else "#62dfb4" if (i,j) in spine else "#9094a5"
        lines.append(f'  n{i} -> n{j} [style={style}, color="{tint}", label="{"" if not order else "reuse"}", '
                     f'fontcolor="{tint}", fontsize=10];')
    return "\n".join([*lines,"}"])+"\n"

def parse_field(value):
    parts = value.split(":")
    expect(len(parts) in (2, 3), f"invalid field {value!r}, use name:layout[:scalar]")
    name, layout, *scalar = parts
    expect(re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", name), f"bad argument name {name!r}")
    expect(layout in LAYOUT, f"field {name} needs one of {', '.join(LAYOUT)}")
    expect(len(scalar) <= 1 and (not scalar or scalar[0] in SCALARS), f"invalid scalar type for {name}")
    expect(layout != "affine" or not scalar, "affine codes and pairs are uint words")
    return name, LAYOUT[layout], scalar[0] if scalar else "bfloat"


def scaffold(name, declarations, words, threads, control):
    """Return a consistent offline starting point. Keep unknown dimensions explicit."""
    expect(re.fullmatch("[a-z][a-z0-9_]*", name), "use a lower snake_case kernel name")
    expect(0 <= words <= 1024 and 32 <= threads <= 1024 and not threads % 32,
           "use at most 1024 words and 32..1024 threads in multiples of 32")
    fields = [parse_field(s) for s in declarations]
    expect(any(kind in ("Write", "ReadWrite") for _, kind, _ in fields), "at least one output is required")
    params = []
    symbols = {"gid", "p", "ctrl"}
    bindings = []

    def parameter(kind, label, slot):
        expect(label not in symbols, f"duplicate or reserved name {label!r}")
        symbols.add(label)
        params.append(f"{kind} *{label} [[buffer({slot})]]")

    for label, kind, scalar in fields:
        if kind == "Affine":
            parameter("device const uint", label + "_codes", len(params))
            parameter("device const uint", label + "_pairs", len(params))
            bindings.append(f'DecodeBinding.matrix("{label}", n, k, source)')
        elif kind in ("Dense", "Vector"):
            parameter("device const " + scalar, label, len(params))
            shape = "k" if kind == "Vector" else "n,k"
            bindings.append(f'DecodeBinding.{kind.lower()}("{label}", {shape}, source)')
        else:
            parameter(("device const " if kind == "Read" else "device ") + scalar, label, len(params))
            bindings.append(f'DecodeBinding.buffer({label}_slot, .{kind}, {label}_offset, {label}_bytes)')
    if words:
        params.append(f"constant uint *p [[buffer({len(params)})]]")
    expect(len(params) <= 7, "arguments would overlap reserved buffer 7")
    if control:
        params.append("constant uint *ctrl [[buffer(7)]]")
    params.append("uint2 gid [[thread_position_in_grid]]")
    args = ",\n    ".join(params)
    inputs = ",\n    ".join(bindings)
    signature = ",".join("." + field[1] for field in fields)
    constants = ",".join(f"word_{i}" for i in range(words))
    metal = f"""// Implement the operation and check every edge tile before registering.
// Unused bindings are removed by the compiler and will fail audit-kernels.
kernel void {name}(
    {args}
) {{
    // TODO: implement and test against a reference.
}}
"""
    blood = f"""// In glimmer_decode_kernels() in decode_schema.blood
registry.push(DecodeKernel {{
    name:"{name}",signature:[{signature}],
    words:{words},threads:{threads},control:{str(control).lower()}
}})

// In your plan builder. Use byte offsets, sizes and threadgroup counts.
// Add any shape-specific requirements to check_glimmer_kernels().
plan.dispatch(layer,"{name}","{name}",[
    {inputs}
],[{constants}],groups_x,groups_y,{threads})
"""
    return blood, metal


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=ROOT / "blood-inference/blood-inference")
    sub = p.add_subparsers(dest="action", required=True)
    view = sub.add_parser("inspect", help="validate a graph/profile and show a timing table or one dispatch")
    view.add_argument("plan", type=Path)
    view.add_argument("--by", choices=("kernel", "stage"), default="stage")
    view.add_argument("--top", type=int, default=12)
    view.add_argument("--op", type=int)
    ingest=sub.add_parser("prefill",help="Compare measured ingest tiles across prompt and cache sizes")
    ingest.add_argument("plans",type=Path,nargs="+")
    ingest.add_argument("--by",choices=("kernel","stage"),default="stage")
    ingest.add_argument("--top",type=int,default=4)
    ingest.add_argument("--json",action="store_true")
    diff = sub.add_parser("diff", help="compare two validated profiles at the same logical shape")
    diff.add_argument("before",type=Path)
    diff.add_argument("after",type=Path)
    diff.add_argument("--old-exe",type=Path,help="Executable holding the baseline graph's kernel ABI")
    diff.add_argument("--by",choices=("kernel","stage","layer"),default="stage")
    diff.add_argument("--top",type=int,default=12)
    diff.add_argument("--static",action="store_true",help="Suppress timing deltas")
    diff.add_argument("--json",action="store_true",help="Write machine-readable counters to stdout")
    chain = sub.add_parser("path", help="show the longest dependency chain or export a local DOT view")
    chain.add_argument("plan", type=Path)
    chain.add_argument("--data-only",action="store_true",help="exclude reuse constraints for analysis")
    chain.add_argument("--dot",action="store_true",help="write Graphviz source to stdout")
    chain.add_argument("--op",type=int,help="center DOT on one dispatch")
    chain.add_argument("--radius",type=int,default=1)
    chain.add_argument("--json",action="store_true")
    cover = sub.add_parser("coverage", help="check exported plans against the executable's live kernel list")
    cover.add_argument("plans", type=Path, nargs="+")
    cover.add_argument("--show-missing", action="store_true")
    fusion = sub.add_parser("fusions", help="rank adjacent scratch edges or outline an exact pair from the graph")
    fusion.add_argument("plan",type=Path)
    fusion.add_argument("--json",action="store_true")
    fusion.add_argument("--top",type=int,default=12)
    fusion.add_argument("--pair",type=int,help="first dispatch ID in a specific pair")
    fusion.add_argument("--name",help="unused Metal function name for --pair")
    fusion.add_argument("--out",type=Path,help="new directory to hold the two outlines")
    new = sub.add_parser("new", help="emit a new operation outline without modifying the runtime")
    new.add_argument("name")
    new.add_argument("fields", nargs="+", metavar="name:layout[:scalar]",
                     help=f"layouts: {', '.join(LAYOUT)}")
    new.add_argument("--threads", type=int, default=128)
    new.add_argument("--words", type=int, default=0)
    new.add_argument("--control", action="store_true")
    new.add_argument("--out", type=Path, help="new directory for the snippets (default stdout)")
    args = p.parse_args()
    if args.action == "new":
        blood, metal = scaffold(args.name, args.fields, args.words, args.threads, args.control)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            (args.out / f"{args.name}.blood.inc").write_text(blood)
            (args.out / f"{args.name}.metal.inc").write_text(metal)
        else:
            print(blood + "\n" + metal)
        return
    specs = registry(args.exe)
    if args.action=="fusions":
        expect(args.top>0, "--top must be positive")
        entries=fusion_sites(json.loads(args.plan.read_text()),specs)
        if args.pair is not None:
            expect(not args.json and args.name and not any(s["name"]==args.name for s in specs),
                   "Use --pair with a new --name and without --json")
            pick=next((v for v in entries if v["producer"]==args.pair),None)
            expect(pick is not None,"Expected the first op in an adjacent private scratch pair")
            blood,metal=fusion_boilerplate(pick,args.name)
            if args.out:
                args.out.mkdir(parents=True,exist_ok=False)
                (args.out/f"{args.name}.blood.inc").write_text(blood)
                (args.out/f"{args.name}.metal.inc").write_text(metal)
            else:
                print(blood+"\n"+metal)
            return
        expect(not args.out and not args.name,"Select a pair before generating a new kernel")
        grouped=fusion_groups(entries)
        if args.json:
            print(json.dumps(dict(schema="blood.fusions.v1",groups=grouped,sites=entries),
                             indent=2,allow_nan=False))
        else:
            show_fusions(grouped,args.top)
        return
    if args.action=="prefill":
        expect(args.top>=1,"--top must be positive")
        plans=[json.loads(path.read_text()) for path in args.plans]
        for plan in plans:
            verify(plan,specs)
        rows=prompt_series(plans,args.by)
        if args.json:
            print(json.dumps(rows,indent=2,allow_nan=False))
        else:
            show_ingest(rows,args.top)
        return
    if args.action == "diff":
        old_specs = registry(args.old_exe) if args.old_exe else specs
        left,right = (json.loads(path.read_text()) for path in (args.before,args.after))
        verify(left, old_specs)
        verify(right, specs)
        report=compare_graphs(left,right,args.by,not args.static)
        if args.json:
            print(json.dumps(report,indent=2,allow_nan=False))
        else:
            expect(args.top>=1,"--top must be positive")
            show_delta(report,args.top)
        return
    if args.action == "path":
        graph=json.loads(args.plan.read_text())
        verify(graph,specs)
        if args.dot:
            expect(not args.json, "Choose DOT or JSON, not both")
            print(graph_dot(graph,args.op,args.radius,not args.data_only),end="")
            return
        expect(args.op is None and args.radius==1,"Use --dot to center on a dispatch")
        result=critical_path(graph,not args.data_only)
        if args.json:
            print(json.dumps(result,indent=2))
            return
        print("Value dependencies" if args.data_only else "Value dependencies and reuse constraints")
        print(f"{len(graph['ops'])} dispatches · depth {result['depth']} · selected chain {result['nodes']}")
        if result["cost_ns"] is not None:
            print(f"Sum of counter samples along path {result['cost_ns']/1e6:.3f} ms. "
                  "Serialized measurements cannot predict concurrent replay time.")
        print(" → ".join(f"#{i}" for i in result["path"]))
        return
    if args.action == "inspect":
        plan = json.loads(args.plan.read_text())
        verify(plan, specs)
        if args.op is not None:
            explain(plan, args.op, specs)
        else:
            summary(plan, args.by, args.top)
        return
    used = Counter()
    for path in args.plans:
        plan = json.loads(path.read_text())
        print(f"{path} · {verify(plan, specs)} validated")
        used.update(op["kernel"] for op in plan["ops"])
    registered = {spec["name"] for spec in specs}
    print(f"{sum(used.values())} dispatches exercised {len(used)} of {len(registered)} kernels")
    if args.show_missing:
        print("Unseen: " + ", ".join(sorted(registered - used.keys())))


if __name__ == "__main__":
    try:
        cli()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"graph: {exc}")
