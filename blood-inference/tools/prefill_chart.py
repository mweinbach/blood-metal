"""Standalone per-position throughput figure for two alternating native schedules."""
import math


def paired_chart(report,case=None):
    """Render the largest comparable prompt, with no local labels or token IDs."""
    selected=[x for x in report["rows"] if case is None or x["case"]==case]
    if not selected or len(report["experiments"])!=2:
        raise ValueError("Choose one native paired sweep and an existing case")
    ex=report["experiments"]
    longest=max(selected,key=lambda x:x["prompt"])["case"]
    by_arm={ex[q["variant"]].get("arm"):q for q in selected if q["case"]==longest}
    if set(by_arm)!={"A","B"}:
        raise ValueError("Need both native arms with --pair attention or --pair gate")
    a,b=by_arm["A"],by_arm["B"]
    base,other=(ex[x["variant"]] for x in (a,b))
    flag={"attention":"--tile-prefill","gate":"--fuse-mlp"}.get(base.get("comparison"))
    if (not flag or base["schema"]!="blood.prefill.v1" or
            {k:v for k,v in base.items() if k not in ("options","arm")}!=
            {k:v for k,v in other.items() if k not in ("options","arm")} or
            flag in base["options"] or sorted(other["options"])!=sorted([*base["options"],flag])):
        raise ValueError("The chart compares one graph change on the same pack and tile size")
    if not a.get("regions") or not b.get("regions") or a["prompt"]!=b["prompt"] or a["samples"]!=b["samples"]:
        raise ValueError("Use --trace-prefill and --group-tiles to measure the input intervals")
    x,y=a["regions"],b["regions"]
    if [(v["start"],v["end_exclusive"]) for v in x]!=[(v["start"],v["end_exclusive"]) for v in y]:
        raise ValueError("Mismatched tile groups")
    if flag=="--tile-prefill":
        left,right="SIMD groups","Tiled prefill"
    else:
        left,right="Separate SwiGLU","Fused SwiGLU"
    n=a["prompt"]
    # The same scale applies to both arms, starting at zero. The width of a
    # short tail represents its actual contribution to the fresh prefix.
    peak=max(100,math.ceil(max(z["gpu_tps"] for z in x+y)/100)*100)
    px=lambda val:104+1016*val/n
    py=lambda val:490-239*val/peak
    core="#f4f5f6"
    sub="#aeb5c2"
    axis="#343941"
    blue="#8abfff"
    green="#6de3bb"
    diff=a["first_difference"] or b["first_difference"]
    if b["same_output"] and a["same_output"]:
        parity=f'All {b["output_count"]} generated IDs match'
    else:
        parity=f'Outputs differ at generated position {diff}'
    match=all(q.get("correct_lookup") for q in (a,b))
    if match:parity+="   ·   Both retrievals correct"
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 638" width="1220" height="638" role="img" aria-labelledby="heading detail">',
         f'<title id="heading">GPU prompt speed over {n:,} input tokens</title>',
         f'<desc id="detail">{left} and {right} processed the same fresh input. {parity}. '
         'Each step shows new rows divided by median GPU duration. The horizontal axis is token position.</desc>',
         '<rect width="1220" height="638" rx="16" fill="#121316"/>',
         '<g font-family="-apple-system, BlinkMacSystemFont, Helvetica, Arial, sans-serif">']
    def label(x,y,value,size,color=core,weight=400,align="start"):
        # All strings are fixed labels and numerical aggregates. Never
        # interpolate experiment names, model paths, prompts or answers.
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{align}">{value}</text>')
    label(42,47,"Speed across the prompt",29,core,650)
    label(1174,45,f"{n:,} input tokens   ·   {base['tile']} per tile",17,sub,450,"end")
    svg.append('<path d="M42 71 H1174 M42 556 H1174" stroke="#35383e"/>')
    for origin,tone,title,run,points in [(42,blue,left,a,x),(435,green,right,b,y)]:
        svg.append(f'<rect x="{origin}" y="98" width="24" height="5" rx="2.5" fill="{tone}"/>')
        label(origin+35,106,("A    " if run is a else "B    ")+title,17,tone,600)
        label(origin,151,f'{run["gpu_tps"]:,.0f} tok/s',30)
        label(origin,181,f'{run["first_ms"]/1000:,.2f} s to first ID',16,sub)
    speedup=a["first_ms"]/b["first_ms"]
    label(840,106,"First ID speedup",17,sub)
    label(840,151,f'{speedup:.2f}×',30,core)
    delta=(a["first_ms"]-b["first_ms"])/1000
    label(840,181,f'{abs(delta):,.2f} s '+("saved" if delta>=0 else "added")+" on B",16,sub)
    label(42,222,"GPU tokens/s",15,sub)
    label(1174,222,"Fresh input only    ·    Last interval includes first prediction",15,sub,400,"end")
    for j in range(5):
        val=j*peak/4
        top=py(val)
        svg.append(f'<path d="M104 {top} H1120" stroke="{axis}"/>')
        label(90,top+5,f"{val:,.0f}",14,sub,400,"end")
    step=2**max(0,math.floor(math.log2(n/4)))
    for k in [*range(0,n-step//2,step),n]:
        svg.append(f'<path d="M{px(k):.2f} 251 V490" stroke="{axis}" stroke-dasharray="4 5"/>')
        label(round(px(k),2),514,f"{k:,}",14,sub,400,"middle")
    for points,tone,title in [(x,blue,left),(y,green,right)]:
        path=[f'M104 {py(points[0]["gpu_tps"]):.2f}']
        for z in points:
            top=py(z["gpu_tps"])
            end=px(z["end_exclusive"])
            path.append(f"V{top:.2f} H{end:.2f}")
        svg.append(f'<path fill="none" stroke="{tone}" stroke-width="3.25" d="{" ".join(path)}"/>')
        for z in points:
            x0,x1=px(z["start"]),px(z["end_exclusive"])
            top=py(z["gpu_tps"])
            svg.append(f'<rect x="{x0:.2f}" y="{top-7:.2f}" width="{x1-x0:.2f}" height="14" fill="none" pointer-events="all">'
                       f'<title>{title}, [{z["start"]}, {z["end_exclusive"]})   {z["gpu_tps"]:.1f} tok/s</title></rect>')
        svg.append(f'<circle cx="1120" cy="{py(points[-1]["gpu_tps"]):.2f}" r="4" fill="{tone}"/>')
    label(612,540,"Input position",15,sub,400,"middle")
    label(42,589,parity,17,core,500)
    label(1174,589,"Blood Inference",17,sub,600,"end")
    count=a["samples"]
    label(42,616,f'{count} timed '+("pass" if count==1 else "passes")+f' per path after setup   ·   Up to {x[0]["tiles"]} tiles per interval   ·   Warm weights, cold prefix',15,sub)
    svg.append("</g></svg>")
    return "\n".join(svg)+"\n"
