#!/usr/bin/env python3
"""Check graph-to-Metal ABI reflection on a Mac without loading a checkpoint."""
import argparse
import json
from pathlib import Path
from subprocess import run
import tempfile

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",type=Path,default=ROOT / "blood-inference/blood-inference")
    p.add_argument("--source",type=Path,default=ROOT / "blood-model/kernels/glimmer.metal")
    a=p.parse_args()
    def invoke(*args,valid=True):
        proc=run([str(a.exe.resolve()),*args],cwd=ROOT,capture_output=True,text=True,timeout=45)
        if (proc.returncode==0)!=valid:
            raise RuntimeError((proc.stderr+proc.stdout)[:370])
        return proc.stdout
    declared=json.loads(invoke("kernels"))
    compiled=json.loads(invoke("audit-kernels",str(a.source.resolve())))
    layout={row["kernel"]:row for row in compiled}
    assert len(layout)==len(compiled)
    assert layout.keys()=={row["name"] for row in declared}
    for op in declared:
        got=layout[op["name"]]
        assert got["needs_control"]==op["control"]
        assert got["buffers"]==len(op["signature"])+op["signature"].count("Affine")+bool(op["words"])
        assert got["simd_width"]==32
    print(f"{len(declared)} signatures, {len(compiled)} kernels. Physical slot counts and control bits agree.")
    src=a.source.read_text()
    mutants=[
        ("glimmer_norm_reference","glimmer_norm_reference(","removed_for_test(","unresolved"),
        ("glimmer_embed","[[buffer(0)]]","[[buffer(8)]]","mask"),
        ("glimmer_commit","[[buffer(7)]]","[[buffer(6)]]","control"),
        ("glimmer_swiglu","device const bfloat *gu","device bfloat *gu","output"),
    ]
    with tempfile.TemporaryDirectory() as workspace:
        path=Path(workspace)/"mutation.metal"
        for name,old,new,want in mutants:
            start=src.index("kernel void "+name+"(")
            end=src.index("{",start)
            fragment=src[start:end]
            assert old in fragment,(name,old)
            path.write_text(src[:start]+fragment.replace(old,new,1)+src[end:])
            issue=invoke("audit-kernels",str(path),valid=False)
            assert name in issue and want in issue,issue[:290]
            print(f"Rejected {name} mutant ({want}) before dispatch")


if __name__=="__main__":
    main()
