# Measuring a Blood decode graph

Build the release CLI and Mac app from the workspace root with `script/build_and_run.sh --build`. Only the on-device profile needs the weights. The graph inspector, path analysis and kernel skeleton generator run on the CPU.

## Record the workload

The Playground and Graph tabs use the same Metal worker. Pick a target and a QAT assistant, switch on **Verify alternatives**, load the weights, then open **Graph**. Select the prefill, decode or verification tile and the prefix length. **Profile GPU** issues a separate synthetic request. This clears the live prompt cache. The first timing is for an ordinary replay. The per-operation counter pass serializes the work so you can inspect individual GPU calls.

Use the timing view to locate an expensive stage. **Trace edges** follows its actual input producers and consumers in either direction. **Buffer reuse** shows extra storage constraints. A write to shared scratch must wait for the old readers even when the two computations exchange no tensor values. The longest measured chain includes both kinds of edges by default. Its cost adds the individual counter samples. Replay time measures the recording with those samples disabled.

From the checkout, the same operations are available without opening a window.

```sh
exe=blood-inference/blood-inference
tools=blood-inference/tools
target=.blood-inference/models/m5-budget-13.96
draft=.blood-inference/models/m5-dflash-qat
output=.blood-inference/results/graphs/local
mkdir -p "$output"

"$exe" audit-kernels .work/glimmer.metallib > "$output/kernels.json"
"$exe" graph 128 > "$output/static.json"
"$exe" profile "$target" 1 --prefix 256 > "$output/one.json"
"$exe" profile "$target" 128 --prefix 256 > "$output/prompt.json"
"$exe" profile "$target" 1 16 "$draft" --prefix 2048 > "$output/linear.json"
"$exe" profile "$target" 1 16 "$draft" --prefix 2048 \
    --branch-rows 7 --branch-margin 1500 > "$output/fork.json"

python3 "$tools/graph_ops.py" inspect "$output/fork.json" --by kernel --top 10
python3 "$tools/graph_ops.py" inspect "$output/fork.json" --op 1
python3 "$tools/graph_ops.py" diff "$output/linear.json" "$output/fork.json" --top 10
python3 "$tools/graph_ops.py" coverage "$output/"{one,prompt,linear,fork}.json --show-missing
python3 "$tools/graph_ops.py" path "$output/fork.json" --json > "$output/path.json"
python3 "$tools/graph_ops.py" path "$output/fork.json" --dot --op 4 --radius 2 > "$output/local.dot"
```

When the app build supplied only a Metal source file, run `"$exe" audit-kernels` without a library path. The optional offline compiler accepts `script/compile_metal.sh .work/glimmer.metallib`. Keep the GPU idle while measuring. Compare plans at identical logical shapes, cached prefix lengths, device and model revisions. Use `diff --old-exe PATH` if the old plan needs a previous operation registry. A static plan has no measured cost, so `path` then reports the number of operations on its longest chain.

The DOT export uses solid arrows for produced values and orange dashed arrows for reuse. With Graphviz installed, `dot -Tsvg "$output/local.dot" > "$output/local.svg"` renders the selected neighborhood. `--data-only` is useful for understanding the math. An execution schedule must still preserve every ordering edge. The bandwidth column divides bound weight bytes by time. It does not sample physical DRAM transactions.

## Profile prompt ingestion

Blood only needs a prediction on the last prompt tile. An interior tile ends after the last key and value write. It preserves every target cache row and all five assistant features. The last tile still projects the vocabulary and samples the anchor for generation.

```sh
"$exe" graph 128 --ingest > "$output/structure.json"
"$exe" profile "$target" 128 --prefix 1024 --ingest > "$output/middle-1k.json"
"$exe" profile "$target" 128 --prefix 4096 --ingest > "$output/middle-4k.json"
"$exe" profile "$target" 256 --prefix 4096 --ingest > "$output/wide-4k.json"
python3 "$tools/graph_ops.py" --exe "$exe" prefill "$output/"{middle-1k,middle-4k,wide-4k}.json
```

The rows/s column divides newly submitted rows by the median duration of a normal replay. The prefix is already resident. The stage columns estimate microseconds per new token from the separate serialized counter pass. Identical encodings at the same shape share a row. Use profiles of one weight pack on the same device. Each JSON export records the schedule, shape and counters. The pack revision and thermals remain external to the graph. Use `--by kernel` to see new Metal operations separately, or `--json` to export structured samples for each shape.

For a complete prompt use the native Playground's **Prefill** graph or a fresh-prefix sweep. Profile synthetic prefixes with the Graph tab between runs. Each profile clears the session's KV cache.

```sh
python3 "$tools/bench_prefill.py" "$output/prefill.jsonl" --exe "$exe" \
  --kernel .work/glimmer.metallib --target "$target" --draft "$draft" \
  --sizes 32 128 512 1024 2048 4096 8192 --tiles 128 256 --repeats 3
```

Every repetition starts with zero reused KV and zero reused tokenizer IDs. The first request after opening the model is listed separately. Measured requests retain weights and compiled programs. GPU prompt throughput is new input IDs divided by GPU prefill time. Wall throughput uses time to the first generated ID, including encoding and host work. Opening the model and loading the tokenizer are separate counters. DFlash capture is on when a draft is supplied. Any pending final feature projection is consumed when decode starts. Repeat with `--budget 32` to check subsequent generation, and omit `--draft` for target-only. The command reports greedy-ID differences across tile sizes and stops on any inconsistent repeats.

### Connect tile timings to the profiled dispatches

A real request can take the same recorded graph through many positions. `generate --trace-prefill` adds the `ingest` array to its JSON. Each element gives the half-open range `[start, end)` of fresh IDs, elapsed wall and GPU nanoseconds since the preceding prefill update, cache build and hit counts, and a `terminal` flag. The first elapsed sample includes tokenization. All segments omit any reused KV prefix. An exact prediction-cache hit has an empty array. Metal time includes the selected DFlash capture policy. This adds host accounting only and does not serialize individual kernels.

```sh
python3 "$tools/bench_prefill.py" "$output/timeline.jsonl" \
  --exe "$exe" --target "$target" --draft "$draft" --kernel .work/glimmer.metallib \
  --capacity 32768 --sizes 1024 4096 8192 --resident --trace-prefill \
  --repeats 2 --pair attention --extra=--fuse-mlp
python3 "$tools/prefill_report.py" "study=$output/timeline.jsonl" \
  --tiles-csv "$output/tiles.csv" --group-tiles 8
```

With 256 rows per tile, `--group-tiles 8` reports speed in successive 2,048-token intervals. Each interval sums GPU durations within each timed pass, then divides its actual row count by the median duration. The final interval includes prediction work and can be shorter. Setup is excluded. Use `--json` for machine-readable `regions`. The full CSV preserves setup and individual tiles.

For one paired sweep, append `--chart "$output/position.svg"` to the report. The longest measured length is selected automatically. Use `--chart-case raw-4096` to select another. The report checks for a single graph change on the same checkpoint and tile settings. The [20K lookup trace](lookup-20k.svg) is one example of this export.

To reproduce one row in the isolated profiler use its row count and start position, then match the attention and projection flags. For example, for the interior tile that begins at position 4,096 on a run with DFlash enabled, capture that target graph as follows.

```sh
"$exe" profile "$target" 256 --prefix 4096 --ingest --capture-taps --fuse-mlp \
  --stage-weights --kernel .work/glimmer.metallib > "$output/cached-4096.json"
```

Include `--ingest` for an interior prompt tile. Omit it when `terminal=1`. The optional `--capture-taps` keeps the five target-layer features used by DFlash. The isolated profiler uses a synthetic prefix. Its target-only sample excludes the separate assistant projection on that prefix. `--kernel` selects the same compiled library or Metal source as the generation benchmark. The runner validates complete coverage, the short final tile, and agreement between the sum of the GPU deltas and the prompt total. A DFlash step can include more than one graph. Use this trace to locate an expensive interval, then inspect the constituent passes separately. Compute the rate for a set of tiles as the sum of rows times one billion divided by the sum of GPU nanoseconds.

## Find and prototype a fusion

```sh
# Pick a verified ingest trace. Static plans work without counters too.
graph="$output/wide-4k.json"
python3 "$tools/graph_ops.py" --exe "$exe" fusions "$graph" --top 10
python3 "$tools/graph_ops.py" --exe "$exe" fusions "$graph" --json > "$output/edges.json"
# Use the first dispatch number printed by your trace.
python3 "$tools/graph_ops.py" --exe "$exe" fusions "$graph" \
  --pair 7 --name glimmer_gate_candidate --out "$output/gate-outline"
```

The scan checks binding intervals and dependencies before looking at consecutive dispatches in one layer. It requires one value consumer, an internal scratch view and one exact matching read. External KV, partial reads, in-place updates and shared producers stay out of the list. It preserves every other binding in producer-first order. A 3-bit projection has separate code and affine pointers even though its logical layout takes one argument. The control buffer remains in slot 7.

**View MB** is the combined logical write and read size. It can overstate device traffic because caches absorb some accesses. The counter sum also includes the useful projection work. Candidate pairs can overlap. Implement and time one rewrite at a time. The emitted files are outlines with placeholder grids and scalar types. Remove neither dependency checks nor the independent comparison. A clean export says nothing yet about the numerical behavior of an epilogue.

## Add an operation

1. Generate the two sides of a binding declaration. For example, `python3 blood-inference/tools/graph_ops.py new add_residual x:read residual:read y:write --words 1 --threads 128 --out .work/residual-example` writes snippets to a new directory. Use actual layout names and scalar types. The snippets need a numerical implementation and dimensions.
2. Add the Metal function to `blood-model/kernels/glimmer.metal`. Register its logical input order, constant word count, thread count and round-control use in `blood-metal-graph/src/decode_schema.blood`. Affine storage occupies two consecutive Metal slots. Control occupies slot 7. Both plane offsets must respect a sliced projection.
3. Dispatch from the appropriate builder in `glimmer_decode.blood` or `dflash2.blood`. Specify byte ranges for every cache, scratch or output access. Register actual reads and writes, especially for in-place updates. Add shape-specific guards to the typed graph check. Keep shape- or policy-dependent dispatch choices in the plan cache key.
4. Run the graph tests, compile the library, and run `audit-kernels`. Reflection checks live Metal slots, write permissions, thread limits and the reserved control slot. It also tests the assistant shortlist reduction against a CPU ranking. For paths that touch speculation or attention, run `script/test_branch.sh`. It tests the independent shortlist scorer, rotary position mapping, branched attention and accepted cache prefixes on the device.
5. Capture the same before/after profiles with counters. Inspect added dispatches, dependencies, residency and any changes to replay time. Compare target-only and speculative output IDs inside the same pack before selecting a default.

## Check an affine kernel on real layers

`bench_projection.py` compiles its small Objective-C++ Metal driver with Xcode, picks distinct layers in a fused local checkpoint, and feeds the reference and candidate the same deterministic BF16 activations. It compares every rounded output element across the selected matrices, rotates dispatch order between trials, and records the median time. Use the shipped kernel as the control. Provide the actual tile geometry and split for each compiled candidate.

```sh
python3 blood-inference/tools/bench_projection.py m5-budget-13.96 gate 3 128 \
  --rows 16 --layers 12 --reps 11 --library .work/glimmer.metallib \
  --variant blood_fragment3_lanes_stream:128:32:16:1 --json
```

The five variant fields are Metal name, threads per group, columns per SIMD group, rows per tile and K partitions. Check partial final tiles too. The probe exercises packed projections only. Whole-model parity and interleaved end-to-end timings are separate checks.

### Check the full fused result

Use `--swiglu` for a real gate/up matrix. The control now dispatches the original projection **and** the separate activation, including the BF16 round-trip in the scratch allocation. The compare covers all 19,968 activated columns on every live row. Without this mode, comparing only one half of the raw gate/up projection can look like a speedup even when the candidate dropped work.

```sh
python3 blood-inference/tools/bench_projection.py m5-metal-13.5 gate 3 128 \
  --rows 257 --layers 7 --reps 11 --library .work/glimmer.metallib --swiglu \
  --variant blood_swiglu3_lanes_stream_32:64:32:32:1
```

The streamed epilogue reuses one BF16 affine pair for four 16-wide slices. The shape checker rejects a 32-code group on this route. The original lane layout and standard Q3/Q4 layouts have separate entry points. Compare target and forked outputs in addition to the probe. A faster epilogue can still lose to a separate activation at full-model scale.
