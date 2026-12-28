# Blood Inference

Run Muse Glimmer 1.5 and DFlash-2 locally in Blood. The target graph, tokenization, Metal submission, speculative verification and UI run on the Mac. Python is used for checkpoint preparation, reproducible experiments and reference checks.

[M5 Max timings, quantization quality and reproduction steps](docs/m5-performance.md) · [Inspect a graph or add a kernel](docs/graph-tools.md)

![Blood Inference native prefill comparison and per-tile GPU rates](docs/prompt-speed.png)

## Start on this Mac

Open [Blood Inference](../dist/Blood%20Inference.app) after a local build. From the workspace root, run

```sh
script/build_and_run.sh --build
open "dist/Blood Inference.app"
# To start with a specific local pair ready to run
script/build_and_run.sh --verify --load --alternate --stage-weights --capacity=32768 \
  --target="$PWD/.blood-inference/models/m5-balanced" \
  --draft="$PWD/.blood-inference/models/m5-dflash-qat"
```

The build uses Blood on PATH, Xcode and the Metal tools. It produces a locally signed app and a release CLI. If ahead-of-time Metal compilation is unavailable, the app uses the bundled shader source. The tiled kernels were measured on Apple M5 Max. Model files and test logs stay in the ignored `.blood-inference` directory. For a different workspace pass `--models=/absolute/path/to/models` to the app.

1. In **Models**, choose a target and a DFlash-2 assistant. `m5-balanced` and `m5-dflash-qat` are a measured pair on this machine. Each folder must contain a Blood pack. Use **Convert** for an original checkpoint.
2. In **Playground**, choose the session context before loading. Load the weights, paste a prompt, use **Count tokens** to check the chat overhead and output space, then run. **Compare** replays the same request with independent prefixes and compares generated token IDs across the target, assistant widths and fork policy. Keep prompt reuse on for ordinary editing. Staging touches the weights at load time and requires RAM for the whole pack.
3. **Prefill** shows GPU tokens/s by newly processed prompt chunk. This excludes cached tokens. **Decode** tracks committed output after the first token. First ID includes prompt formatting, tokenization, graph construction and device work. First visible text can come later while the model reasons. A prompt-cache hit and an uncached run have different workloads.
4. **Runs → Measure prefill** sweeps from 128 tokens through the context ceiling minus one. Select 1, 3 or 5 timed passes. **Compare** alternates separate and fused SwiGLU or standard and tiled attention in the same loaded session. **Check output** compares up to 64 target-only greedy IDs from the Playground prompt. A change to the continuation can be detected even when the study agrees on the first prediction. Switch between **GPU tok/s**, **First ID** and **Per tile**. The last view brings the throughput curve above the summary table. For multi-tile prompts, **Speed across the prompt** plots GPU speed against input position. **Tile CSV** exports position and GPU time for every tile. **Runs** also compares completed chats, shows accepted proposals and exports timings. **Use settings** restores generation settings. **Models** compares local pack sizes, quality and measured decode rates. Generated prompts and answers are excluded from the timing export.
5. **Graph** profiles a controlled workload and resets the live prefix cache. **Ingest 256** ends after the last target KV append. **Last 256** includes final attention, MLP and vocabulary selection. Both sizes follow the prefill tile selected before loading. Choose a prefix to measure the cost of attending to more tokens. **Graph replay** measures a complete pass. Per-operation GPU counters run separately and may serialize work. Click an operation to examine threads, byte ranges, dependencies and storage reuse.

### Command line

These examples use local folders relative to the workspace root. The CLI accepts either the bundled precompiled library or the shader source.

```sh
exe=blood-inference/blood-inference
tools=blood-inference/tools
m=.blood-inference/models
t=$m/m5-balanced
d=$m/m5-dflash-qat
lib="dist/Blood Inference.app/Contents/Resources/glimmer.metallib"

"$exe" generate "$t" 'Give me a one-line example of a prefix cache.' 128 \
  --draft "$d" --stage-weights --kernel "$lib" --stream
"$exe" generate "$t" 'Return the first ten squares.' 96 \
  --draft "$d" --stage-weights --kernel "$lib" --ids --json --cold-prefix
```

With the QAT assistant and tuned M5 target, providing the assistant alone selects the fork policy. `--block 16` forces a linear verification block, `--block auto` selects adaptively, and omitting the assistant gives target-only generation. `--strict` checks with the single-row verifier. `--trace` is for diagnosing draft predictions and rejection. Avoid sharing traces that contain private input.

To open the app directly in the faster prompt mode, append `--tile-prefill --fuse-mlp` to the launch command above. The standard attention path is the default. On this Mac the attention change altered later greedy IDs on three of nine chat fixtures. Keep it off for exact comparisons. The two options are independent, and you can compare the individual settings without reloading a model.

**Tiled attention** is optional. `--tile-prefill` uses grouped tensor attention while ingesting a prompt and leaves the target verifier and assistant policy alone. Its BF16 reduction order may change greedy output. `--tile-draft` applies to the assistant. `--tile-attention` includes the verifier and is incompatible with forked verification. The paired and four-head kernels used by default preserve FP32 online-softmax stripe order.

## Build Mac weights from the source

Use a local source directory with its original BF16 shards, shard index, configuration and tokenizer. This checkout uses `.work/oracle/bin/python` for conversion and reference tests. The native runtime accepts a page-aligned `model.safetensors` plus a `blood.json` manifest. Give each new pack a distinct folder. The converter validates source and layout before publishing a completed folder. It never updates a loaded pack in place.

```sh
py=.work/oracle/bin/python
"$py" "$tools/build_mac.py" "$m/source" "$m/new-balanced" --profile balanced --plan
"$py" "$tools/build_mac.py" "$m/source" "$m/new-balanced" --profile balanced
"$py" "$tools/mac_pack.py" "$m/draft" "$m/new-assistant" --metal16
"$py" "$tools/verify_pack.py" "$m/draft" "$m/new-assistant"
```

The last two commands repack an existing QAT assistant and check its weights. For an independent assistant fit use `build_mac.py "$m/source-draft" "$m/new-assistant-fit" --profile dflash --target "$m/source"`. The BF16 fit and the QAT checkpoint are distinct sources.

The Mac converter can choose the gate/up and down projection precision separately at each layer. Mixed packs use 3- and 4-bit codes with BF16 scale and offset pairs. The newer three-bit layout stores 128 lane payloads in 96 words and feeds four consecutive K fragments. Untied output, embedding, attention matrices and unquantized tensors count toward the byte budget. Scratch space, the assistant and KV cache are separate allocations.

To tune for application-specific prompt lengths, use **Models → Convert → Custom** or the CLI. The following measures the installed Metal kernels on synthetic matrices before fitting from BF16.

```sh
"$py" "$tools/build_mac.py" "$m/source" "$m/new-mixed" \
  --budget-gb 13.96 --metal-error-pct 2 --metal-library "$lib" --metal-workload mixed
```

- `verify` measures a 16-row target verification round.
- `prefill` measures a 256-row prompt tile.
- `mixed` adds the time for two 256-row tiles and 16 verification rounds per projection.

The error percentage is a bound on the relative increase in estimated calibration error at the selected budget. A 2% allowance is not a prediction of 2% lower model quality. Compare full-model output and held-out quality before selecting a pack. Original weights remain available as a reference. A timing table contains individual kernel samples, the device and shader hash. To fit your own shape mix, generate a table with `profile_mlp.py record` at each size, use `profile_mlp.py mix --part 4 first.json --part 8 second.json --out local.json`, and pass `--metal-table local.json` in place of the live workload and library. The `--plan` option is CPU-only with an existing timing table.

## Reproduce measurements

The benchmark tools avoid silently replacing an existing result. Use a new label for each run. The following includes a setup pass and three new-prefix passes per shape, with the assistant attached. Each fresh prefix has zero reused IDs or KV. Synthetic fixtures are repetitive, so include the longer chat tasks to check actual tokenization and output.

```sh
out=.blood-inference/results
"$py" "$tools/bench_prefill.py" "$out/local-prefill.jsonl" \
  --exe "$exe" --kernel "$lib" --target "$t" --draft "$d" \
  --sizes 128 512 1024 2048 4096 8192 --tiles 128 256 --repeats 3
"$py" "$tools/bench_reuse.py" "$out/local-reuse.json" \
  --exe "$exe" --kernel "$lib" --target "$t" --draft "$d" --raw \
  --sizes 128 2304 4096 8192 --repeats 3 --edits --require-hit
"$py" "$tools/measure_mlx_prefill.py" "$out/local-mlx.jsonl" --draft "$m/draft"
"$py" "$tools/prefill_report.py" "mlx=$out/local-mlx.jsonl" "blood=$out/local-prefill.jsonl"
"$py" "$tools/measure_blood.py" --target m5-balanced --draft m5-dflash-qat \
  --blocks 0 1 16 --fork 7 1500 --repeats 2 --tokens 192 \
  --output "$out/local-decode.jsonl" -- --stage-weights --kernel "$lib"
```

### Resident prefill in the Mac app

Choose **Runs → Measure prefill**. Numeric choices time synthetic raw inputs. **Chat** times your current Playground prompt with its actual headers and reasoning effort, reserving a single output slot. The worker checks the formatted length against the loaded capacity. If you edit the prompt or effort, the app marks previous Chat results and requires a new measurement before applying those settings. Each shape gets its own warm-up to build missing pipelines. Both prefix caches are disabled for every pass. Cold here describes the text prefix. The model remains resident. Starting the test clears the active prefix and replaces the previous sweep. Existing chat history stays intact. **Stop** cancels at a tile boundary.

GPU throughput divides prompt tokens by time in Metal submissions. Wall throughput includes real tokenization, planning, transfers and selection of the first greedy token. **First ID** is that entire interval. The range is the minimum through maximum first-ID time. The largest selectable length reserves one slot for that prediction. Before loading, choose 8K, 16K, 32K, 64K or 128K for the sum of input and output. The app shows the target and assistant KV estimate. Completed rows show the median of the timed passes. The CSV includes raw trials, warm-up labels, pack names and cache counters. A changed prediction or unexpected cache hit flags that length.

For prompts longer than a tile, **Speed across the prompt** shows the latest measured pass at the longest measured length. Runs A and B share both axes. An unfinished pair labels the missing arm. Each plotted segment divides the fresh rows in a group by their total Metal time. Partial final tiles keep their true width. **Tile CSV** exports every full and partial tile in order, including warm-ups, with zero-based start and exclusive end offsets. The final tile also pays for the first prediction. Use the separate **Export CSV** for whole-request timing and environmental counters.

For your own examples, save a UTF-8 JSON array of strings in a local file. Use the current Playground reasoning strength in `--effort` and `--date none` to omit the optional date line. The runner uses actual token counts. A prompt file suppresses the default synthetic lengths. You can still add `--sizes` or `--cases`. Add `--raw-prompts` to time the file contents without any headers.

```sh
"$py" "$tools/bench_prefill.py" "$out/my-chat.jsonl" \
  --exe "$exe" --kernel "$lib" --target "$t" --draft "$d" \
  --prompts ./my-prompts.json --date none --effort low --resident --progress --trace-prefill \
  --capacity 32768 --budget 64 --repeats 3 --pair attention --extra=--fuse-mlp
"$py" "$tools/prefill_report.py" "chat=$out/my-chat.jsonl" --same-output \
  --tiles-csv "$out/my-chat-tiles.csv" --group-tiles 8 --chart "$out/my-chat.svg"
```

The plot defaults to the longest input in a single paired experiment. Use `--chart-case chat-0001` to choose a specific example. Open the SVG locally and hover over a step for its token interval and GPU rate. It includes timing and parity counters only. The script passes local inputs in a temporary file and labels each row by number. Timing JSONL contains hashes and generated IDs that may identify text. Keep it private. The report checks the header settings, body hash and count before combining cases. A successful first prediction alone cannot establish continuation parity.

The CLI accepts `--resident` to alternate shapes on one resident session per tile and formatting mode, and `--pair gate` or `--pair attention` to change one policy per arm. Run `prefill_report.py baseline=path.jsonl --same-output` to require exact continuations. Use `--same-id` for a one-token study. The report prints where later greedy IDs first diverge. `--fuse-mlp` combines the nonterminal gate projection and SwiGLU on compatible packs with BF16 rounding preserved.

### Measuring prefix reuse

Prefill speed counts only newly evaluated rows. For a resident exact hit, the live session can reuse the first greedy prediction and report zero prefill dispatches. Use **First ID** to time this case. First visible text and completion still include subsequent model work. A suffix edit may keep fewer rows than its longest shared text when the old sliding window was overwritten, the new tile needs a different reduction order, or a cancelled request did not finish its draft features.

The reuse benchmark compares every greedy output ID with an independent cold request. It stores prompt hashes, output hashes and counters. Use `--sizes --cases code unicode window` without `--raw` to measure formatted chat. For arbitrary local requests pass `--prompt-list --json --ids` to `generate` and use a UTF-8 JSON array of strings as the prompt file. The CLI processes each entry in order with the same model. `--cold-prefix` disables both tokenizer and KV reuse.

The MLX reference uses the original local Q4 pack with its own runtime; compare wall time to first ID. Only Blood supplies the individual GPU counters in this comparison. The table reports each new prompt separately with median, minimum and maximum first-ID times. Matching one ID is a smoke check. For numerical regression use `compare_decode.py` with longer generations, `--extended` and both verifier modes. Temperature, active GPU work and power mode affect these timings.

### Graph and tokenizer tooling

- [Graph recording, kernel registration, dependency verification and profiling](docs/graph-tools.md) covers adding a dispatch and checking its ABI. Run `"$exe" audit-kernels "$lib"` against the compiled library after adding an implementation.
- `"$exe" tokenize "$t" TEXT_FILE 10 --ids` runs the Blood byte-level BPE directly. The compile step `"$exe" compile-tokenizer "$t"` builds a local index. The checkpoint tokenizer is the reference for changes to splitting, merges, Unicode and streaming.
- `"$py" "$tools/check_tokenizer.py" --engine "$exe" --model "$m/target" --fuzz 500 --edits 512 --stream` runs differential checks with the checkpoint's own tokenizer. Test pack compatibility separately from tokenizer throughput.
- `blood check`, `blood test`, and `"$py" -m unittest discover -s blood-inference/tools` exercise the workspace and conversion helpers. `script/build_and_run.sh --smoke --fork --stage-weights` exercises a real native window and verifies generation, reflection, profiling and the chart interactions on a machine with the local packs.
