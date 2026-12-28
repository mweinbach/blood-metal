# Running and measuring Glimmer on Apple Silicon

On this Apple M5 Max I use `m5-balanced` with `m5-dflash-qat`, 256 input rows per chunk and **Verify alternatives** enabled at width 16. I keep target attention on the standard SIMD groups for repeatable output. **Prompt** under **Tiled attention** is useful for long documents when exact greedy parity is optional.

The [local measurements](m5-snapshot.json) include the checkpoint and kernel digests, trial times, first divergence positions, teacher scores and decode aggregates. They contain no prompts, continuations or paths to local data. These experiments are measurements of this Mac at the time of each run. Throughput varies with GPU contention, temperature and the input.

## The first prediction

In **Playground**, use **Count tokens** to include the actual Glimmer headers, effort and escaped controls in the input budget. This uses a read-only tokenizer pass. Changing the prompt or reasoning effort invalidates the count. **First token** includes formatting and encoding, graph setup, submission and the initial greedy prediction. **First text** also includes any time spent on internal reasoning before the first visible answer.

In **Runs → Measure prefill**, compare the attention paths with the weights already resident. Choose **Chat** to measure the current Playground prompt or a numeric length for synthetic input. The progress bar shows how many rows have finished during a long pass. One application of each schedule warms every shape. The two sides alternate order. The app prevents prefix hits and checks for the expected number of new tokens. A change to the predicted first ID or an inconsistent repetition disqualifies the comparison. **Export CSV** includes each setup and timed pass, temperature category and the number of new rows. The green bars and the blue bars use the same axis.

![Paired prompt measurements and an observed disagreement at the eighth generated token in Blood Inference](prefill-study.png)

**Check output** runs the current Playground prompt through both measured paths with target-only greedy decoding. It compares up to 64 token IDs, including reasoning IDs and the stop token. You can edit the prompt in Playground, then return to the same study. The first mismatch is one-based. An answer that ends early also counts as a mismatch. The app remembers a mismatch until a new study and blocks switching to the experimental path. A matching sample only covers the tested continuation. The check clears the live prefix and preserves the loaded schedule. Neither the prompt nor its answer goes into the measurement CSV.

### Measured prefill

Select **Per tile** after a multi-tile measurement to bring the position curve into view. The green and blue steps use a single measured pass per arm. The bars below use medians across timed passes. **Tile CSV** preserves the ungrouped counters.

![Native attention comparison on a 32K session. Prompt tiles maintain higher throughput late in the input. An output discrepancy keeps the reference loaded.](prompt-speed.png)

The release app completed a six-length sweep from 128 through 8,191 tokens with three timed repetitions after setup. It checked 504 per-tile counters across 48 requests. With separate SwiGLU, the 8,191-token median first-ID times were **13.68 s and 9.74 s**. First predictions agreed at all six lengths. A separate 155-ID Playground continuation diverged at the eighth generated ID. The app disabled **Use B**. This is a UI validation run. It uses different projection settings from the following CLI comparison.

#### Current release settings

The signed app and release CLI used the same compiled library. This sweep used separate SwiGLU, a 32K session, 256 input rows per chunk, staged balanced weights and the QAT assistant. The report processed each raw input from the beginning, with both prefix caches off. There was one setup and two alternating timed passes per arm. The operating system reported nominal to fair thermal state. All **256 generated IDs** on these four repeated-text requests matched.

| Fresh tokens | Default GPU tok/s | Tiled GPU tok/s | Default first ID | Tiled first ID |
|---:|---:|---:|---:|---:|
| 128 | 1,009 | 1,015 | 127 ms | 126 ms |
| 1,024 | 932 | 988 | 1.10 s | 1.04 s |
| 4,096 | 812 | 970 | 5.07 s | 4.25 s |
| 8,192 | 733 | 926 | 11.21 s | 8.88 s |

Use the first reproduction command with `--capacity 32768 --date none --trace-prefill`, omitting `--cases` and `--extra`, to measure this pair. The throughput at 128 tokens was within 1% across schedules. The 8,192-token wall time fell by 2.33 seconds. For longer input the sweeps below used fused SwiGLU on both sides. Compare within one table, since temperature and the shape mix also varied.

#### Attention comparison with fused SwiGLU

These rates use fresh text prefixes, staged weights and the QAT assistant attached. The two paths share fused SwiGLU and the same 256-row prompt tile. Each process holds the model open and alternates the two attention implementations. The two timed passes follow one untimed pass per length and schedule. GPU throughput divides the number of prefilled rows by the time inside Metal. Wall time runs through the first prediction, excluding weight loading. macOS reported a fair thermal state for the timed samples.

| Fresh tokens | Standard GPU tok/s | Tiled GPU tok/s | Standard first ID | Tiled first ID |
|---:|---:|---:|---:|---:|
| 128 | 758 | 775 | 169 ms | 166 ms |
| 1,024 | 688 | 739 | 1.49 s | 1.39 s |
| 4,096 | 631 | 742 | 6.53 s | 5.58 s |
| 8,192 | 592 | 743 | 13.88 s | 11.06 s |

The repeated input controls the exact length. All 256 generated IDs on those four cases agreed. On nine formatted chat fixtures spanning 170 to 7,595 tokens, GPU throughput was **628 → 737 tokens/s**, combining all 20,333 prompt tokens over the sum of per-case median GPU durations. All nine first IDs matched. Six of nine complete continuations matched. The other three first diverged at generated tokens 24, 46 and 60. The grouped tensor implementation changes reduction order. The standard path is still the default.

The long sweep used one setup and **one timed pass** per schedule, with a single prediction. These are useful scaling observations. Only the first prediction was checked. The test reserves one slot at the end for that ID.

| Fresh tokens | Standard GPU tok/s | Tiled GPU tok/s | Standard first ID | Tiled first ID |
|---:|---:|---:|---:|---:|
| 8,191 | 599 | 768 | 13.74 s | 10.70 s |
| 16,383 | 545 | 744 | 30.15 s | 22.11 s |
| 32,767 | 449 | 708 | 73.05 s | 46.46 s |
| 65,535 | 333 | 646 | 196.91 s | 101.62 s |
| 131,071 | 224.5 | 562.2 | 584.56 s | 233.53 s |

The 65,535-token trial allocated 17.21 GB of Metal buffers in both arms. Tokenization alone took 1.19 and 1.16 ms on the repeated text. At 131,071 tokens, the two programs each peaked at 18.08 GB in a 131,072-position session. The tiled schedule was **2.50×** as fast to the first ID. The setup passes took 562.45 s and 241.51 s, respectively. The timed runs both predicted ID 319 after processing every row. Their encode times were 2.28 and 1.58 ms. These large repeated-text measurements do not test information retrieval.

For short prompts, timing the whole application matters. A separate five-pass resident sweep on the balanced target measured 171 ms at 128 tokens, 684 ms at 512, 1.42 s at 1,024 and 13.98 s at 8,192. When comparing against MLX-VLM 0.8.6, we used the same upstream 4-bit target and assistant in both runtimes. On six matching first IDs at 128–8,192 tokens, Blood measured 789, 780, 747, 703, 651 and 605 wall tokens/s. MLX-VLM measured 783, 745, 731, 691, 679 and 613. Neither runtime led across every length. The measured Glimmer case uses the real target and includes assistant feature capture. DFlash accelerates output verification. It does not avoid reading a fresh prompt.

### Record retrieval with a checked answer

![Measured GPU throughput by input position on a 20,093-token lookup, with 43 identical output IDs](lookup-20k.svg)

Each formatted chat asks for an exact five-digit key from a table of distinct records. The four inputs place the target at different distances from the question. The first three use one setup pass and two timed passes per arm, effort low, no date and room for 64 output IDs. The last uses one setup pass, one timed pass and a 96-ID budget per arm. The scorer checks the complete final message addressed to the user against the fixture key. Finding the number inside reasoning alone would fail. This tests one type of retrieval on four generated tables.

| Records | Input IDs | Standard GPU tok/s | Tiled GPU tok/s | Standard first ID | Tiled first ID | Full continuation |
|---:|---:|---:|---:|---:|---:|---|
| 130 | 1,613 | 779 | 856 | 2.08 s | 1.89 s | 50 of 50 identical |
| 580 | 6,563 | 674 | 822 | 9.77 s | 8.02 s | 50 of 50 identical |
| 1,810 | 20,093 | 557 | 815 | 36.13 s | 24.70 s | 43 of 43 identical |
| 5,760 | 63,543 | 357 | 646 | 178.27 s | 98.55 s | 43 of 43 identical |

All eight answers were correct. The 20,093-token lookup took **11.43 seconds less** to start generating on tiled attention. Using successive groups of eight input tiles, the first 2,048 rows ran at **763 → 876 GPU tok/s**. The last 1,661 ran at **451 → 754**. The last group includes a partial tile and first prediction.

![Measured speed of a 63,543-token prompt, with 43 identical output IDs and a correct lookup on both paths](lookup-64k.svg)

On the 63,543-token input, the measured time to the first ID fell by **79.72 s**. The untimed setup runs took 167.96 and 95.56 s. Both schedules peaked at 17.21 GB of Metal allocations. At positions 61,440 through 63,487, the last complete group of eight tiles ran at **245 versus 545 GPU tok/s**. The short final step processed the remaining 55 tokens and the prediction. The first ID excludes the time to finish the answer.

### Where Metal spends the time

The profiler replayed **256 interior rows** over five different KV prefix lengths. The target graph captured all five DFlash features with SwiGLU fusion enabled. A separate counter pass attributed the sum of serialized dispatch times to each stage. The attention column combines window and global attention. Each cell comes from one capture. The isolated replay excludes assistant projection, encoding and final prediction, so it measures a different interval from a complete prompt.

| Resident KV | Standard replay | Tiled replay | Standard attention share | Tiled attention share |
|---:|---:|---:|---:|---:|
| 0 | 249.6 ms | 258.0 ms | 2.5% | 0.9% |
| 1,024 | 312.2 ms | 274.2 ms | 17.1% | 3.5% |
| 4,096 | 372.9 ms | 280.1 ms | 30.5% | 7.1% |
| 8,192 | 411.2 ms | 286.7 ms | 38.1% | 9.3% |
| 16,384 | 492.0 ms | 310.3 ms | 48.5% | 13.6% |

At 16,384 cached IDs, the tiled graph spent **68.7%** of its serialized time in the gate/up, activation and down projections. Those operations also dominated the first tile on both paths. Kernel count alone is a poor guide to performance. On a 155-token chat, fusion improved GPU prefill from 812 to 852 tok/s. It reduced speed from 769 to 729 and 738 to 688 tok/s on two source-code prompts of 1,646 and 2,280 IDs. Both arms produced the same greedy IDs up to the 64-ID limit. The measurements include one setup and two timed trials per case.

### Repeated requests

Keep **Reuse prompt prefix** on for normal chats. A new right-edge token after a 4,095-ID prefix took **66 ms** to the next greedy ID. One at 8,191 cached positions took **69 ms**. The fresh references in those trials took 5.97 s and 12.98 s. A five-token edit on a 7,597-ID chat used 75 ms against 11.98 s fresh. Across 148 raw and chat requests, including ring wrap, every one of the 15,742 output IDs matched the corresponding independent cold request. Full replays often needed zero GPU prefill work. Their meaningful measurement is first-ID time.

An exact prefix may have to be shortened by a token group or a whole tile. Sliding-window KV slots can be overwritten, rejected assistant positions may be dirty, and a new suffix may require a different matrix reduction shape. **Graph**, applying a schedule and synthetic prefill tests clear the live KV prefix. Previous chats remain in Runs.

## Decode and weights

The decode comparison used four chat inputs, eight targets, two repeats and three policies. Each run requested up to 384 IDs. **192 runs produced 73,680 IDs**. Auto and the two-path verifier agreed with each pack's own greedy target-only IDs. A quantized target can disagree with BF16 or a different pack. The release binaries used for this earlier decode comparison are fingerprinted separately from the prefill tests.

| Target | Target GB | Target only | Auto | Forked DFlash | Full run | BF16 KL ↓ | Top-1 match ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| m5-balanced | 14.360 | 28.0 | 104.8 | 124.2 | 105.5 | .02554 | 93.53% |
| m5-metal-13.5 | 13.496 | 29.4 | 95.8 | 109.8 | 97.7 | .03780 | 92.87% |
| m5-budget-13.96 | 13.959 | 27.9 | 106.1 | 118.1 | 104.3 | .02963 | 93.41% |
| target-m5, repacked published Q4 | 14.365 | 27.3 | 104.2 | 124.6 | 109.5 | .03535 | 92.09% |
| m5-precise | 15.670 | 25.3 | 102.8 | 125.1 | 108.9 | .01861 | 93.83% |

Rates are output tokens/s. Target, Auto and Fork exclude first-ID latency. Full run includes the first prediction for the fork schedule. The QAT draft adds 1.750 GB to a speculative session. The balanced target and assistant peaked at 16.39 GB of Metal allocations in this decode cohort. Context size, staging and tile width affect the allocation. The 7-row fork uses a margin of 1,500. Short answers and difficult text can favor a different strategy.

The balanced pack was fitted from the original BF16 text checkpoint with 921 calibration positions. Seven projections use 3-bit weights at group 64. The others use 4-bit weights at groups 128 and 256. The 13.5 GB fit uses M5 timing samples and a calibrated error budget. Both use native blocked data layouts and decode weights inside the matrix multiply. The KL and top-1 columns use the same separate 18-case, 3,339-position BF16 comparison. KL measures average distributional divergence from the teacher. Top-1 is agreement with its most likely token. This small suite is an engineering check and does not estimate task accuracy. Use **Models** to select a pack by quality and speed or **Convert** to fit another local pack.

## Tokenizer

The native byte BPE uses a compiled vocabulary, exact byte paths, ranked merge lookup and conservative edit boundaries. It works without a Python server. In two differential runs of 440 and 962 text batches, **37,407,534 token IDs** agreed with the original tokenizer, and all input bytes round-tripped. An additional edit suite compared cold and reused encodings on 12,677 requests. For 38 exact repeats the cached encoder was about 12 times faster. Suffix appends took about one seventh of the separate cold time. These are CPU encoder timings. The model usually spends far more time on prefill than on tokenization.

The following are three-trial medians in millions of tokens/s from the resident encoding loops, with prompt reuse off. File I/O and tokenizer construction were outside the timers. Blood builds an ID vector. The loaded original tokenizer creates an Encoding with span metadata via its Python binding. The two APIs have different responsibilities. Their respective encoders and decoders agreed on every input.

| Corpus | IDs per encode | Blood encode | Checkpoint API encode | Blood decode | Checkpoint API decode |
|---|---:|---:|---:|---:|---:|
| Mixed text | 18,577 | 26.2 | 2.6 | 268.3 | 18.2 |
| Source code | 19,918 | 63.3 | 1.9 | 292.7 | 17.6 |
| Long text | 140,800 | 54.7 | 1.6 | 256.2 | 15.9 |
| Unicode | 37,120 | 27.1 | 2.5 | 332.2 | 19.7 |

Use `check_tokenizer.py --model .blood-inference/models/m5-balanced --trials 3 --time-reference` with the oracle environment to repeat the API timing. Set `--edits 12288 --stream --fuzz 54500 --seed 192207` to include the edit sequences, byte streams and seeded tokenizer stress cases.

## Reproduce on the Mac

Start in the checkout with a release app and local packs. Use new output paths for every invocation. Both policies in a pair run in the same process with graph replays enabled. Every prompt starts without KV or tokenizer reuse. The runner checks the full output against setup on each arm and flags cross-arm differences.

```sh
py=.work/oracle/bin/python
tools=blood-inference/tools
exe=blood-inference/blood-inference
weights=.blood-inference/models
lib="dist/Blood Inference.app/Contents/Resources/glimmer.metallib"
out=".blood-inference/results/local-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
"$py" "$tools/bench_prefill.py" "$out/attention.jsonl" \
  --exe "$exe" --kernel "$lib" --target "$weights/m5-balanced" --draft "$weights/m5-dflash-qat" \
  --resident --progress --sizes 128 1024 4096 8192 --tiles 256 --repeats 2 --budget 64 \
  --cases short boundary code window unicode register-59 register-257 register-530 stress-code \
  --pair attention --extra=--fuse-mlp
"$py" "$tools/prefill_report.py" "paired=$out/attention.jsonl" --same-id
# This stronger test exits nonzero when any later token differs.
"$py" "$tools/prefill_report.py" "paired=$out/attention.jsonl" --same-output
```

Reproduce the lookup comparison and inspect the speed as the prompt advances. Only the optional lookup scorer needs the local `tokenizers` package. It recognizes the built-in input hashes and checks the final answer without emitting generated text. The private raw JSONL stores output IDs.

```sh
"$py" "$tools/bench_prefill.py" "$out/lookup.jsonl" \
  --exe "$exe" --kernel "$lib" --target "$weights/m5-balanced" --draft "$weights/m5-dflash-qat" \
  --sizes --cases lookup-130 lookup-580 lookup-1810 --capacity 32768 --budget 64 --repeats 2 \
  --date none --effort low --resident --progress --trace-prefill --pair attention --extra=--fuse-mlp
"$py" "$tools/prefill_report.py" "lookup=$out/lookup.jsonl" --group-tiles 8 --same-output \
  --check-lookups "$weights/m5-balanced/tokenizer.json" --tiles-csv "$out/lookup-tiles.csv" \
  --chart "$out/lookup.svg"
```

For the largest lookup, use a new file with `--sizes --cases lookup-5760 --capacity 65536 --budget 96 --repeats 1 --timeout 1200` and the same formatting and graph flags. This run can take around ten minutes including both setup passes.

For the isolated timing comparison, use one session per profile. The optional `--tile-prefill` flag selects tiled input attention. Each prefix has to be computed before the replay timer starts.

```sh
for prior in 0 1024 4096 8192 16384
do
  for arm in standard tiled
  do
    flag=""
    if test "$arm" = tiled
    then flag=--tile-prefill
    fi
    "$exe" profile "$weights/m5-balanced" 256 --prefix "$prior" --ingest \
      --kernel "$lib" --fuse-mlp --capture-taps --stage-weights $flag > "$out/$arm-$prior.json"
  done
done
for arm in standard tiled
do
  "$py" "$tools/graph_ops.py" --exe "$exe" prefill "$out/$arm-"*.json --top 6
done
```

Use `--pair gate` without `--extra=--fuse-mlp` to benchmark the BF16 gate epilogue. That schedule folds 51 eligible activation launches into the gate/up projections on a full nonterminal tile. The graph falls from 463 to 412 dispatches. Across the two separate end-to-end parity tests it preserved 1,546 and 2,880 generated IDs per schedule. Its speed benefit varied across runs. The app leaves the choice exposed in **Fuse SwiGLU**.

For the long sweep, reuse the same CLI, library, target and draft with `--resident --capacity 32768 --sizes 8191 16383 32767 --tiles 256 --budget 1 --repeats 1 --pair attention --extra=--fuse-mlp`. For lengths above 32K, set the corresponding capacity, use one length per file, and add `--progress --timeout 3600`. The app displays partial progress, elapsed wall time and GPU speed even during a single long pass. Partial timings stay out of CSVs and medians. A long sweep can occupy this Mac for many minutes. Check the thermal state in the app and record other GPU activity. The exported file distinguishes setup from measured runs. It intentionally excludes generated text.

See the [graph workflow](graph-tools.md) for Metal counters, graph audits and kernel experiments. The native snapshot below selected the gate, up and SwiGLU dispatch, with ordering edges visible. Its timing reflects one graph replay at an existing 1,024-token prefix. Profiling individual operations may serialize them.

![Metal dispatch graph with scheduling dependencies and selected kernel details](ingest-graph.png)
