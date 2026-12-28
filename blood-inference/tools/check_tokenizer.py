#!/usr/bin/env python3
"""Differential tokenizer check against the checkpoint's own tokenizer.json."""
import argparse
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / '.blood-inference/models'


def cases():
    mixed = [
        "Hello, world! We're merging 12345678 naïve 東京 ABCdef.",
        "getURLParser HTTPServer IOSDevKit titleCase I'd I'D I'm we've It's UPPER XYZzz ",
        "Café\u0301  A\u0301b́ 🇺🇸 👩🏽‍💻\r\n👍🏽 /a //b ++\n/42 Σίσυφος 你好 世界",
        "Hi<|eot|><|start|>assistant<|message|>ok<|end_of_text|>",
        "\n  \t\r\n  a\n    b   c   \t\t  d  \n \n   ",
        "ภาษาไทย Ελληνικά 한국어 مرحبا 汉语 123４５６۷۸۹ Ⅴ²½ साल",
        "नमस्ते दुनिया! মা ສະບາຍດີ שלום ZWJ\u200dASCII \u2028\xa0️\n",
        "x=3.1415926535897932384626; if x>=2:\n\tprint(f'{x:6.3f}')\r\n",
        "🧑🏽‍🚀 Crème brûlée <|message|> 𝟘𝟙𝟚𝟛 \0this really includes a NUL\0",
        "a" * 257 + " " * 2048 + "!?" * 128 + "\r\n/" * 260,
    ]
    rng = random.Random(52)
    charset = "0134567890abCzYíA+-#_./<>~! \n\t\r" + "😊🙁🚀禅あ你אبन\u093cしاӦʂáΩ?" + "\u00a0\u2028\u2000\u3000"
    for _ in range(300):
        mixed.append("".join(rng.choices(charset, k=rng.randrange(1, 110))))
    yield "short", 1000, mixed[0]
    yield "mixed", 10, "\n\n".join(mixed)
    yield "code", 30, (ROOT / "blood-metal-graph/src/models.blood").read_text()[:64000]
    yield "long", 5, (ROOT / "blood-metal-graph/src/tokenizer.blood").read_text() * 5
    yield "repeat", 8, ("I am the very model of a modern Major-General!\n" * 4096)
    yield "unicode", 10, ("\n".join(mixed[2:8]) + "\n") * 256
    yield "specials", 3, "".join(f"<|reserved_special_token_{i}|>! " for i in range(2048))
    # Hash collisions, prefix-space handling, repeated and unmergeable spans.
    yield "collisions", 6, " ".join("ab%sdz" % chr(97+i%26) for i in range(8192))
    yield "multiturn", 5, "".join(
        f"<|start|>user<|message|>Screen {i} — load a 16-bit tensor 🌱\n\tlet abc = 32 + {i}\n<|eot|>"
        for i in range(420))
    spaced = [" \t\r\n\f\v", "\u0085\u00a0\u1680", "\u2028\u2029\u202f\u3000",
              " 'd 's 've 'll 'm 're 't 'ſ 'St", "ab\u0300\u0305\u200b字\u2060", "\0\0"]
    yield "edges", 5, "\n".join(a+t+b for a in spaced for b in spaced
                                 for t in ["A", "1234567", "\r\n/", "🌱", "א", "<|zzz|>"])
    yield "periodic", 4, "\n".join(v*4096+"z" for v in
                 ("ab", "abc", ":-)/", "甲乙", "Здравствуй", "e\u0308", "\t  ", "🧠🗒️"))
    yield "wordtails", 4, "\n".join(v*127+"z" for v in
                 ("ab", "abc", ":-)/", "甲乙", "abcDEFx", "e\u0308", "\t  ", "🧠🗒️"))
    # Long runs exercise the bounded path without relying on ordinary chat.
    yield "spaces", 3, " " * 32768
    yield "runs", 2, ("A"*8192+"\n"+"\t "*8192+"!?/"*2048+"e\u0308"*1400)


def fuzz_cases(count, seed):
    """Batch independent boundaries, pathological spans and random scalars."""
    rng = random.Random(seed)
    alphabet = list("aAzẞᾲⱽǅꜱbﬀſ'＇\0\ufeff_゛ǆ.\t\n\v\r !?/-١٣૪१२８３¹Ⅵ") + [
        "\u0308", "\u0e4c", "\u0327", "\u093c", "\u180e", "\u1680", "\x85", "\x1c",
        "\u200b", "\ufeff", "\u2028", "\u200d", "\u034f", "\u2029", "\u3000", "\u00a0",
        "\x1f", "\u2003", "\u2007", "ु", "ǰ", "—", "ᅠ", "漢", "א", "מ", "שׁ", "ﬔ",
        "O'Neill", "🇧🇷", "🚥", "🦜", "𓄿", "ßΣ", "İ", "ﬃ", "ℹ", "👁️‍🗨️",
        "Ά", "ไ", "a\u20dd", "𐐀", "🌱🧑‍🚀", "\\/", "\\n", "\r\n", "\n/", "...",
        "<|eot|>", "<|turn|>", "<|start|>user<|message|>", "<|end_of_text|>",
        "'ve", "'t", "'Ll", "'S", "'D", "'m", "'RE", "'ſ",
    ]
    for _ in range(8000):
        code = rng.randrange(0x110000)
        if not 0xd800 <= code < 0xe000:
            alphabet.append(chr(code))
    for start in range(0, count, 128):
        lines = []
        for i in range(start, min(count, start + 128)):
            # Every batch visits both sides of the memoization cutoff.
            if i % 7 == 0:
                atom = rng.choice(["T", "x", "e", "!", "-", ".", "|", "\t", " ", "\n", "\0",
                                   "0", "\u2007", "/", "‘", "α", "=", "🪴"])
                n = rng.choice([rng.randrange(1, 520), 2**rng.randrange(4, 14)+rng.randrange(-1, 2)])
                sample = atom * n
            elif i % 7 in (1, 4):
                sample = "".join(rng.choices(alphabet, k=rng.randint(1, 128)))
            elif i % 7 == 2:
                sample = rng.choice(["", " ", "\n", "'"]) + rng.choice(alphabet[:68]) * rng.randrange(2, 50)
            else:
                sample = "".join(rng.choices(alphabet[:115], k=rng.randint(1, 150)))
            lines.append(sample)
        yield f"fuzz-{seed}-{start // 128}", 1, "\n".join(lines)


def oracle_timings(reference,text,ids,repeats):
    """Warm checkpoint-tokenizer API cost, excluding model and fixture I/O.

    The HF Python API constructs an Encoding with spans and metadata. The
    native Blood timer measures the ID-only API. Compare application paths,
    not isolated merge algorithms. Keep Python ID materialization outside the
    timing loop, as in the native benchmark.
    """
    if repeats<1 or not ids:
        raise ValueError("Expected a nonempty oracle workload")
    if (reference.encode(text,add_special_tokens=False).ids!=ids or
            reference.decode(ids,skip_special_tokens=False)!=text):
        raise ValueError("Oracle timing needs the same IDs and original bytes")
    start=time.monotonic_ns()
    for _ in range(repeats):
        enc=reference.encode(text,add_special_tokens=False)
    mid=time.monotonic_ns()
    for _ in range(repeats):
        dec=reference.decode(ids,skip_special_tokens=False)
    end=time.monotonic_ns()
    if enc.ids!=ids or dec!=text or not start<mid<end:
        raise ValueError("Unstable tokenization or invalid clock")
    return dict(api="tokenizers.Tokenizer",encode_ns=mid-start,decode_ns=end-mid,
                encode_mtok_s=len(ids)*repeats*1000/(mid-start),decode_mtok_s=len(ids)*repeats*1000/(end-mid))


def run(args, path, name, repeats, text, reference):
    path.write_bytes(text.encode("utf8"))
    cmd = [args.engine, "tokenize", args.model, path, str(repeats), "--ids"]
    start = time.monotonic_ns()
    result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
    elapsed = time.monotonic_ns() - start
    record, ids = map(json.loads, result.stdout.strip().splitlines())
    assert record["roundtrip"] and record["count"] == len(ids)
    record["corpus"] = name
    record["wall_ms"] = elapsed / 1e6
    for key in ("encode", "decode"):
        record[key + "_mtok_s"] = round(len(ids) * repeats * 1000 / record[key + "_ns"], 4)
    if reference:
        expected = reference.encode(text, add_special_tokens=False)
        record["matches"] = expected.ids == ids
        record["reference_tokens"] = len(expected.ids)
        record["decoded_match"] = reference.decode(ids, skip_special_tokens=False) == text
        if getattr(args,"time_reference",False) and record["matches"] and record["decoded_match"]:
            record["oracle"]=oracle_timings(reference,text,ids,repeats)
        if not record["matches"]:
            m = next((i for i, (x,y) in enumerate(zip(expected.ids,ids)) if x != y),min(len(ids),len(expected.ids)))
            record["first_diff"] = dict(index=m, expected=expected.ids[max(0,m-2):m+5],
                                        actual=ids[max(0,m-2):m+5], pieces=expected.tokens[max(0,m-2):m+5])
    return record


def generated_ids(record, size):
    """Accept both measure_blood and the native --json --ids format."""
    values = record.get("token_ids",record.get("ids"))
    if ("token_ids" in record and "ids" in record and record["ids"] != values or
            not isinstance(values,list) or any(type(token) is not int or not 0<=token<size for token in values)):
        raise ValueError("Missing, conflicting or out-of-range generated IDs")
    expected=record.get("stats",{}).get("tokens",len(values))
    if type(expected) is not int or expected!=len(values):
        raise ValueError("Incomplete generated sequence")
    return tuple(values)


def check_stream(args, oracle, folder):
    """Compare full and incremental decode for real outputs and split bytes.

    The temporary fixture file never goes into the project, reports only
    contain case/ID counts. The inference worker independently filters recipient
    headers and only renders public text.
    """
    rng = random.Random(94112)
    size = oracle.get_vocab_size()
    sequences = [[]]
    # Exercise every vocabulary slot, all the one-byte IDs, and byte sequences
    # truncated between IDs (including invalid, overlong and adjacent scalars).
    sequences.extend(list(range(i, min(i + 4000, size))) for i in range(0, size, 4000))
    sequences.extend([rng.randrange(256) for _ in range(n)] for n in range(1, 180))
    sequences.extend([rng.randrange(size) for _ in range(99)] for _ in range(40))
    for path in args.generated:
        seen = set()
        with path.open() as f:
            for line in f:
                result = json.loads(line)
                ids = generated_ids(result,size)
                if ids and ids not in seen:
                    sequences.append(list(ids))
                    seen.add(ids)
    fixtures = [
        dict(ids=ids, raw=oracle.decode(ids, skip_special_tokens=False),
             clean=oracle.decode(ids, skip_special_tokens=True))
        for ids in sequences
    ]
    source = folder / "decoder.json"
    source.write_text(json.dumps(fixtures, ensure_ascii=False), encoding="utf-8")
    subprocess.run([args.engine, "check-stream", args.model, source],
                   check=True, stdout=sys.stderr)

def check_edits(args, oracle, folder):
    """Run text mutations through one persistent tokenizer, using the original ID space."""
    rng=random.Random(args.seed)
    pieces=["a","bc","AB","á","東京","ọ","\u0300","\u0308","ℤ", "‘s","'d","n't","'ve",
            "🌲","🌱","🌵","\u200d","ᄀ","가","ت","က","零","`","\ufe0f","\b"," ","  ","\r","\n",
            "\t","/","<|","<|start|>","|>","<|x|>","2026"," 144","0.","83","x = "," \n"]
    controls=list(oracle.get_added_tokens_decoder().values())
    markers=[x.content for x in controls if x.content.startswith("<|") and x.content.endswith("|>")]
    pieces+=rng.sample(markers,min(len(markers),32))
    def edits():
        yield ""
        # Old prefix with an unfinished delimiter, letter case, digit grouping,
        # trailing whitespace, and a code point with a shared UTF-8 lead byte.
        for a in ["abc ","A\u0301"*23,"\u00a0"*30,"\r\n"*20,"🇮🇳"]:
            root="prefix: alpha beta gamma delta epsilon "+a
            for end in (" ", " x", "<|sta", "<|start|>", "a", "中", "🌱", "🌵", "9","90","900", "'s", "a\nb", ""):
                yield root+end
        state=""
        for i in range(args.edits):
            if i % 24 == 0:
                state="".join(rng.choices(pieces,k=rng.randint(60,300)))
            elif i%9 != 0:
                start=rng.randint(0,len(state)) if i%3==2 else max(0,len(state)-rng.randint(0,17))
                stop=rng.randint(start,len(state)) if i%7==0 else start+rng.randint(0,5)
                state=state[:start]+"".join(rng.choices(pieces,k=rng.randint(0,6)))+state[stop:]
            yield state

    def check(seq,kind):
        path=folder/"edits.json"
        with path.open("w", encoding="utf8") as out:
            out.write("[")
            for i,val in enumerate(seq):
                doc=dict(text=val,ids=oracle.encode(val,add_special_tokens=False).ids,share=i%173!=32)
                if i:out.write(",\n")
                json.dump(doc,out,ensure_ascii=False)
            out.write("]\n")
        proc=subprocess.run([args.engine,"check-edits",args.model,path],text=True,capture_output=True)
        if proc.returncode:
            raise ValueError(f"Edit validation failed ({kind}). {proc.stdout[:150]} {proc.stderr[:90]}")
        data=json.loads(proc.stdout)
        data.update(kind=kind,speedup=data["fresh_ns"]/max(1,data["cached_ns"]))
        if kind=="edit-sequences" and args.edits>=100 and (not data["exact"] or not data["partial"]):
            raise ValueError("Edit workload did not exercise both warm paths")
        print(json.dumps(data,separators=(",",":")),file=sys.stderr,flush=True)
    check(edits(),"edit-sequences")
    # Common UTF-8 prefixes can stop in the middle of a scalar. Never
    # infer a word break merely from an ID boundary or a combining mark.
    for language,fragment in [
            ("cjk","東京の季節 和菓子の店 次の角で曲がります "),
            ("rtl","كلام عربي مع أرقام ٠١٢ وثلاثة أسطر "),
            ("lines","let x = 12\r\nx += 5\nreturn x\n"),
            ("numeric","123456789 ۱۲۳۴۵ १४३ ૦૧૮૯ ")]:
        base=(fragment*(80000//len(fragment)))[:78000]
        seq=[base+"a"+tail for tail in
             ("","b","β","🌱","🌲","bc","\u0301","1","2x","'ve","<|star","<|start|>","\r\n","")]
        seq+=seq[::-1]+[base[:-i]+"λ" for i in range(1,24)]
        check(seq,"edits-"+language)

    corpus=(ROOT/"blood-metal-graph/src/tokenizer.blood").read_text()*2
    for kind in ("repeat","append","replace"):
        sequence=[]
        for i in range(38):
            suffix="" if kind=="repeat" else f"entry {i} 🙂" if kind=="replace" else " ".join(["β"]*i)
            sequence.append(corpus+suffix)
        check(sequence,kind)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, default=ROOT / "blood-inference/blood-inference")
    p.add_argument("--model", type=Path, default=MODELS / "target")
    p.add_argument("--case", action="append")
    p.add_argument("--fuzz", type=int, default=0, help="number of seeded extra differential stress inputs")
    p.add_argument("--seed", type=int, default=0xAB13)
    p.add_argument("--baseline", type=Path, help="run a second Blood binary, alternating order")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--time-reference",action="store_true",help="Also time the loaded checkpoint tokenizer API on matched batches")
    p.add_argument("--edits",type=int,default=0,help="check prompt reuse and report cold vs cached encode time")
    p.add_argument("--stream", action="store_true", help="check every vocab slot plus fragmented UTF-8")
    p.add_argument("--generated", type=Path, action="append", default=[],
                   help="include local measure_blood, compare_decode or generate --json --ids continuations")
    p.add_argument("--no-reference", action="store_true")
    p.add_argument("--allow-mismatch", action="store_true", help="record pre-fix baseline")
    a = p.parse_args()
    if a.fuzz < 0 or (a.fuzz and a.no_reference):
        p.error("Fuzzing needs a nonnegative count and the checkpoint tokenizer")
    if a.time_reference and a.no_reference:
        p.error("Timing a reference requires the checkpoint tokenizer")
    if a.trials <= 0:
        p.error("Need a positive number of trials")
    oracle = None
    if not a.no_reference:
        from tokenizers import Tokenizer
        oracle = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    failures = 0
    with tempfile.TemporaryDirectory() as d:
        if a.edits:
            if a.edits<0 or oracle is None:
                p.error("Edit checks require the checkpoint tokenizer and a positive count")
            check_edits(a,oracle,Path(d))
        if a.stream or a.generated:
            if oracle is None:
                p.error("Streaming comparisons need the checkpoint tokenizer")
            check_stream(a, oracle, Path(d))
        corpora = [c for c in cases() if not a.case or c[0] in a.case]
        if a.case and set(a.case)-{c[0] for c in corpora}:
            p.error("Unknown case name")
        corpora.extend(fuzz_cases(a.fuzz, a.seed))
        engines = [("candidate", a.engine)]
        if a.baseline:
            engines.append(("baseline", a.baseline))
        for n in range(a.trials):
            for name, repeats, text in corpora:
                for kind, engine in engines[::1 if n%2 == 0 else -1]:
                    record = run(argparse.Namespace(engine=engine,model=a.model,time_reference=a.time_reference), Path(d)/"input.txt",
                                 name,repeats,text,oracle)
                    if not record.get("matches", True) or not record.get("decoded_match", True):
                        failures += 1
                    print(json.dumps(dict(record,variant=kind,trial=n), ensure_ascii=False), flush=True)
    if failures and not a.allow_mismatch:
        raise SystemExit(f"{failures} mismatching corpora")


if __name__ == "__main__":
    main()
