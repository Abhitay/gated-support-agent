"""Record-and-replay bridge: Claude (Sonnet/Haiku, run as Claude Code agents) answers the LLM calls, no API key.

llm.complete() never calls a provider. On a cache miss it writes the request to .bridge/pending/ and raises
llm.Pending; the pipeline skips that item for now. Agents answer batches of pending requests, `ingest`
validates the answers and files them under .bridge/answers/, and the next `python run.py` replays them and
moves on to the requests that depended on them. Repeat until nothing is pending; that last run is the result.

    python bridge.py status
    python bridge.py batch --model haiku --size 20 [--match "You route questions"]   # -> .bridge/batches/*.json
    python bridge.py ingest                                                           # *.out.json -> answers/

Every answer is stored with the model that produced it, so the results can say exactly what answered what.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

BRIDGE = Path(__file__).parent / ".bridge"
PENDING, ANSWERS, BATCHES = BRIDGE / "pending", BRIDGE / "answers", BRIDGE / "batches"


def _pending():
    return sorted(PENDING.glob("*.json"), key=lambda p: p.stat().st_mtime) if PENDING.exists() else []


def _batched():
    keys = set()
    for f in BATCHES.glob("b*.json"):
        if not f.name.endswith(".out.json"):
            keys |= {r["key"] for r in json.loads(f.read_text())}
    return keys


def status():
    pend = [json.loads(p.read_text()) for p in _pending()]
    n_ans = len(list(ANSWERS.glob("*.json"))) if ANSWERS.exists() else 0
    print(f"answered {n_ans}, pending {len(pend)}, of which already in a batch {len(_batched() & {r['key'] for r in pend})}")
    for sys_, n in Counter((r["system"] or "(no system)")[:70].replace("\n", " ") for r in pend).most_common():
        print(f"  {n:4}  {sys_}")


def batch(model, size, match=None):
    BATCHES.mkdir(parents=True, exist_ok=True)
    done = _batched()
    todo = [r for r in (json.loads(p.read_text()) for p in _pending())
            if r["key"] not in done and (not match or match in (r["system"] or "") + r["prompt"])]
    start = len([f for f in BATCHES.iterdir() if f.name.startswith("b") and ".out." not in f.name])
    paths = []
    for i in range(0, len(todo), size):
        p = BATCHES / f"b{start + len(paths) + 1:04d}-{model}.json"
        p.write_text(json.dumps(todo[i:i + size], indent=1))
        paths.append(p)
    print("\n".join(str(p) for p in paths) or "nothing to batch")
    return paths


def _valid(output, schema):
    if schema is None:
        return isinstance(output, str) and output.strip() != ""
    if isinstance(output, str):
        output = json.loads(output)
    import jsonschema
    jsonschema.validate(output, schema)
    return True


def ingest():
    ANSWERS.mkdir(parents=True, exist_ok=True)
    ok = bad = 0
    for out in sorted(BATCHES.glob("b*.out.json")):
        src = out.with_name(out.name.replace(".out.json", ".json"))
        if not src.exists():  # the agent rewrote its output after an earlier ingest: re-read the archived batch
            src = src.with_suffix(".done")
        model = src.stem.split("-", 1)[1]
        reqs = {r["key"]: r for r in json.loads(src.read_text())}
        answers = {a["key"]: a["output"] for a in json.loads(out.read_text())}
        for key, req in reqs.items():
            if (ANSWERS / f"{key}.json").exists():
                continue
            try:
                if key not in answers or not _valid(answers[key], req["schema"]):
                    raise ValueError("missing or empty")
                (ANSWERS / f"{key}.json").write_text(json.dumps({"output": answers[key], "model": model}))
                (PENDING / f"{key}.json").unlink(missing_ok=True)
                ok += 1
            except Exception as e:  # stays pending; it goes into the next batch
                bad += 1
                print(f"rejected {key} ({src.name}): {str(e)[:120]}")
        if src.suffix == ".json":
            src.rename(src.with_suffix(".done"))
        out.rename(out.with_suffix(".done"))
    print(f"ingested {ok}, rejected {bad}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "batch", "ingest"])
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--size", type=int, default=20)
    ap.add_argument("--match")
    a = ap.parse_args()
    {"status": status, "ingest": ingest, "batch": lambda: batch(a.model, a.size, a.match)}[a.cmd]()
