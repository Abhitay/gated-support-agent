"""The only file that talks to a model provider.

complete(prompt, system=None, schema=None)
    schema is None  -> return the model's text (str)
    schema is given -> return a validated instance of that Pydantic model
                       (raise pydantic.ValidationError / ValueError if the output does not validate;
                        the agent loop catches ValueError and feeds the error back to the model)
embed(texts) -> list[list[float]]   one vector per input text

How it is wired (no API key, no fine-tuning anywhere):
  complete  record-and-replay through bridge.py. Answers come from Claude Sonnet / Haiku running as Claude
            Code agents; each answer is stored with the model that wrote it in .bridge/answers/. A request
            with no stored answer is written to .bridge/pending/ and raises Pending.
            SALT separates independent samples of the same prompt (run.py sets it per trial, for pass^k).
  embed     BAAI/bge-small-en-v1.5 (sentence-transformers, runs locally, off the shelf).
To use a paid API instead, replace `complete` with a real call; nothing else changes.
test_smoke.py monkeypatches complete/embed with deterministic fakes.
"""
import hashlib
import json

from pydantic import BaseModel

from bridge import ANSWERS, PENDING

MODEL = "Claude Sonnet (agent) / Haiku (simulated customer) via Claude Code agents, record-and-replay"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
USAGE = {"input_tokens": 0, "output_tokens": 0}  # chars/4 estimates; agents report no billed usage
SALT = ""
MISSES = set()


class Pending(Exception):
    """No stored answer for this request yet; it has been written to .bridge/pending/."""


def complete(prompt: str, system: str | None = None, schema: type[BaseModel] | None = None):
    req = {"system": system, "prompt": prompt, "schema": schema.model_json_schema() if schema else None}
    if SALT:
        req["sample"] = SALT
    key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:24]
    f = ANSWERS / f"{key}.json"
    if not f.exists():
        PENDING.mkdir(parents=True, exist_ok=True)
        p = PENDING / f"{key}.json"
        if not p.exists():
            p.write_text(json.dumps({"key": key, **req}))
        MISSES.add(key)
        raise Pending(key)
    out = json.loads(f.read_text())["output"]
    USAGE["input_tokens"] += len(prompt + (system or "")) // 4
    USAGE["output_tokens"] += len(out if isinstance(out, str) else json.dumps(out)) // 4
    if schema is None:
        return out
    return schema.model_validate_json(out) if isinstance(out, str) else schema.model_validate(out)


_embedder = []


def embed(texts: list[str]) -> list[list[float]]:
    if not _embedder:
        from sentence_transformers import SentenceTransformer
        _embedder.append(SentenceTransformer(EMBED_MODEL))
    return _embedder[0].encode(list(texts), normalize_embeddings=True, batch_size=32).tolist()
