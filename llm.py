"""The only file that talks to a model provider. Wire these two functions, nothing else changes.

complete(prompt, system=None, schema=None)
    schema is None  -> return the model's text (str)
    schema is given -> return a validated instance of that Pydantic model
                       (raise pydantic.ValidationError / ValueError if the output does not validate;
                        the agent loop catches ValueError and feeds the error back to the model)
embed(texts) -> list[list[float]]   one vector per input text

Add each call's token counts to USAGE so run.py can report cost per task.
test_smoke.py monkeypatches complete/embed with deterministic fakes.
"""
from pydantic import BaseModel

MODEL = "unset"  # name it here once wired; copied into results/metrics.json
USAGE = {"input_tokens": 0, "output_tokens": 0}


def complete(prompt: str, system: str | None = None, schema: type[BaseModel] | None = None):
    raise NotImplementedError("wire your provider here")


def embed(texts: list[str]) -> list[list[float]]:
    raise NotImplementedError("wire your provider here")
