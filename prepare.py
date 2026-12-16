"""Run the checked-in evaluation questions on the actual model at build time."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare():
    with TemporaryDirectory() as directory:
        os.environ["GGUF_PATH"] = str(Path(directory) / "smol.gguf")
        os.environ["MODEL_BACKEND"] = "embedded"

        from engine import BASE, CASES, VERSIONS, Engine, embedded

        embedded.download()
        lab = Engine()
        answers = {}
        for version in VERSIONS:
            answers[version] = {q: lab.answer(q, version) for q, _, _ in CASES}
            print(f"Evaluated {len(answers[version])} handbook questions with {version}", flush=True)
        (BASE / "evaluated.json").write_text(json.dumps(answers), encoding="utf-8")


if __name__ == "__main__":
    prepare()
