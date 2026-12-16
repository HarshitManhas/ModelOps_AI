"""SmolLM2 inference for a CPU-only Linux function. No provider credentials."""
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

NAME = "SmolLM2-360M-Instruct · Q4_K_M"
REPO = "bartowski/SmolLM2-360M-Instruct-GGUF"
REVISION = "7be6f65f1db715fe5dc5a4634c0d459b4eed42ec"
FILENAME = "SmolLM2-360M-Instruct-Q4_K_M.gguf"
DIGEST = "2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2"
WEIGHTS = Path(os.getenv("GGUF_PATH") or (
    Path("/tmp") / f"{DIGEST}.gguf" if os.getenv("VERCEL") == "1"
    else Path(__file__).with_name("model.gguf")
))
LOCK = Lock()


def download():
    import shutil
    from urllib.request import urlopen

    target = WEIGHTS.with_suffix(".part")
    try:
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{FILENAME}"
        with urlopen(url, timeout=120) as response, target.open("wb") as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
        with target.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
                raise ValueError("GGUF checksum mismatch")
        target.replace(WEIGHTS)
        print(f"Verified {FILENAME} ({WEIGHTS.stat().st_size} bytes)")
    finally:
        target.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def model():
    from llama_cpp import Llama

    if not WEIGHTS.exists() and os.getenv("VERCEL") == "1":
        import fcntl
        with WEIGHTS.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not WEIGHTS.exists():
                download()
    return Llama(model_path=str(WEIGHTS), n_ctx=1024, n_threads=2, n_threads_batch=2,
                 n_batch=256, n_gpu_layers=0, verbose=False, seed=42)


def infer(prompt, question, passage):
    """Constrain greedy generation to source quotations or an explicit refusal."""
    from llama_cpp import LlamaGrammar

    question = re.sub(r"<\|[^>]*\|>", "", question)
    system = ("You answer handbook questions by quoting the source exactly. "
              + prompt + " Copy the answer starting with the first word of the source. For unrelated material emit [skip].")
    user = f"Question: {question}\nSource: {passage}"
    context = (f"<|im_start|>system\n{system}<|im_end|>\n"
               f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
    choices = [passage, "[skip]"]
    if "first sentence" in prompt and ". " in passage:
        choices.append(passage.split(". ")[0] + ".")
    rule = "root ::= " + " | ".join(json.dumps(t, ensure_ascii=False) for t in choices)
    with LOCK:
        llm = model()
        grammar = LlamaGrammar.from_string(rule, verbose=False)
        result = llm.create_completion(context, max_tokens=100, temperature=0,
                                       grammar=grammar, stop=["<|im_end|>"])
    return result["choices"][0]["text"].strip(), result["usage"]["total_tokens"]


if __name__ == "__main__":
    download()
