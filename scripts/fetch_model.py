"""Setup-time only: download pinned open weights from the Hugging Face Hub.

Not part of the inference path. Stdlib only. The safetensors file is read
directly by extractor/weights.py, so no conversion step (and no torch) is needed.

    python scripts/fetch_model.py                  # default model
    python scripts/fetch_model.py minilm electra   # several
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

# name -> (repo, pinned revision). All are SQuAD 2.0 extractive-QA checkpoints (CC-BY-4.0).
MODELS = {
    "minilm": ("deepset/minilm-uncased-squad2", "934656cdda79824eabf503ed56e15c01ddbdbe3f"),
    "bert": ("deepset/bert-base-uncased-squad2", "de4f1b1d909d2017cb1496327a0668aedbd848e3"),
    "electra": ("deepset/electra-base-squad2", "3a28cce3f99d27d7815d94e1f49325e97d03fc56"),
}
FILES = ["config.json", "vocab.txt", "tokenizer_config.json", "model.safetensors"]
ROOT = Path(__file__).resolve().parent.parent / "models"


def fetch(name: str) -> None:
    repo, rev = MODELS[name]
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dest = out / f
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{f}"
        print(f"{name}: {f}", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    h = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
    (out / "SOURCE.txt").write_text(f"{repo}@{rev}\nmodel.safetensors sha256={h}\n")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["minilm"]:
        fetch(n)
