"""python -m extractor [--model DIR] FILE...   (use '-' for stdin). Prints one JSON object per input."""
import argparse
import json
import sys
from pathlib import Path

from .pipeline import Extractor

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "electra"


def main() -> None:
    ap = argparse.ArgumentParser(prog="extractor", description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="directory with config.json, vocab.txt, model.safetensors")
    args = ap.parse_args()

    ex = Extractor(args.model)
    for f in args.files:
        text = sys.stdin.read() if f == "-" else Path(f).read_text(encoding="utf-8")
        out = {"file": f, **{k: v.to_dict() for k, v in ex.extract(text).items()}}
        print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
