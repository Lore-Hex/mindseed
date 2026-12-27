# SPDX-License-Identifier: Apache-2.0
"""Local, reproducible tokenizer and token streams. Not a weight distribution format."""
import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mindseed import local, pack


def documents(store, root):
    m = pack.load(store / "manifests" / (root + ".json"), root)
    for f in m["files"]:
        if len(f["chunks"]) != 1:
            raise ValueError("each record group must fit one verified chunk")
        for block in pack.read_file(store, f):
            yield [json.loads(line)["text"] for line in block.split(b"\n") if line]


def fit(recipe, store, vocab_size=25600):
    def samples():
        for name, root in recipe["roots"].items():
            left = round(8_000_000 * recipe["targets"][name] / sum(recipe["targets"].values()))
            for group in documents(store, root):
                for doc in group:
                    sample = doc[:min(left, 4096)]
                    yield sample
                    left -= len(sample)
                    if left <= 0:
                        break
                if left <= 0:
                    break

    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=samples(), model_writer=buf, model_type="bpe",
        normalization_rule_name="identity", remove_extra_whitespaces=False,
        byte_fallback=True, character_coverage=0.9995, hard_vocab_limit=True,
        max_sentence_length=32768, vocab_size=vocab_size, num_threads=1,
        shuffle_input_sentence=False, minloglevel=2,
    )
    return buf.getvalue()


def tokenize(tok, groups, output, target, threads):
    # One extra input token makes exactly target shifted labels, including EOS/BOS.
    count = 0
    h = hashlib.sha256()
    start = time.monotonic()
    with output.open("wb") as stream:
        for index, group in enumerate(groups):
            docs = [doc[i:i+8192] for doc in group for i in range(0, len(doc), 8192)]
            arrays = tok.encode(docs, add_bos=True, add_eos=True, num_threads=threads,
                                return_type="numpy")
            ids = np.concatenate(arrays)[:target + 1 - count].astype("<u2")
            stream.write(ids)
            h.update(ids)
            count += len(ids)
            if index % 10 == 0 or count == target + 1:
                print(output.stem, count - 1, "/", target,
                      round(count / (time.monotonic() - start)), "tokens/s", flush=True)
            if count == target + 1:
                return h.hexdigest()
    raise ValueError(f"not enough verified text: {count - 1} of {target} targets; no recycling")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--profile", choices=("ms-124m", "ms-50m", "ms-100m"), default="ms-124m")
    p.add_argument("--shards", type=Path, help="Local pinned parquet directory for 50M/100M validation")
    args = p.parse_args()
    small = args.profile in ("ms-50m", "ms-100m")
    if small != bool(args.shards):
        p.error("use --shards only and always with --profile ms-50m or ms-100m")
    recipe = json.loads((REPO / "data/mix.json").read_bytes())
    if sum(recipe["targets"].values()) != 1_000_000_000:
        raise ValueError("incorrect target budget")
    dest = args.output
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    print("Fitting public tokenizer", flush=True)
    model = fit(recipe, args.store, 8192 if small else 25600)
    if (dest / "tokenizer.model").exists() and local.file_hash(dest / "tokenizer.model") != pack.digest(model):
        raise ValueError("refusing to overwrite another tokenizer; use a separate output directory")
    tok = spm.SentencePieceProcessor(model_proto=model)
    pack.atomic(dest / "tokenizer.model", model)
    recipe["vocab_sha256"] = pack.digest(model)
    recipe["sha256"] = {}
    for name, root in recipe["roots"].items():
        path = dest / (name + ".u16")
        receipt = dest / (name + ".receipt")
        target = recipe["targets"][name]
        ident = pack.digest(pack.canonical([recipe["format"], root, target, recipe["vocab_sha256"]]))
        if receipt.is_file() and path.is_file():
            stamp = json.loads(receipt.read_bytes())
            if stamp["id"] == ident and local.file_hash(path) == stamp["sha256"]:
                recipe["sha256"][name] = stamp["sha256"]
                continue
        tmp = path.with_suffix(".building")
        checksum = tokenize(tok, documents(args.store, root), tmp, target, args.threads)
        tmp.replace(path)
        pack.atomic(receipt, pack.canonical({"id": ident, "sha256": checksum}))
        recipe["sha256"][name] = checksum
    if small:
        sys.path.insert(0, str(REPO / "scripts"))
        from slot_mix import prepare_eval

        prepare_eval(args.shards, model, dest)
        recipe["heldout_sha256"] = local.file_hash(dest / "heldout.u16")
    recipe["root"] = pack.digest(pack.canonical(recipe))
    pack.atomic(dest / "mix.json", pack.canonical(recipe))
    print(json.dumps(recipe, indent=2))


if __name__ == "__main__":
    main()
