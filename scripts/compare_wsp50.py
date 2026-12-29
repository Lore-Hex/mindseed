# SPDX-License-Identifier: Apache-2.0
"""Matched Q8 evaluation of local MS-50M checkpoints. No network or training."""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import reader_exam
import score_wsp50 as score

from mindseed import local, pack, train


def batch_answer(model, tok, prompts):
    enc = tok.encode(prompts, add_bos=True)
    enc = [ids if len(ids) <= 1008 else ids[:1] + ids[-1007:] for ids in enc]
    return score.generate_ids(model.to("mps"), tok, enc, 16, batch=8, require_eos=False)


def measure(path, tok, args):
    model = score.sft.score_classroom.load_q8(path)
    result = {"sha256": local.file_hash(path), "build": args.build_id or str(args.run)}
    if args.history_only:
        result["own_history"] = score.interactive(model.to("mps").eval(), tok, history=True)
        return result
    reading = reader_exam.paired_check(model, tok, args.dev, holdout=True,
                                       batch_answer=batch_answer if args.batch_reading else None)
    result["batch_reading"] = args.batch_reading
    if len(reading["order"]) != 400:
        raise ValueError("wrong reading split")
    result["reading"] = reading
    score.sft.log(reading=reading["both_correct"], answers=reading["exact_answers"])
    bits = score.sft.score_classroom.arc(path, args.llama.resolve(), args.arc, test=True, metal=True)
    if len(bits) != 2365:
        raise ValueError("wrong ARC split")
    result["arc"] = {"order": "".join(map(str, bits)), "correct": sum(bits), "n": len(bits)}
    score.sft.log(arc=sum(bits))
    model = model.to("mps").eval()
    for split in score.SPLITS:
        result[split] = score.external(model, tok, args.test, split)
    result["interactive"] = score.interactive(model, tok)
    result["host_stop"] = score.interactive(model, tok, stop_on_match=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path)
    group.add_argument("--build-id")
    parser.add_argument("--batch-reading", action="store_true", help="cached Metal greedy readout")
    parser.add_argument("--history-only", action="store_true",
                        help="separate diagnostic using only the model's previous turns")
    for arg in ("tokenizer", "test", "dev", "arc", "llama", "report"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.report.exists():
        raise FileExistsError(args.report)
    torch.set_num_threads(1)
    start = time.monotonic()
    tok = score.sft.tokenizer(args.tokenizer)
    if args.run:
        args.device = "cpu"
        model = score.load(args)
        with tempfile.TemporaryDirectory(dir=args.report.parent) as tmp:
            path = Path(tmp) / "tuned.gguf"
            train.export(model, tok, local.PROFILES["ms-50m"], path, direct_q8=True)
            result = measure(path, tok, args)
    else:
        cache = local.cache_dir()
        path, plan = local.checked_build(cache, local.resolve_id(cache, args.build_id))
        if (plan["profile"] != "ms-50m" or plan["quant"] != "Q8_0" or
                plan["recipe"] not in {"public-read400-v1:format", "public-ablation-v1:format-wsp",
                                       "public-ablation-v1:format-editor", "public-ablation-v1:format-tools"}):
            raise ValueError("expected Format or WSP Q8 build")
        result = measure(path, tok, args)
    result["elapsed"] = time.monotonic() - start
    pack.atomic(args.report, pack.canonical(result))
    score.sft.log(**{k: result[k] for k in ("interactive", "host_stop", "own_history", "elapsed")
                     if k in result})


if __name__ == "__main__":
    main()
