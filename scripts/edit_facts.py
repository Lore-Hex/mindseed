# SPDX-License-Identifier: Apache-2.0
"""Edit a local, pinned language model with approved facts. No network or retrieval."""

import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import openwsp_facts as f
from edit_policy import Controller


def read_facts(path):
    with path.open("rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError("fact file exceeds 64 KiB")
    facts = json.loads(data)
    if (
        not isinstance(facts, list)
        or not 1 <= len(facts) <= 16
        or not all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(v, str) and len(v) <= 256 for v in pair)
            for pair in facts
        )
    ):
        raise ValueError("expected 1-16 [key, value] string pairs")
    return facts


def base_id(transfer):
    digest = (f.SMOL if transfer else f.QWEN)["model.safetensors"]
    return torch.tensor(list(bytes.fromhex(digest)), dtype=torch.uint8)


def save_rows(path, weight, indices, transfer):
    from safetensors.torch import save

    blob = save(
        {
            "base": base_id(transfer),
            "indices": indices.cpu(),
            "rows": weight.index_select(0, indices.to(weight.device)).cpu(),
        }
    )
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
        out.write(blob)


@contextmanager
def load_rows(path, model, transfer):
    from safetensors.torch import load

    # At most 16 answers of 12 tokens each, plus EOS, for the pinned subjects.
    with path.open("rb") as stream:
        data = stream.read(512 * 1024 + 1)
    if len(data) > 512 * 1024:
        raise ValueError("oversized patch")
    tensors = load(data)
    if (
        set(tensors) != {"base", "indices", "rows"}
        or tensors["base"].dtype != torch.uint8
        or not torch.equal(tensors["base"], base_id(transfer))
    ):
        raise ValueError("wrong base model")
    indices, rows = tensors["indices"], tensors["rows"]
    weight = model.get_output_embeddings().weight
    if (
        indices.dtype != torch.long
        or indices.ndim != 1
        or not 1 <= len(indices) <= 193
        or indices[0] < 0
        or indices[-1] >= len(weight)
        or not (indices[1:] > indices[:-1]).all()
        or rows.shape != (len(indices), weight.shape[1])
        or rows.dtype != weight.dtype
        or not torch.isfinite(rows).all()
    ):
        raise ValueError("invalid patch rows")
    indices = indices.to(weight.device)
    with f.private_readout(model) as weight:
        weight.index_copy_(0, indices, rows.to(weight.device))
        yield indices, {"loaded_rows": len(indices)}


def verify(model, tok, facts, checks):
    # These queries are never passed to the fit or controller.
    probes = [(f"Please answer briefly: what is the {key}?", value) for key, value in facts]
    probes.extend(checks)
    replies = f.generate(model, tok, [f.chat(tok, q) for q, _ in probes])
    failed = [
        i + 1
        for i, ((_, expected), reply) in enumerate(zip(probes, replies, strict=True))
        if reply.rstrip(".!") != expected.lower().rstrip(".!")
    ]
    if failed:
        raise ValueError(f"exact response checks failed at positions {failed}; not saving")


@torch.inference_mode()
def run(args):
    facts = read_facts(args.facts) if args.facts else []
    model, tok = f.load_subject(args)
    protect = [f.chat(tok, q) for q in args.protect]
    kept = f.generate_raw(model, tok, protect) if protect else []
    if args.facts:
        choose = Controller(args.build, args.tokenizer, args.device)
        transaction = f.temporary_edit(model, tok, facts, "precise", choose, protect=protect)
    else:
        transaction = load_rows(args.patch, model, args.transfer)
    prompts = [f.chat(tok, q) for q in args.ask]
    before = f.generate_raw(model, tok, prompts)
    with transaction as (indices, info):
        if args.facts and not info["accepted"]:
            raise ValueError("editor declined change")
        if protect:
            if f.generate_raw(model, tok, protect) != kept:
                raise ValueError("protected reply changed; rejecting edit")
            info["protected_replies"] = len(kept)
        after = f.generate_raw(model, tok, prompts)
        print(json.dumps({"edit": info, "before": before, "after": after}, indent=2))
        if args.save or args.check:
            verify(model, tok, facts, args.check)
        if args.save:
            save_rows(args.save, model.get_output_embeddings().weight, indices, args.transfer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--transfer", action="store_true", help="use SmolLM2 instead of Qwen")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--facts", type=Path, help="JSON list of approved [key, value] pairs")
    source.add_argument("--patch", type=Path, help="reopen your own saved rows")
    parser.add_argument("--build")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--ask", action="append", required=True)
    parser.add_argument(
        "--protect",
        action="append",
        default=[],
        metavar="QUESTION",
        help="preserve the base model's exact reply, or reject the edit",
    )
    parser.add_argument(
        "--check", nargs=2, action="append", default=[], metavar=("QUESTION", "ANSWER")
    )
    parser.add_argument(
        "--save", type=Path, help="new private safetensors file; requires exact checks"
    )
    args = parser.parse_args()
    if args.facts and not (args.build and args.tokenizer):
        parser.error("--facts requires --build and --tokenizer")
    if args.patch and (args.save or args.build or args.tokenizer):
        parser.error("--patch only needs the subject, no controller or save option")
    if args.save and args.save.exists():
        parser.error("patch already exists")
    if (
        len(args.ask) > 32
        or len(args.check) > 16
        or len(args.protect) > 16
        or any(
            not text.strip() or len(text) > 512
            for text in args.ask + args.protect + [item for pair in args.check for item in pair]
        )
    ):
        parser.error(
            "up to 32 questions, 16 checks and 16 protected replies; fields 1-512 characters"
        )
    run(args)
