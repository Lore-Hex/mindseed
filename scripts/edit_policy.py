# SPDX-License-Identifier: Apache-2.0
"""Closed vocabulary for the public MS-50M editor. Never execute model-generated code."""

from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    kind: str
    width: int
    observations: int
    remaining: int
    protected: bool = True
    memory: bool = False
    attempts: int = 0
    result: str = "pending"

    def prompt(self):
        return (
            f"Edit tools: {self.kind} width {self.width}, observations {self.observations}.\n"
            f"Preserve text: {int(self.protected)}. Replay ready: {int(self.memory)}. "
            f"Budget: {self.remaining}.\n"
            f"Updates: {self.attempts}. Check: {self.result}.\nNext tool:"
        )


def teacher(s):
    """Reference policy for training and comparison only, never a model fallback."""
    if s.result in ("unsafe", "unchanged") or not s.observations:
        return "cancel"
    if s.result == "matched":
        return "accept"
    if s.kind == "readout":
        if s.remaining == 0 or s.attempts >= 2:
            return "cancel"
        return "search" if s.attempts else "greedy"
    if s.kind == "facts":
        if s.protected and not s.memory:
            return "sample" if s.remaining >= 3 else "cancel"
        if s.attempts == 0:
            return "fit" if s.remaining else "cancel"
        if s.result == "improved":
            return "refine" if s.remaining and s.attempts < 2 else "accept"
        return "cancel"
    raise ValueError("unknown edit family")


def samples(rng, widths, sizes):
    """Draw abstract tool receipts. No subject weights, names, facts or benchmark outputs."""
    while True:
        n, m = rng.choice(widths), rng.choice(sizes)
        budget = rng.randint(3, 8)
        if rng.random() < 0.5:
            yield State("readout", n, m, budget, False)
            yield State(
                "readout",
                n,
                m,
                budget - 1,
                False,
                attempts=1,
                result=rng.choice(("matched", "miss")),
            )
            yield State(
                "readout",
                n,
                m,
                budget - 2,
                False,
                attempts=2,
                result=rng.choice(("matched", "miss")),
            )
        else:
            protect = rng.random() < 0.75
            yield State("facts", n, m, budget, protect)
            if protect:
                budget -= 1
                yield State("facts", n, m, budget, protect, True)
            for i in (1, 2):
                yield State(
                    "facts",
                    n,
                    m,
                    budget - i,
                    protect,
                    protect,
                    i,
                    rng.choice(("improved", "improved", "improved", "unsafe")),
                )
        kind = rng.choice(("readout", "facts"))
        if rng.randrange(3) == 0:
            yield State(kind, n, rng.choice((0, m)), 0, kind == "facts")
        if rng.randrange(4) == 0:
            yield State(kind, n, m, budget, kind == "facts", result="unchanged")


def demonstrations(seed):
    import random

    # Disjoint shape ranges from the benchmark and the diagnostic state split.
    widths = [i for i in range(12, 1100) if i not in (64, 128, 256, 576, 896)]
    sizes = [i for i in range(1, 80) if i not in (12, 32)]
    for state in samples(random.Random(seed), widths, sizes):
        yield state.prompt(), teacher(state), None


class Controller:
    def __init__(self, build, tokenizer, device="mps"):
        import score_editor as e

        cache = e.local.cache_dir()
        path, plan = e.local.checked_build(cache, e.local.resolve_id(cache, build))
        name = plan["recipe"].removeprefix("public-ablation-v1:")
        wide = name in e.gpu.WIDE_RECIPES
        if (
            (not wide and name not in ("format-editor", "format-tools"))
            or plan["profile"] != ("ms-100m" if wide else "ms-50m")
            or (wide and plan["tokens"] not in (e.gpu.BUDGET, 2 * e.gpu.BUDGET))
            or plan["quant"] != "Q8_0"
            or plan["root"] != e.gpu.public_root(name)
        ):
            raise ValueError("unrecognized editor build")
        self.tok = e.sft.tokenizer(tokenizer)
        self.model = (
            e.sft.score_classroom.load_q8(path, dims=e.gpu.trial_shape(name)).to(device).eval()
        )
        self.meta = {"build": build, "sha256": e.local.file_hash(path), "recipe": name}
        self.generate = e.score.generate
        self.cache = {}

    def __call__(self, states):
        unseen = list(dict.fromkeys(s for s in states if s not in self.cache))
        if unseen:
            replies = self.generate(self.model, self.tok, [s.prompt() for s in unseen], 10)
            self.cache.update(zip(unseen, [s.strip() for s in replies], strict=True))
        return [self.cache[s] for s in states]
