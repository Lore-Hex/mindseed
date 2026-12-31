# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_8gpu as gpu
import bench_reader as bench
import prepare_classroom
import prepare_extract as extract
import prepare_reader as reader
import reader_exam

from mindseed import mix


def test_extract_curriculum_no_spurious_negatives():
    import random

    rng = random.Random(42)
    rows = [("[T] Before. First. Second. After.\nQuestion: Where?\nAnswer:", ["First. Second"]),
            ("[T] Unknown.\nQuestion: When?\nAnswer:", [])]
    short, = extract.examples(rows, 0, rng)
    assert short == ("[T] First. Second.\nQuestion: Where?\nAnswer:", "First. Second", True)
    longer, = extract.examples(rows, 1, rng)
    assert longer[0] == rows[0][0]
    assert next(extract.examples(rows, None, rng))[0] == rows[0][0]
    assert list(extract.examples(rows, 0, rng, grounded=True)) == [short]
    assert list(extract.examples(rows, None, rng, grounded=True))[-1] == (
        rows[1][0], "Not stated.", False)


@pytest.mark.parametrize("name,weight", [("grounded", 32), ("grounded-16", 16)])
def test_grounded_targets(name, weight):
    torch = pytest.importorskip("torch")
    assert gpu.PUBLIC_RANKS[name] == gpu.GROUNDED_PIN != gpu.PUBLIC_RANKS["extract"]
    ids = np.array([[[1, 2 + 2 * gpu.VOCAB, 3 + gpu.VOCAB, 4, 5]]], dtype=np.int16)
    batches = gpu.DeviceBatches(ids, np.array([[3]]), "cpu", refusal_weight=gpu.REFUSAL_WEIGHTS[name])
    x = torch.empty((1, 4), dtype=torch.long)
    y = torch.empty_like(x)
    w = torch.empty_like(x, dtype=torch.bfloat16)
    batches.copy(0, x, y, w)
    assert x.tolist() == [[1, 2, 3, 4]]
    assert y.tolist() == [[2, 3, 4, -100]]
    assert w.tolist() == [[weight, 32, 1, 1]]


def test_flat_clipping_matches_reference_and_latches_failure():
    torch = pytest.importorskip("torch")
    finite = torch.tensor(True)
    for size in (0., 0.1, 3.):
        flat = torch.tensor([size, size, size, 0.])
        params = [torch.zeros(2), torch.zeros(2)]
        for p, grad in zip(params, flat.chunk(2), strict=True):
            p.grad = grad.clone()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        gpu.clip_flat(flat, finite)
        torch.testing.assert_close(flat, torch.cat([p.grad for p in params]))
        assert finite
    gpu.clip_flat(torch.tensor([float("inf")]), finite)
    gpu.clip_flat(torch.ones(4), finite)
    assert not finite


def test_span_followups_never_copy_last_answer_or_cross_passages():
    import random

    rows = [("[A] Red and blue.\nQuestion: Which first?\nAnswer:", ["Red"]),
            ("[A] Red and blue.\nQuestion: Which last?\nAnswer:", ["blue"]),
            ("[A] Red and blue.\nQuestion: When?\nAnswer:", []),
            ("[B] Yellow.\nQuestion: Which?\nAnswer:", ["Yellow"])]
    pairs = list(extract.followups(rows, random.Random(42)))
    assert len(pairs) == 2
    for prompt, answer, positive in pairs:
        assert positive and prompt.startswith("[A]") and prompt.count("Question:") == 2
        assert "When?" not in prompt and answer not in prompt.split("Question:")[1]
        assert ("Which first?" in prompt.split("Question:")[-1]) == (answer == "Red")


def test_span_start_class_weight_and_input_mask():
    import collections

    torch = pytest.importorskip("torch")

    class Tokens:
        def encode(self, items, **kwargs):
            return [[1, 7] if kwargs.get("add_bos") else [8191, 4, 2] for _ in items]

    rows = [("a", "b", True), ("x", "Not stated.", False)]
    encoded = list(extract.encode(Tokens(), rows, collections.Counter(), span=True))
    ids = np.asarray([encoded], dtype=np.int16)
    assert ids.max() == 32767
    data = gpu.DeviceBatches(ids, np.array([[4, 4]]), "cpu", refusal_weight=16, span=True)
    x = torch.empty((2, 4), dtype=torch.long)
    y = torch.empty_like(x)
    weights = torch.empty_like(x, dtype=torch.bfloat16)
    data.copy(0, x, y, weights)
    assert x.tolist() == [[1, 7, 8191, 4]] * 2
    assert y.tolist() == [[7, 8191, 4, 2]] * 2
    assert weights.tolist() == [[1, 96, 32, 32], [1, 16, 16, 16]]


def test_boot_prefetch_pins_one_public_rank_and_propagates_errors(monkeypatch):
    for name in ("torch", "gguf", "sentencepiece"):
        pytest.importorskip(name)
    args = gpu.parse_args(["cache", "kernels", "--public-mix", "span-early"])
    seen = []

    def read(folder, manifest, rank, steps):
        seen.append((folder, manifest["root"], rank, steps))
        if rank != 6:
            raise ValueError("rank cache integrity failure")
        return "ids", "valid"

    monkeypatch.setattr(gpu, "stage_cached", read)
    ids, valid, seconds = gpu.boot_inputs(args, 6)
    assert seen == [(Path("cache"), gpu.public_root("span-early"), 6, gpu.STEPS)]
    assert (ids, valid) == ("ids", "valid") and seconds >= 0
    with pytest.raises(ValueError, match="integrity failure"):
        gpu.boot_inputs(args, 3)
    private = gpu.parse_args(["cache", "kernels", "--private-return"])
    with pytest.raises(ValueError, match="eight-rank"):
        gpu.boot_inputs(private, 0)
    assert len(seen) == 2


def test_boot_inventory_requires_distinct_b300s():
    pytest.importorskip("nacl")
    import public_boot

    devices = [f"NVIDIA B300 SXM6, GPU-{i}" for i in range(8)]
    assert public_boot.inventory("\n".join(devices))
    for invalid in (devices[:7], devices[:7] + [devices[0]], ["H100, GPU-8", *devices[:7]], [""]):
        assert not public_boot.inventory("\n".join(invalid))


def test_boot_reports_partial_inventory_once_and_never_starts(monkeypatch, capsys):
    from types import SimpleNamespace

    pytest.importorskip("nacl")
    import public_boot

    clock = iter((0, 1, 2, 151))
    monkeypatch.setattr(public_boot, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None))
    devices = "\n".join(f"NVIDIA B300 SXM6, GPU-{i}" for i in range(7))
    monkeypatch.setattr(public_boot.subprocess, "check_output", lambda *a, **kw: devices)
    monkeypatch.setattr(public_boot.ctypes, "CDLL", lambda *_: pytest.fail("unexpected CUDA initialization"))
    with pytest.raises(TimeoutError, match="7 rows"):
        public_boot.wait_for_gpus()
    error = capsys.readouterr().err
    assert error.count("7 rows") == 1 and "GPU-" not in error


def test_extract_only_changes_target_weights():
    torch = pytest.importorskip("torch")
    assert extract.FLAG == gpu.VOCAB
    ids = np.array([[[2, 3, 4 + gpu.VOCAB, 5 + gpu.VOCAB, 6]]], dtype=np.int16)
    batches = gpu.DeviceBatches(ids, np.array([[3]]), "cpu")
    x = torch.empty((1, 4), dtype=torch.long)
    y = torch.empty_like(x)
    w = torch.empty_like(x, dtype=torch.bfloat16)
    batches.copy(0, x, y, w)
    assert x.tolist() == [[2, 3, 4, 5]]
    assert y.tolist() == [[3, 4, 5, -100]]
    assert w.tolist() == [[1, 32, 32, 1]]
    assert ids.max() == 5 + gpu.VOCAB


def test_extract_requires_pinned_overlay(tmp_path):
    (tmp_path / "mix.json").write_text('{"root":"other"}')
    with pytest.raises(ValueError, match="wrong Extract overlay"):
        extract.batches(None, None, tmp_path, 128)


def test_single_preserves_steps_and_masks(monkeypatch):
    monkeypatch.setattr(gpu, "ROWS", 2)
    monkeypatch.setattr(gpu, "LENGTH", 4)

    def cached(folder, manifest, rank, steps):
        ids = np.stack([np.full((2, 5), 10 * i + rank) for i in range(steps)])
        counts = np.full((steps, 2), 4)
        if rank == 7:
            counts[-1, 1] = 1
        return ids, counts

    monkeypatch.setattr(gpu, "stage_cached", cached)
    ids, counts = gpu.stage_single(None, None, 2)
    assert ids[:, 0, 0].tolist() == list(range(8)) + list(range(10, 18))
    assert counts.reshape(2, -1).sum(1).tolist() == [64, 61]
    job = ["mix", "kernels", "--public-mix", "extract", "--single"]
    assert not gpu.parse_args(job).fused_qk
    for flags in (job + ["--private-return"], job + ["--fused-qk"],
                  ["mix", "kernels", "--single"]):
        with pytest.raises(SystemExit):
            gpu.parse_args(flags)


def test_cannot_substitute_a_split_or_unverified_data(tmp_path):
    path = tmp_path / "dev.json"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="wrong SQuAD"):
        list(reader.questions(path))
    (tmp_path / "mix.json").write_bytes(b'{"root":"caller"}')
    with pytest.raises(ValueError, match="wrong Reader"):
        reader.verify(tmp_path)


def test_complete_questions_never_split_or_repeated():
    data = [np.full(n, i) for i, n in enumerate([5, 5, 2, 3, 1])]
    rows = reader.group(data, 8)
    assert all(sum(map(len, row)) <= 8 for row in rows)
    assert sorted(id(doc) for row in rows for doc in row) == sorted(map(id, data))
    with pytest.raises(ValueError):
        reader.group([np.zeros(9)], 8)


@pytest.mark.parametrize("books", [True, False])
@pytest.mark.parametrize("qa", [True, False])
def test_exact_allocations(monkeypatch, books, qa):
    def verify_books(_, *, books_only):
        assert books_only
        return {"root": "book", "targets": prepare_classroom.TARGETS}

    monkeypatch.setattr(prepare_classroom, "verify", verify_books)
    monkeypatch.setattr(reader, "verify", lambda _: {reader.QA: 31_121_408})
    targets, _ = bench.recipe(books, qa)
    assert sum(targets.values()) == 10**9
    assert ("khan" in targets) == books
    assert ("cosmopedia-v2" in targets) != books
    assert targets["python-edu"] == mix.TARGETS["python-edu"]
    assert (reader.QA in targets) == qa


@pytest.mark.parametrize("halfway", [False, True])
def test_partitions_preserve_targets_including_last_mask(halfway):
    targets = {"books": 100*1024, reader.QA: 16*1024, "web": 56*1024+512}
    streams = {name: np.arange(size+1) % 8192 for name, size in targets.items()}
    cuts, plan = bench.schedule(targets, 16, halfway=halfway)
    sources, offsets, lengths = plan
    assert reader.QA in targets
    cutoff = len(sources) // 2 if halfway else cuts[2]
    assert not (sources[:cutoff] == sorted(targets).index(reader.QA)).any()
    for number, name in enumerate(sorted(targets)):
        idx = (sources == number) & (lengths > 0)
        assert lengths[idx].sum() == targets[name]
        np.testing.assert_array_equal(np.sort(offsets[idx]), np.arange(0, targets[name], 1024))
    full, mask = bench.partition(plan, streams, 0, 1)
    for world in bench.WORLD_SIZES:
        for rank in range(world):
            data, counts = bench.partition(plan, streams, rank, world)
            np.testing.assert_array_equal(full[:, rank::world], data)
            np.testing.assert_array_equal(mask[:, rank::world], counts)
            for context in (256, 512, 1024):
                labels = data[:, :, 1:].reshape(-1, context)
                inputs = data[:, :, :-1].reshape(-1, context)
                np.testing.assert_array_equal(inputs[:, 1:], labels[:, :-1])


def test_exam_is_repeatable_and_changed_editions_need_new_answers():
    cases = list(reader_exam.cases())
    assert cases == list(reader_exam.cases())
    assert len(cases) == 24
    key = {case.prompt: case.expected for case in cases if case.kind != "citation"}
    # The citation trial reuses an answer but supplies different candidate evidence.
    answers = {(case.prompt, case.options): case.expected for case in cases}
    result = reader_exam.score(lambda p, options: answers[p, options])
    assert result["both_editions_correct"] == 4 and result["correct"] == 24
    assert len(key) == 20
    for a, b in zip(cases[::6], cases[1::6], strict=True):
        assert a.options[a.expected] != b.options[b.expected]


def test_squad_scoring_uses_all_references_and_token_multiplicity():
    score = reader_exam.squad_scores
    assert score("The Red, Green!", ["blue", "red green"]) == (1, 1)
    assert score("one one", ["one two"]) == (0, .5)
    assert score("blue", ["red or blue", "yellow blue"]) == (0, pytest.approx(2/3))
    assert score("", []) == (1, 1)
    assert score("a", ["the"]) == (1, 1)
    assert score("blue", []) == (0, 0)
    assert score("", ["blue"]) == (0, 0)


def test_squad_reports_blank_and_refusal_separately(monkeypatch):
    rows = [("Q1", ["west"]), ("Q2", []), ("Q3", []), ("Q4", ["north"])]
    replies = {"Q1": "West.", "Q2": "Not stated.", "Q3": "", "Q4": "Not stated."}
    monkeypatch.setattr(reader, "questions", lambda path, dev: iter(rows) if dev else None)
    monkeypatch.setattr(reader_exam, "greedy_answer", lambda model, tok, q: replies[q])

    class Tokenizer:
        def encode(self, prompt, add_bos):
            return [1] * (1100 if prompt == "Q3" else 20)

    result = reader_exam.reading_test(None, Tokenizer(), None, per_class=None)
    assert result["absent"] == 1
    assert result["false_refusals"] == 1
    metrics = result["squad_v2"]
    assert metrics["split"] == "dev"
    assert metrics["counts"] == {"answerable": 2, "absent": 2}
    assert metrics["blank"] == metrics["left_truncated"] == 1
    assert metrics["answerable_f1"] == 50
    assert metrics["absent_exact"] == 100
    assert metrics["exact"] == metrics["f1"] == 75


def test_additional_items_are_disjoint_after_context_filter(monkeypatch):
    rows = [(str(i), ["yes"] if i % 2 else []) for i in range(16)]
    seen = set()
    monkeypatch.setattr(reader, "questions", lambda path, dev: iter(rows))

    def reply(model, tok, prompt):
        assert prompt not in seen
        seen.add(prompt)
        return "yes"

    class Tokenizer:
        def encode(self, prompt, add_bos):
            return [1] * (1100 if prompt in {"1", "4"} else 8)

    monkeypatch.setattr(reader_exam, "greedy_answer", reply)
    reader_exam.reading_test(None, Tokenizer(), None, 2)
    result = reader_exam.reading_test(None, Tokenizer(), None, 5, skip_per_class=2)
    assert len(seen) == 14 and not seen.intersection({"1", "4"})
    assert result["squad_v2"]["counts"] == {"answerable": 5, "absent": 5}
    with pytest.raises(ValueError, match="full dev"):
        reader_exam.reading_test(None, Tokenizer(), None, None, skip_per_class=2)


def test_answer_only_score_excludes_previous_questions(monkeypatch):
    import random

    rows = [(str(i), ["gold"]) for i in range(352)] + [("absent", [])]
    random.Random(1997).shuffle(rows)
    expected = [prompt for prompt, answers in rows if answers][224:]
    monkeypatch.setattr(reader, "questions", lambda path, dev: iter(
        [(str(i), ["gold"]) for i in range(352)] + [("absent", [])]))
    seen = []

    def answer(model, tok, prompt):
        seen.append(prompt)
        return ("Not stated.", "", "gold", "wrong")[len(seen) % 4]

    class Tok:
        def encode(self, text, add_bos):
            return [1, 2]

    monkeypatch.setattr(reader_exam, "greedy_answer", answer)
    assert reader_exam.span_check(None, Tok(), None) == {
        "n": 128, "exact_answers": 32, "refused_or_blank": 64, "exact": 25.0, "f1": 25.0}
    assert seen == expected


def test_paired_check_requires_different_answers_and_new_passages(monkeypatch):
    rows = [(f"prior\nQuestion: {i}", ["gold"]) for i in range(352)]
    rows += [("prior\nQuestion: new", ["blue"]), ("prior\nQuestion: other", ["red"])]
    for i in range(64):
        rows += [(f"{i}\nQuestion: first", ["red", "crimson"]),
                 (f"{i}\nQuestion: equivalent", ["The crimson", "purple"]),
                 (f"{i}\nQuestion: second", ["blue"])]

    def answer(model, tok, prompt):
        passage, query = prompt.split("\nQuestion: ")
        assert query in ("first", "second")
        return "blue" if query == "second" and int(passage) % 2 else "red"

    monkeypatch.setattr(reader_exam, "answerable_rows", lambda tok, dev: iter(rows))
    monkeypatch.setattr(reader_exam, "greedy_answer", answer)
    assert reader_exam.paired_check(None, None, None) == {
        "pairs": 64, "exact_answers": 96, "both_correct": 32}
    rows.pop()
    with pytest.raises(ValueError, match="incomplete paired"):
        reader_exam.paired_check(None, None, None)


def test_paired_holdout_skips_initial_pairs_and_prior_negatives(monkeypatch):
    def examples(tok, dev):
        for i in range(465):
            yield (f"{i}\nQuestion: first", {("blue",)}, f"{i}\nQuestion: next", {("red",)})

    class Tok:
        def encode(self, prompt, add_bos):
            return [1]

    played = []

    def answer(model, tok, prompt):
        i, q = prompt.split("\nQuestion: ")
        played.append(int(i))
        return "red" if q == "next" and int(i) % 2 else "blue"

    monkeypatch.setattr(reader_exam, "passage_pairs", examples)
    monkeypatch.setattr(reader, "questions", lambda path, dev: [("64\nQuestion: absent", [])])
    monkeypatch.setattr(reader_exam, "greedy_answer", answer)
    results = reader_exam.paired_check(None, Tok(), None, holdout=True)
    assert played == [i for i in range(65, 465) for _ in range(2)]
    assert results == {"pairs": 400, "exact_answers": 600, "both_correct": 200, "order": "10" * 200}


def test_deepening_preserves_logits_and_optimizer_state():
    torch = pytest.importorskip("torch")
    pytest.importorskip("gguf")
    pytest.importorskip("sentencepiece")
    from mindseed import train

    model = train.Decoder((32, 3, 2, 64, 32, 8), 32)
    layers = list(model.blk)
    opt, = bench.optimizers(model, False, False)
    bench.activate(model, layers, 1)
    x = torch.tensor([[1, 2, 3, 4]])
    model(x).sum().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    before = model(x).detach()
    bench.activate(model, layers, 3)
    torch.testing.assert_close(model(x), before, atol=0, rtol=0)
    assert opt.state[model.blk[0].attn_q.weight]["step"].item() == 1
    model(x).sum().backward()
    assert layers[1].attn_output.weight.grad.abs().sum() > 0
