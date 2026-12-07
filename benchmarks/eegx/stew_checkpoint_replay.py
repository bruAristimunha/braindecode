"""Rebuild the nine-person STEW evaluation and verify it in three runtimes."""

import argparse
import hashlib
import json
import re
import runpy
from pathlib import Path

import numpy as np
import torch
from legacy_stew_cpu import RUN, evaluate, make_model, position_control, stages


def recovered_split():
    # The archived matrix, loss and AUCs identified these nine before testing seed 42.
    test, val, train = np.split(
        np.random.RandomState(42).permutation(np.arange(1, 49)), [9, 13]
    )
    return {
        k: sorted(v.tolist())
        for k, v in (("train", train), ("val", val), ("test", test))
    }


def prepare(native, cache):
    import STEW as november
    from filtering import emotiv_clean

    # The two published readers expect different delimiters. October reads the original whitespace files.
    october = runpy.run_path("datasets/data_preparation/STEW.py")
    raw, labels, ids = october["STEW"](native)
    assert sorted(zip(ids, labels)) == [(s, c) for s in range(1, 49) for c in (0, 1)]
    split = recovered_split()
    x, y, people = [], [], []
    for sid, label, recording in sorted(zip(ids, labels, raw), key=lambda r: r[:2]):
        if sid in split["test"]:
            assert recording.shape == (19200, 14)
            frames, targets, subjects = november.Windowed_majority_labeling(
                emotiv_clean(recording).T, label, sid, 256, 64
            )
            x.append(frames.astype("float32"))
            y.append(targets)
            people.append(subjects)
    x, y, people = map(np.concatenate, (x, y, people))
    assert x.shape == (5346, 14, 256) and np.bincount(y).tolist() == [2673, 2673]
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "archive-x.npy", x)
    np.savez(
        cache / "archive-rows.npz",
        y=y,
        subject=people,
        start_sample=np.tile(np.arange(297) * 64, 18),
    )
    return {
        "split_seed": 42,
        "source_split": split,
        "inputs_sha256_float32": hashlib.sha256(x.tobytes()).hexdigest(),
    }


def archive_metrics(path):
    log = path.read_text()
    matrix = re.findall(r"^\|\s+[01]\s+\|\s+(\d+)\s+\|\s+(\d+)\s+\|", log, re.M)
    summary = log.split("Best Model Test Summary:", 1)[1]
    return dict(
        confusion=np.asarray(matrix, dtype=int).tolist(),
        **{
            k: float(v)
            for k, v in re.findall(
                r"\b(loss|accuracy|precision|AUROC|AUPRC):\s*([\d.]+)", summary
            )
        },
    )


def replay(cache, x, y, output):
    results = {}
    for name in ("EEG-X", "EEG-X(old)", "EEG2Rep", "MAEEG", "Biot"):
        run = RUN.parent / name
        model, config = make_model(run)
        observed, logits = evaluate(model, config, x, y)
        reference = archive_metrics(next(run.glob("* (STEW).txt")))
        counts_equal = observed["confusion"] == reference["confusion"]
        errors = {
            k: abs(observed[k] - v) for k, v in reference.items() if k != "confusion"
        }
        results[name] = dict(
            observed=observed,
            archive=reference,
            same_counts=counts_equal,
            absolute_error=errors,
        )
        if name == "EEG-X":
            assert counts_equal and max(errors.values()) < 2e-5
            results[name]["physical_position_control"] = position_control(
                model, config, x, y, logits
            )
            np.save(cache / "archive-logits.npy", logits)
            np.save(
                cache / "archive-epoc-positions.npy",
                model.LocationEncoding.epoch14_electrode_embeddings.numpy(),
            )
            sample = np.linspace(0, len(x) - 1, 36, dtype=int)
            np.savez(
                cache / "archive-stages.npz", rows=sample, **stages(model, x[sample])
            )
        print(name, counts_equal, errors, flush=True)
    weights = Path("Checkpoints/STEW_64/ICA_STEW_finetuned_model_last.pth")
    model, config = make_model(weights.parent, weights)
    wide_scores, wide_logits = evaluate(model, config, x, y)
    logits = np.load(cache / "archive-logits.npy")
    prediction, wide_prediction = logits.argmax(1), wide_logits.argmax(1)
    with np.load(cache / "archive-rows.npz") as rows:
        np.savez_compressed(
            output.with_suffix(".npz"),
            **rows,
            logits=logits,
            prediction=prediction,
            probability=torch.from_numpy(logits).softmax(1)[:, 1].numpy(),
            width64_prediction=wide_prediction,
        )
    snapshots = {}
    for name in ("ICA_STEWmodel_last.pth", "ICA_STEW_model_last.pth"):
        saved = torch.load(RUN / "checkpoints" / name, map_location="cpu")
        snapshots[name] = dict(
            epoch=saved["epoch"],
            optimizer_steps=sorted(
                {v["step"] for v in saved["optimizer"]["state"].values()}
            ),
        )
    return {
        "torch": torch.__version__,
        "models": results,
        "optimizer_checkpoints": snapshots,
        "archived_width64": {
            "checkpoint": str(weights),
            "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "config": {
                k: config[k]
                for k in ("emb_size", "layers", "patch_size", "patch_stride")
            },
            "observed": wide_scores,
            "changed_decisions": int(np.count_nonzero(prediction != wide_prediction)),
        },
    }


def benchmark(cache, graph, x, y):
    from replay_scores import compare
    from verify_legacy import load_legacy

    from braindecode import EEGClassifier
    from braindecode import __version__ as bd_version

    reference = torch.from_numpy(np.load(cache / "archive-logits.npy"))
    model = load_legacy(RUN / "configuration.json", RUN / "checkpoints/model_best.pth")
    estimator = EEGClassifier(
        model, classes=[0, 1], device="cpu", batch_size=47, train_split=None, verbose=0
    ).initialize()
    prob = estimator.predict_proba(x)
    np.testing.assert_array_equal(prob.argmax(1), reference.argmax(1).numpy())
    np.testing.assert_allclose(prob, reference.softmax(1).numpy(), atol=3e-6, rtol=1e-5)
    # Compare pre/post-attention activations as well as final decisions across Torch versions.
    with np.load(cache / "archive-stages.npz") as old:
        current = stages(estimator.module_.eval(), x[old["rows"]])
        stage_errors = {}
        for name, values in current.items():
            np.testing.assert_allclose(values, old[name], atol=2e-4, rtol=1e-5)
            stage_errors[name] = float(np.abs(values - old[name]).max())
    nb, logits = compare(
        torch.nn.Sequential(torch.jit.load(str(graph)).eval()),
        torch.from_numpy(x),
        torch.from_numpy(y),
        (47, 256),
        score_kind="logits",
    )
    assert torch.equal(logits.argmax(1), reference.argmax(1))
    torch.testing.assert_close(logits, reference, atol=2e-5, rtol=1e-5)
    return dict(
        torch=torch.__version__,
        braindecode=bd_version,
        windows=len(y),
        stage_max_abs=stage_errors,
        braindecode_changed_decisions=int(
            (prob.argmax(1) != reference.argmax(1).numpy()).sum()
        ),
        braindecode_max_abs_probability=float(
            np.abs(prob - reference.softmax(1).numpy()).max()
        ),
        neuralbench_changed_decisions=int(
            (logits.argmax(1) != reference.argmax(1)).sum()
        ),
        neuralbench_max_abs_logit=float((reference - logits).abs().max()),
        scores=nb,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "upstream", "benchmark"))
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--graph", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "prepare":
        result = prepare(args.native, args.cache)
    else:
        x = np.load(args.cache / "archive-x.npy")
        with np.load(args.cache / "archive-rows.npz") as rows:
            y = rows["y"]
        result = (
            replay(args.cache, x, y, args.output)
            if args.mode == "upstream"
            else benchmark(args.cache, args.graph, x, y)
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
