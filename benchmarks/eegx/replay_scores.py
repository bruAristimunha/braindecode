"""Compare standalone and NeuralBench scores on archived counts and public EEG windows."""

import argparse
import hashlib
import json
import pickletools
import re
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote
from urllib.request import urlopen

import lightning.pytorch as pl
import numpy as np
import torch
from neuralbench.baselines import SklearnBaselineModel
from neuralbench.metric_configs import get_classification_metric_configs
from neuralbench.pl_module import BrainModule
from neuraltrain.metrics import BaseMetric
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader
from transfer_probe import fit_readout


def compare(model, x, y, batch_sizes, *, score_kind="decisions"):
    with torch.inference_mode():
        direct = torch.cat([model(batch) for batch in x.split(64)])
    pred = direct.argmax(1)
    standalone = {
        "acc": accuracy_score(y, pred),
        "bal_acc": balanced_accuracy_score(y, pred),
    }
    if score_kind != "decisions":
        probability = direct if score_kind == "probabilities" else direct.softmax(1)
        standalone["auroc"] = roc_auc_score(y, probability[:, 1])
    result = {
        "windows": len(y),
        "confusion": confusion_matrix(y, pred).tolist(),
        "sklearn": standalone,
    }
    metrics = {}
    for spec in get_classification_metric_configs(2):
        if spec["log_name"] in standalone:
            metrics[spec["log_name"]] = BaseMetric(**spec).build()
    module = BrainModule(
        model=model,
        loss=nn.CrossEntropyLoss(),
        metrics=metrics,
        lightning_optimizer_config=None,
    )
    result["neuralbench"] = {}
    targets = nn.functional.one_hot(y, 2).float()
    for size in batch_sizes:
        observed = []
        handle = model.register_forward_hook(
            lambda mod, args, output: observed.append(output.detach())
        )
        batches = [
            SimpleNamespace(
                data={
                    "neuro": samples,
                    "target": labels,
                    "subject_id": torch.zeros(len(labels), 1),
                }
            )
            for samples, labels in zip(x.split(size), targets.split(size), strict=True)
        ]
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_model_summary=False,
            enable_progress_bar=False,
        )
        scores = trainer.test(
            module, DataLoader(batches, batch_size=None), verbose=False
        )[0]
        handle.remove()
        actual = torch.cat(observed)
        torch.testing.assert_close(actual, direct, atol=2e-5, rtol=1e-5)
        assert torch.equal(actual.argmax(1), pred)
        result["neuralbench"][size] = {key: scores["test/" + key] for key in standalone}
        reference = standalone.copy()
        if "auroc" in reference:
            # NeuralBench averages two one-vs-rest AUCs. Float32 probability ties can differ by class.
            probs = actual if score_kind == "probabilities" else actual.softmax(1)
            per_class = [roc_auc_score(y == c, probs[:, c]) for c in (0, 1)]
            reference["auroc"] = float(np.mean(per_class))
            result.setdefault("sklearn_auroc_per_class_by_batch", {})[size] = per_class
        for key, value in reference.items():
            tolerance = 2e-6 if key == "auroc" else 1e-7
            np.testing.assert_allclose(
                scores["test/" + key], value, atol=tolerance, rtol=0
            )
    return result, direct


def archived_confusion(dataset):
    name = f"Results_for_Paper/in-domain/{dataset}/EEG-X/EEG-X ({dataset}).txt"
    url = (
        "https://raw.githubusercontent.com/Emotiv/EEG-X/be72d06914aeeba846ac2b47e0ab102b25acd89c/"
        + quote(name)
    )
    with urlopen(url, timeout=30) as response:
        log = response.read().decode()
    cells = re.findall(r"^\|\s+[01]\s+\|\s+(\d+)\s+\|\s+(\d+)\s+\|\s*$", log, re.M)
    logged = float(
        re.search(r"Best Model Test Summary:.*?\baccuracy: ([\d.]+)", log)[1]
    )
    return np.asarray(cells, dtype=int).reshape(2, 2), logged


def archived_counts():
    results = {}
    for dataset in ("TUEV", "DREAMER", "STEW"):
        matrix, logged = archived_confusion(dataset)
        y, pred = (
            torch.from_numpy(a)
            for a in np.repeat(np.indices((2, 2)).reshape(2, 4), matrix.ravel(), axis=1)
        )
        # The matrices preserve class decisions. They contain no individual probabilities.
        result, _ = compare(
            nn.Identity(), nn.functional.one_hot(pred, 2).float(), y, (31, 256)
        )
        assert result["confusion"] == matrix.tolist()
        np.testing.assert_allclose(result["sklearn"]["acc"], logged)
        results[dataset] = result
    return results


@torch.inference_mode()
def check_dreamer_split(model, data, metadata_path, targets):
    archive, _ = archived_confusion("DREAMER")
    # MONSTER stores subject_id as a single int8 array in a pickled metadata dictionary.
    with metadata_path.open("rb") as handle:
        assert np.lib.format.read_magic(handle) == (1, 0)
        np.lib.format.read_array_header_1_0(handle)
        ops = list(pickletools.genops(handle))
    assert any(arg == "subject_id" for op, arg, _ in ops if op.name == "BINUNICODE")
    (payload,) = [
        arg for op, arg, _ in ops if op.name == "BINBYTES" and len(arg) == len(data)
    ]
    subjects = np.frombuffer(payload, dtype=np.int8)
    np.testing.assert_array_equal(subjects, np.repeat(np.arange(1, 24), 7402))
    predictions, candidates = {}, {}
    for name, labels in targets.items():
        for reverse in (False, True):
            y = 1 - labels if reverse else labels
            counts = np.bincount(subjects[y == 0])
            rows = []
            for group in combinations(range(1, 24), 4):
                if sum(counts[s] for s in group) != archive[0].sum():
                    continue
                for s in group:
                    if s not in predictions:
                        x = torch.from_numpy(data[subjects == s])
                        predictions[s] = torch.cat(
                            [model(b).argmax(1) for b in x.split(64)]
                        ).numpy()
                actual = np.concatenate([predictions[s] for s in group])
                matrix = confusion_matrix(y[np.isin(subjects, group)], actual)
                rows.append(
                    {
                        "subjects": list(group),
                        "confusion": matrix.tolist(),
                        "matches_archive": np.array_equal(matrix, archive),
                    }
                )
            candidates[name + ("_reversed" if reverse else "")] = rows
    return subjects, candidates


def crowd_scores(model, data, labels, subjects, fold, checkpoint):
    # The MONSTER bundle's test_data rows match flat-array subjects 9, 10 and 11 byte for byte.
    splits = {"fold_0": fold, "bundled": np.flatnonzero(np.isin(subjects, [9, 10, 11]))}
    results = {"checkpoint": checkpoint}
    for name, test in splits.items():
        test_subjects = np.unique(subjects[test])
        train = ~np.isin(subjects, test_subjects)
        assert train.sum() + len(test) == len(data) == 12289
        assert np.unique(subjects[train]).size == 10 and test_subjects.size == 3
        x, y = torch.from_numpy(data[test]), torch.from_numpy(labels[test]).long()
        rows = {
            "test_subjects": test_subjects.tolist(),
            "train_windows": int(train.sum()),
        }
        for permute in (False, True):
            pipe = fit_readout(model, data[train], labels[train], permute=permute)
            row, probabilities = compare(
                SklearnBaselineModel(pipe, "classifier", 2),
                x,
                y,
                (47, 256),
                score_kind="probabilities",
            )
            np.testing.assert_allclose(
                probabilities, pipe.predict_proba(x), atol=2e-5, rtol=1e-5
            )
            rows["permuted" if permute else "observed"] = row
        results[name] = rows
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--valence-dir",
        type=Path,
        help="Paired MONSTER valence labels for the DREAMER graph",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    graph_meta = {"montage.json": ""}
    model = nn.Sequential(
        torch.jit.load(str(args.graph), _extra_files=graph_meta)
    ).eval()
    meta = json.loads(graph_meta["montage.json"])
    task = meta["task"]
    prefixes = {"stew": "STEW", "dreamer": "DREAMERA", "crowd": "CrowdSourced"}
    if task not in prefixes:
        parser.error("Use a STEW, DREAMER or Crowdsourced graph")
    if task == "dreamer" and args.valence_dir is None:
        parser.error("The paired DREAMER comparison needs --valence-dir")
    prefix = prefixes[task]
    idx = np.loadtxt(args.data_dir / "test_indices_fold_0.txt", dtype=int)
    labels = np.load(args.data_dir / f"{prefix}_y.npy")
    data = np.load(args.data_dir / f"{prefix}_X.npy", mmap_mode="r")
    assert data.shape == (len(labels), 14, 256)
    assert (
        len(np.unique(idx))
        == len(idx)
        == {"stew": 7128, "dreamer": 29608, "crowd": 2833}[task]
    )
    assert idx.min() >= 0 and idx.max() < len(labels)
    if task in ("stew", "crowd"):
        ids = np.loadtxt(args.data_dir / f"{prefix}_subject_id.csv", dtype=int)
        assert labels.shape == ids.shape and not set(ids[idx]).intersection(
            np.delete(ids, idx)
        )
    if task == "crowd":
        results = crowd_scores(model, data, labels, ids, idx, meta["sha256"])
    else:
        y = torch.as_tensor(labels[idx], dtype=torch.long)
        row, logits = compare(
            model, torch.from_numpy(data[idx]), y, (47, 256), score_kind="logits"
        )
        row.update(
            checkpoint=meta["sha256"],
            predictions_sha256=hashlib.sha256(
                logits.argmax(1).numpy().astype("uint8").tobytes()
            ).hexdigest(),
        )
        if task == "stew":
            row["test_subjects"] = np.unique(ids[idx]).tolist()
            results = {"archive": archived_counts(), "stew_fold_0": row}
        else:
            vi = np.loadtxt(args.valence_dir / "test_indices_fold_0.txt", dtype=int)
            np.testing.assert_array_equal(idx, vi)
            valence_labels = np.load(args.valence_dir / "DREAMERV_y.npy")
            valence = torch.as_tensor(valence_labels[vi], dtype=torch.long)
            vrow, _ = compare(
                nn.Identity(), logits, valence, (47, 256), score_kind="logits"
            )
            subjects, candidates = check_dreamer_split(
                model,
                data,
                args.data_dir / "DREAMERA_metadata.npy",
                {"arousal": labels, "valence": valence_labels},
            )
            assert not set(subjects[idx]).intersection(np.delete(subjects, idx))
            results = dict(
                arousal=row,
                valence=vrow,
                different_labels=int((y != valence).sum()),
                test_subjects=np.unique(subjects[idx]).tolist(),
                count_matched_splits=candidates,
            )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
