"""Test subject-pair sensitivity of the frozen readout on NeuralBench's Kalunga trials."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import yaml
from neuralbench.data import Data
from neuralbench.utils import get_neuro_and_targets_from_dataset
from release_replay import encode
from sklearn.metrics import balanced_accuracy_score, f1_score
from transfer_probe import make_readout


def run(config, graph, output):
    data = Data(**yaml.safe_load(config.read_text())["data"])
    loaders = data.prepare()
    extra = {"montage.json": ""}
    model = torch.jit.load(str(graph), _extra_files=extra).eval()
    meta = json.loads(extra["montage.json"])
    assert meta["task"] == "kalunga" and "pooling" not in meta
    names = [s.lower() for s in data.neuro._channels]
    order = [names.index(s.lower()) for s in meta["channel_order"]]
    features, labels, subjects, split = [], [], [], []
    seen = defaultdict(set)
    for role in ("train", "val", "test"):
        ds = loaders[role].dataset
        x, y = get_neuro_and_targets_from_dataset(ds)
        ids = np.asarray([int(s.rsplit("/", 1)[1]) for s in ds.triggers.subject])
        assert len(ids) == len(y) == len(x)
        features.append(encode(model, x[:, order].numpy()).numpy())
        labels.extend(y.argmax(1).tolist())
        subjects.extend(ids)
        split.extend([role] * len(ids))
        for sid, row in zip(ids, x.numpy(), strict=True):
            seen[hashlib.sha256(row.tobytes()).digest()].add(int(sid))
    linked = sorted(
        set(tuple(sorted(group)) for group in seen.values() if len(group) > 1)
    )
    features = np.concatenate(features)
    y, subject, roles = map(np.asarray, (labels, subjects, split))
    assert len(y) == 960 and len(set(subject)) == 12

    def fit_score(train, test):
        clf = make_readout()
        pred = clf.fit(features[train], y[train]).predict(features[test])
        return dict(
            windows=int(test.sum()),
            balanced_accuracy=balanced_accuracy_score(y[test], pred),
            weighted_f1=f1_score(y[test], pred, average="weighted"),
        )

    test = roles == "test"
    observed = fit_score(roles == "train", test)
    np.testing.assert_allclose(observed["balanced_accuracy"], 42 / 128)
    result = dict(
        split_241_train_only=observed,
        split_241_train_and_validation=fit_score(~test, test),
        duplicate_linked_subjects=linked,
    )
    for size in (2, 3):
        rows = []
        for group in combinations(sorted(set(subject.tolist())), size):
            if any(
                set(pair).intersection(group) and not set(pair).issubset(group)
                for pair in linked
            ):
                continue
            held = np.isin(subject, group)
            rows.append(dict(subjects=group, **fit_score(~held, held)))
        acc = [r["balanced_accuracy"] for r in rows]
        result[f"holdout_{size}"] = dict(
            count=len(rows),
            minimum=min(acc),
            median=float(np.median(acc)),
            maximum=max(acc),
            groups=rows,
        )
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Saved config.yaml of the native Kalunga run"
    )
    parser.add_argument("graph", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.config, args.graph, args.output)
