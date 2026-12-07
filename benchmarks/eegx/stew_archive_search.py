"""Compare the archived STEW metrics with every nine-participant test set."""

import argparse
import json
import re
from itertools import chain, combinations
from math import comb
from pathlib import Path

import numpy as np
import torch
from release_replay import score_logits
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


def subsets(n, k):
    if k == 0:
        return np.empty((1, 0), dtype=np.int16)
    return np.fromiter(
        chain.from_iterable(combinations(range(n), k)), np.int16, count=k * comb(n, k)
    ).reshape(-1, k)


def search(counts, losses, tables, target_count, target_loss, tolerance):
    """Join complementary halves on both class counts, then check summed loss."""
    counts = np.asarray(counts)
    half = len(counts) // 2
    k = len(tables) - 1
    n_matrix, candidates = 0, []
    for left_size in range(k + 1):
        big, small = tables[left_size], tables[k - left_size]
        big_first, small_first = 0, half
        if len(big) < len(small):
            big, small = small, big
            big_first, small_first = small_first, big_first
        small = small + small_first
        small_sum = counts[small].sum(1)
        order = np.argsort(small_sum)
        keys = small_sum[order]
        small_loss = losses[small].sum(1)
        for start in range(0, len(big), 65536):
            rows = big[start : start + 65536] + big_first
            needed = target_count - counts[rows].sum(1)
            lo, hi = (
                np.searchsorted(keys, needed),
                np.searchsorted(keys, needed, side="right"),
            )
            n_matrix += int((hi - lo).sum())
            for i in np.flatnonzero(hi > lo):
                others = order[lo[i] : hi[i]]
                error = losses[rows[i]].sum() + small_loss[others] - target_loss
                for j in others[np.abs(error) <= tolerance]:
                    candidates.append(np.sort(np.r_[rows[i], small[j]]))
    return n_matrix, candidates


def run(cache, summary, log):
    matrix = np.asarray(
        re.findall(r"^\|\s+[01]\s+\|\s+(\d+)\s+\|\s+(\d+)\s+\|\s*$", log, re.M),
        dtype=int,
    )
    assert matrix.tolist() == [[1901, 772], [280, 2393]]
    metrics = {
        k: float(re.search(r"\b" + k + r": ([\d.]+)", log)[1])
        for k in ("loss", "AUROC", "AUPRC")
    }
    people, rows, size = 48, 594, 9
    total = int(matrix.sum())
    assert total == rows * size
    tables = [subsets(people // 2, k) for k in range(size + 1)]
    assert sum(len(tables[k]) * len(tables[size - k]) for k in range(size + 1)) == comb(
        people, size
    )
    # A carry cannot occur because every nine-person set has just 2,673 windows per class.
    base = total + 1
    target_count = matrix[0, 0] * base + matrix[1, 1]
    test_counts = np.array([12, 17, 7, 13, 10, 12, 8, 7, 4, 2])
    test_loss = np.arange(10, dtype=float) ** 2
    planted = (0, 3, 7)
    tq, tl = test_counts[list(planted)].sum(), test_loss[list(planted)].sum()
    n, candidates = search(
        test_counts, test_loss, [subsets(5, k) for k in range(4)], tq, tl, 1e-8
    )
    direct = [g for g in combinations(range(10), 3) if test_counts[list(g)].sum() == tq]
    assert n == len(direct) and {tuple(s) for s in candidates} == {
        g for g in direct if test_loss[list(g)].sum() == tl
    }
    tolerance = 2e-5
    truth = np.tile(np.repeat([0, 1], rows // 2), people)
    results = {}
    for name in summary["scores"]:
        logits = np.load(cache / (name + "-logits.npy"))
        pred = logits.argmax(1).reshape(people, 2, rows // 2)
        counts = (pred[:, 0] == 0).sum(1) * base + (pred[:, 1] == 1).sum(1)
        margin = logits[:, 1].astype(float) - logits[:, 0]
        losses = np.logaddexp(0, margin * (1 - 2 * truth)).reshape(people, rows).sum(1)
        n, candidates = search(
            counts,
            losses,
            tables,
            target_count,
            metrics["loss"] * total,
            tolerance * total,
        )
        prob = torch.from_numpy(logits).softmax(1)[:, 1].numpy().reshape(people, rows)
        found = []
        for s in candidates:
            p, y = prob[s].ravel(), truth[:total]
            precision, recall, _ = precision_recall_curve(y, p)
            row = dict(
                subjects=(s + 1).tolist(),
                loss=losses[s].sum() / total,
                AUROC=roc_auc_score(y, p),
                AUPRC=auc(recall, precision),
            )
            row["matches_all"] = all(
                abs(row[k] - v) <= tolerance for k, v in metrics.items()
            )
            found.append(row)
        results[name] = dict(
            matching_matrix=n,
            matching_loss=len(candidates),
            matching_all=sum(bool(r["matches_all"]) for r in found),
            loss_candidates=found,
        )
        print(name, n, len(candidates), results[name]["matching_all"], flush=True)
    ((name, members),) = [
        (name, row["subjects"])
        for name, result in results.items()
        for row in result["loss_candidates"]
        if row["matches_all"]
    ]
    selected = np.asarray(members) - 1

    def scores(filter_name):
        return torch.from_numpy(
            np.load(cache / (filter_name + "-logits.npy"))
            .reshape(people, rows, 2)[selected]
            .reshape(-1, 2)
        )

    original = scores(name).argmax(1).numpy()
    paired = {}
    for filter_name in summary["scores"]:
        metrics_row, _, decisions = score_logits(scores(filter_name), truth[:total])
        metrics_row["changed_decisions"] = int(np.count_nonzero(decisions != original))
        metrics_row["accuracy_by_subject"] = dict(
            zip(
                map(str, members),
                (decisions == truth[:total]).reshape(size, rows).mean(axis=1),
            )
        )
        paired[filter_name] = metrics_row
    assert paired[name]["confusion"] == matrix.tolist()
    outside = sorted(set(summary["groups"]["selection"]) - set(members))
    keep = np.isin(np.repeat(np.arange(1, people + 1), rows), outside)
    disjoint_scores = {
        n: float(
            np.mean(np.load(cache / (n + "-logits.npy"))[keep].argmax(1) == truth[keep])
        )
        for n in summary["adjustable"]
    }
    return dict(
        target_matrix=matrix.tolist(),
        target_metrics=metrics,
        absolute_tolerance=tolerance,
        subject_sets_per_filter=comb(people, size),
        results=results,
        matched_subjects=members,
        matched_filter=name,
        filters_on_matched_subjects=paired,
        disjoint_control={"subjects": outside, "accuracy": disjoint_scores},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "summary", "log", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            run(args.cache, json.loads(args.summary.read_text()), args.log.read_text()),
            indent=2,
        )
        + "\n"
    )
