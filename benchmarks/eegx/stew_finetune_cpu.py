"""Paired ten-epoch fits from the published STEW pretraining weights and optimizer."""

import argparse
import distutils.version  # noqa: F401  # Torch 1.9.1's TensorBoard import.
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from experiments import LinearProb
from experiments.Supervise import SupervisedTrainer
from experiments.train_pipeline import supervise_pipeline
from legacy_probe_cpu import cpu_to
from legacy_stew_cpu import (
    RUN,
    evaluate,
    make_model,
    restore_pretraining_optimizer,
    test_windows,
)
from sklearn.metrics import confusion_matrix
from tools.utils import dataset_class
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


def trace_first_epoch(trainer):
    """Measure the gradient from each batch at the same weights as the actual update."""
    members = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
    outside = {
        n: p for n, p in trainer.model.named_parameters() if id(p) not in members
    }
    fresh, rows = {}, []
    clip = torch.nn.utils.clip_grad_norm_

    def measure(name):
        def capture(grad):
            fresh[name] = float(grad.double().square().sum())

        return capture

    def trace(parameters, max_norm):
        carried = sum(float(outside[n].grad.double().square().sum()) for n in fresh)
        norm = clip(parameters, max_norm)
        current = max(0, float(norm) ** 2 - carried + sum(fresh.values())) ** 0.5
        rows.append(
            dict(actual=float(norm), current_batch_only=current, limit=max_norm)
        )
        fresh.clear()
        return norm

    with ExitStack() as stack:
        for name, p in outside.items():
            if p.requires_grad:
                stack.enter_context(p.register_hook(measure(name)))
        stack.enter_context(patch("torch.nn.utils.clip_grad_norm_", trace))
        trainer.train_epoch(1)
    assert len(rows) == len(trainer.data_loader)
    np.testing.assert_allclose(
        rows[0]["actual"], rows[0]["current_batch_only"], atol=1e-6
    )
    return dict(
        excluded_with_grad=sorted(n for n, p in outside.items() if p.grad is not None),
        batches=rows,
    )


def run(
    cache,
    splits,
    update_head,
    writer_order=False,
    clear_all_grads=False,
    trace_clipping=False,
):
    weights = RUN / "checkpoints/ICA_STEWmodel_last.pth"
    model, config = make_model(weights=weights)
    checkpoint = torch.load(weights, map_location="cpu")
    optimizer = restore_pretraining_optimizer(model, config, checkpoint["optimizer"])
    start_steps = {v["step"] for v in optimizer.state.values()}
    assert start_steps == {17472} and checkpoint["epoch"] == 192
    if update_head:
        optimizer.add_param_group(
            {"params": model.predict_head.parameters(), "lr": config["lr"]}
        )
    config["optimizer"] = optimizer
    originals = [p.detach().clone() for p in model.predict_head.parameters()]
    data = {
        group: test_windows(cache, "emotiv_30", splits[group])
        for group in ("train", "val", "test")
    }
    if writer_order:
        # The November writer shuffles all windows before selecting each subject split.
        people = sorted(s for members in splits.values() for s in members)
        x, y = data["train"]
        per_person = len(y) // len(splits["train"])
        shuffled = np.random.RandomState(1234).permutation(len(people) * per_person)
        ranks = shuffled.argsort().reshape(len(people), per_person)
        train_ranks = ranks[np.searchsorted(people, splits["train"])]
        order = train_ranks.argsort(axis=None)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(y)))
        data["train"] = x[order], y[order]

    def loader(group, seed):
        return DataLoader(
            dataset_class(*data[group], config),
            batch_size=config["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )

    seed = config["seed"]
    train = SupervisedTrainer(model, loader("train", seed), config, console=False)
    zero_grad = model.zero_grad if clear_all_grads else optimizer.zero_grad
    if trace_clipping:
        torch.manual_seed(seed)
        with patch.object(optimizer, "zero_grad", zero_grad):
            return trace_first_epoch(train)
    # The archived representation and scikit-learn probe are also callable from LinearProb.
    with patch.object(torch.Tensor, "to", cpu_to(torch.Tensor.to)):
        train, y_train = LinearProb.make_representation(model, loader("train", seed))
        test, y_test = LinearProb.make_representation(model, loader("test", seed))
    probe = LinearProb.fit_lr(train.numpy(), y_train.numpy())
    probe_confusion = confusion_matrix(
        y_test.numpy(), probe.predict(test.numpy())
    ).tolist()
    val = SupervisedTrainer(model, loader("val", seed), config, console=False)
    history = []
    val_evaluate = val.evaluate

    def record(*args, **kwargs):
        metrics, detail = val_evaluate(*args, **kwargs)
        history.append({k: metrics[k] for k in ("epoch", "loss", "accuracy")})
        return metrics, detail

    torch.manual_seed(seed)
    with tempfile.TemporaryDirectory() as work:
        config["save_dir"] = work
        # The upstream pipeline leaves this asynchronous writer open on return.
        with (
            SummaryWriter(str(Path(work) / "summary")) as writer,
            patch("experiments.train_pipeline.SummaryWriter", return_value=writer),
            patch.object(val, "evaluate", record),
            patch.object(optimizer, "zero_grad", zero_grad),
        ):
            supervise_pipeline(config, model, train, val, str(Path(work) / "last.pth"))
        best = torch.load(Path(work) / "model_best.pth", map_location="cpu")
    model.load_state_dict(best["state_dict"], strict=True)
    assert best["epoch"] == min(history, key=lambda row: row["loss"])["epoch"]
    deltas = [
        float((p.detach() - q).abs().max())
        for p, q in zip(model.predict_head.parameters(), originals)
    ]
    assert all((d > 0) == update_head for d in deltas)
    metrics, _ = evaluate(model, config, *data["test"])
    return dict(
        torch=torch.__version__,
        seed=seed,
        update_head=update_head,
        zero_grad="model" if clear_all_grads else "optimizer",
        training_row_order="writer_seed_1234"
        if writer_order
        else "subject_condition_time",
        pretraining_epoch=checkpoint["epoch"],
        restored_optimizer_steps=start_steps.pop(),
        batches_per_finetune_epoch=len(train.data_loader),
        split=splits,
        validation=history,
        chosen_epoch=best["epoch"],
        head_weight_bias_max_change=deltas,
        frozen_pretraining_probe_confusion=probe_confusion,
        test=metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--update-head", action="store_true")
    parser.add_argument(
        "--trace-clipping",
        action="store_true",
        help="Trace gradient norms for one training epoch",
    )
    parser.add_argument(
        "--clear-all-grads",
        action="store_true",
        help="Clear gradients on the whole model before upstream's global norm clipping",
    )
    parser.add_argument(
        "--writer-order",
        action="store_true",
        help="Apply the November writer's window shuffle to the training rows",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    splits = json.loads(args.summary.read_text())["source_split"]
    args.output.write_text(
        json.dumps(
            run(
                args.cache,
                splits,
                args.update_head,
                args.writer_order,
                args.clear_all_grads,
                args.trace_clipping,
            ),
            indent=2,
        )
        + "\n"
    )
