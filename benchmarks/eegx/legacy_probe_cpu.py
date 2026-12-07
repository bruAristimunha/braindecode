"""Run Emotiv's original Crowdsourced transfer experiment on a Linux CPU."""

import argparse
import hashlib
import json
import platform
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
import sklearn
import torch
from release_replay import load_bundle
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

TUAB_WEIGHTS = Path("Checkpoints/TUAB/TUAB_Axon.pth")


def cpu_to(original):
    def move(obj, *args, **kwargs):
        if args and isinstance(args[0], str) and args[0] == "cuda":
            args = ("cpu", *args[1:])
        return original(obj, *args, **kwargs)

    return move


def score_data(data, readout_path=None, checkpoint=TUAB_WEIGHTS):
    from experiments import LinearProb

    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if (
        checkpoint == TUAB_WEIGHTS
        and digest != "48b3bd9821267fbb607f59c53d069f2c2075be72eebd6fe7dbb43f7c6994abf2"
    ):
        raise ValueError("Unexpected archived TUAB checkpoint")
    torch.manual_seed(1234)
    torch.set_num_threads(2)
    fit_lr = LinearProb.fit_lr
    fitted = []

    def capture_fit(*args):
        fitted.append(fit_lr(*args))
        return fitted[-1]

    with ExitStack() as stack:
        # The October code hardcodes CUDA for coordinates, the encoder and each EEG batch.
        stack.enter_context(patch.object(torch.Tensor, "cuda", torch.Tensor.cpu))
        for cls in (torch.nn.Module, torch.Tensor):
            stack.enter_context(patch.object(cls, "to", cpu_to(cls.to)))
        if checkpoint != TUAB_WEIGHTS:
            load = LinearProb.load_model

            def load_control(model, path):
                assert Path(path) == TUAB_WEIGHTS
                return load(model, str(checkpoint))

            stack.enter_context(patch.object(LinearProb, "load_model", load_control))
        capture = stack.enter_context(
            patch.object(LinearProb, "confusion_matrix", wraps=confusion_matrix)
        )
        stack.enter_context(patch.object(LinearProb, "fit_lr", capture_fit))
        if readout_path is not None:
            rows = []
            getitem = LinearProb.dataset_class.__getitem__

            def track_test(dataset, index):
                if dataset.feature is data["test_data"]:
                    rows.append(index)
                return getitem(dataset, index)

            stack.enter_context(
                patch.object(LinearProb.dataset_class, "__getitem__", track_test)
            )
            auc_call = stack.enter_context(
                patch.object(LinearProb, "roc_auc_score", wraps=roc_auc_score)
            )
        observed = LinearProb.Linear_Prob(data)
    y, pred = capture.call_args.args
    scaler, clf = fitted[0].steps[0][1], fitted[0].steps[1][1]
    params = dict(
        mean=scaler.mean_,
        scale=scaler.scale_,
        var=scaler.var_,
        coef=clf.coef_,
        intercept=clf.intercept_,
        classes=clf.classes_,
    )
    if readout_path is not None:
        np.testing.assert_array_equal(np.sort(rows), np.arange(len(y)))
        undo = np.argsort(rows)
        np.testing.assert_array_equal(y[undo], data["test_label"])
        targets, prob = auc_call.call_args.args
        np.testing.assert_array_equal(targets, y)
        np.savez_compressed(
            readout_path,
            **params,
            y=y[undo],
            prediction=pred[undo],
            probability=prob[undo],
        )
    np.testing.assert_array_equal(np.bincount(y), np.bincount(data["test_label"]))
    np.testing.assert_allclose(accuracy_score(y, pred), observed["Accuracy"])
    return dict(
        torch=torch.__version__,
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        device="cpu",
        checkpoint_sha256=digest,
        readout_sha256=hashlib.sha256(
            b"".join(v.tobytes() for v in params.values())
        ).hexdigest(),
        windows=len(y),
        confusion=confusion_matrix(y, pred).tolist(),
        accuracy=observed["Accuracy"],
        auroc=observed["AUROC"],
        balanced_accuracy=balanced_accuracy_score(y, pred),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=TUAB_WEIGHTS)
    parser.add_argument(
        "--readout",
        type=Path,
        help="Save fitted parameters and the original per-window scores",
    )
    args = parser.parse_args()
    result = score_data(
        load_bundle(args.data_dir, "crowd"), args.readout, args.checkpoint
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
