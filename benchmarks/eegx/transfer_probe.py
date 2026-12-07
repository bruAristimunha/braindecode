"""Fit and evaluate a frozen EEG-X graph on a native NeuralBench task."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from neuralbench.baselines import BaseFitOnceModelConfig, SklearnBaselineModel
from neuralbench.experiment_config import build_experiment_configs
from neuralbench.main import Experiment
from neuralbench.metric_configs import get_classification_metric_configs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


class TrainingSplitProbe(Experiment):
    def setup_trainer(self, is_test=False, limit_train_batches=None):
        # This fit-once experiment uses NeuralBench's single-device CPU test trainer throughout.
        return super().setup_trainer(
            is_test=True, limit_train_batches=limit_train_batches
        )

    def prepare_pl_module(self, train_loader, val_loader=None):
        # NeuralBench's fit-once baselines normally combine training and validation.
        super().prepare_pl_module(train_loader)


def make_readout(*transforms):
    return make_pipeline(
        *transforms,
        StandardScaler(),
        OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=3407)),
    )


def fit_readout(model, x, y, *, permute=False, order=slice(None)):
    @torch.inference_mode()
    def features(batch):
        batches = torch.as_tensor(batch).split(32)
        return torch.cat([model(b[:, order].float()) for b in batches]).numpy()

    if permute:
        y = np.random.default_rng(241).permutation(y)
    return make_readout(FunctionTransformer(features)).fit(x, y)


class FrozenEEGXProbe(BaseFitOnceModelConfig):
    graph_path: str
    graph_sha256: str
    permute_training_labels: bool

    def build(self, load_neuro_targets, ch_names, frequency, n_temporal_samples):
        with open(self.graph_path, "rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != self.graph_sha256:
                raise ValueError(
                    "Frozen graph differs from the configured checkpoint export"
                )
        extras = {"montage.json": ""}
        model = torch.jit.load(self.graph_path, _extra_files=extras).eval()
        meta = json.loads(extras["montage.json"])
        names = [ch.lower() for ch in ch_names]
        required = [ch.lower() for ch in meta["channel_order"]]
        if (
            frequency != 128
            or n_temporal_samples != meta["samples"]
            or sorted(names) != sorted(required)
        ):
            raise ValueError(
                f"Incompatible benchmark input: {ch_names}, {frequency} Hz, {n_temporal_samples} samples"
            )
        order = [names.index(name) for name in required]
        x, one_hot = load_neuro_targets()
        y = np.asarray(one_hot.argmax(-1))
        pipe = fit_readout(
            model, x, y, permute=self.permute_training_labels, order=order
        )
        return SklearnBaselineModel(pipe, "classifier", len(np.unique(y)))


TASKS = {
    "bci": ("motor_imagery", "tangermann2012", "Tangermann2012Review", "bciciv_2a"),
    "kalunga": ("ssvep", "kalunga2016", "Kalunga2016Online", "kalunga"),
    "physio": (
        "motor_imagery",
        "schalk2004bci2000",
        "Schalk2004Bci2000",
        "physionet_mi",
    ),
}
MANIFEST = "https://raw.githubusercontent.com/Emotiv/EEG-X/435d5c89b62d54ecff48e341fabcea0dcd5114c5/data/manifest.json"


def run(task, graph, results_dir, manifest=None, *, microvolts=False):
    family = {"bci2s": "bci", "physio_rest": "physio"}.get(task, task)
    name, dataset, study, entry = TASKS[family]
    duration = 4.0 if task == "bci" else 2.0
    with manifest.open() if manifest else urlopen(MANIFEST, timeout=30) as handle:
        bank = json.load(handle)["datasets"][entry]["banks"]["subject_holdout/241"]

    def subjects(split):
        return sorted(
            f"{study}/{sid.lstrip('0')}"
            for sid, role in bank["subjects"].items()
            if role == split
        )

    test_subjects, valid_subjects = subjects("test"), subjects("validation")
    results = {}
    conditions = ["observed", "permuted"]
    if family != "physio":
        conditions.append("cov_ts_lr" if family == "bci" else "cospectra_log_lr")
    for condition in conditions:
        model = (
            condition
            if condition not in ("observed", "permuted")
            else {
                "brain_model_name": "FrozenEEGXProbe",
                "eval_only": True,
                "brain_model_config": {
                    "=replace=": True,
                    "name": "FrozenEEGXProbe",
                    "graph_path": str(graph.resolve()),
                    "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
                    "permute_training_labels": condition == "permuted",
                },
            }
        )
        cfg = build_experiment_configs(
            "eeg", name, dataset=dataset, model=model, cluster=None, retry=True
        )[0]
        cfg.update(
            {
                "seed": 241,
                "infra.gpus_per_node": 0,
                "data.num_workers": 0,
                "data.persistent_workers": False,
                "data.batch_size": 32,
                "data.start": 0.0,
                "data.duration": duration,
                "data.neuro.frequency": 128.0,
                "data.neuro.filter": [0.5, 45.0],
                "data.neuro.notch_filter": None,
                "data.neuro.scaler": None if microvolts else "StandardScaler",
                "data.neuro.clamp": None if microvolts else 15.0,
                "data.neuro.scale_factor": 1e6 if microvolts else None,
                "downstream_model_wrapper": None,
                "save_test_predictions": True,
                "wandb_config": None,
                "trainer_config.enable_progress_bar": False,
            }
        )
        cfg["data.study.split"] = {
            "=replace=": True,
            "name": "CreateColumn",
            "column": "split",
            "default_value": "train",
            "query_row": f"subject in {test_subjects!r}",
            "query_value": "test",
        }
        cfg["data.study.validation"] = {
            "name": "CreateColumn",
            "column": "split",
            "on_column_exists": "ignore",
            "query_row": f"subject in {valid_subjects!r}",
            "query_value": "val",
        }
        if family == "physio":
            cfg["data.study.source.query"] = "condition == 'Imagery'"
            del cfg["data.study.remove_bad_subjects"]
            codes = [5, 6, 7, 8] if task == "physio" else [0, 5, 6, 7, 8]
            cfg["data.study.keep_imagery_events.query"] = (
                f"type == 'Eeg' | ((start > 0) & code.isin({codes!r}))"
            )
            cfg["brain_model_output_size"] = len(codes)
            cfg["metrics"] = get_classification_metric_configs(len(codes))
        else:
            cfg["data.study.labeled_events"] = {
                "name": "QueryEvents",
                "query": "type == 'Eeg' | code.isin([1, 2, 3, 4])",
            }
        xp = TrainingSplitProbe(**cfg)
        metrics = xp.run()
        saved = xp.test_predictions()
        y = np.asarray(saved["y_true"]).reshape(-1)
        pred = np.asarray(saved["y_pred"]).argmax(1)
        acc = balanced_accuracy_score(y, pred)
        np.testing.assert_allclose(acc, metrics["test/bal_acc"], atol=1e-7, rtol=0)
        events = xp.data.study.run()
        held_out = sorted(events.loc[events["split"] == "test", "subject"].unique())
        assert held_out == test_subjects
        assert (
            sorted(events.loc[events["split"] == "val", "subject"].unique())
            == valid_subjects
        )
        counts = (
            events.loc[events["type"] == cfg["data.trigger_event_type"], "split"]
            .value_counts()
            .to_dict()
        )
        if task == "physio":
            assert counts == {"train": 6846, "val": 990, "test": 2002}
        else:
            assert counts == {
                k.replace("validation", "val"): v for k, v in bank["counts"].items()
            }
        assert len(y) == counts["test"]
        results[condition] = {
            "test_subjects": held_out,
            "windows": len(y),
            "confusion": confusion_matrix(y, pred).tolist(),
            "acc": metrics["test/acc"],
            "neuralbench_bal_acc": metrics["test/bal_acc"],
            "sklearn_bal_acc": acc,
            "weighted_f1": f1_score(y, pred, average="weighted"),
            "targets_sha256": hashlib.sha256(y.astype("uint8").tobytes()).hexdigest(),
            "predictions_sha256": hashlib.sha256(
                pred.astype("uint8").tobytes()
            ).hexdigest(),
        }
    assert len({row["targets_sha256"] for row in results.values()}) == 1
    results["protocol"] = {
        "seconds": duration,
        "input_amplitude": "filtered microvolts"
        if microvolts
        else "recording z-score clipped at 15",
        "windows_per_split": counts,
        "validation_subjects": valid_subjects,
    }
    name = f"{task}-microvolts" if microvolts else task
    (results_dir / f"{name}-results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*TASKS, "bci2s", "physio_rest"])
    parser.add_argument("graph", type=Path)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument(
        "--microvolts",
        action="store_true",
        help="Keep physical amplitudes after the same filter and resampling.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Local copy of the pinned December subject manifest",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(
        args.task,
        args.graph,
        args.results_dir,
        args.manifest,
        microvolts=args.microvolts,
    )
