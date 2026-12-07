"""Export fixed-montage EEG-X inference graphs from Emotiv's be72d069 checkout."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from Models.position_embedding import match_BCI22_electrodes, positional_encoding_2d
from torch import nn
from verify_legacy import load_legacy


def export(task, destination, *, per_electrode=False):
    transfer = task not in ("stew", "dreamer")
    if per_electrode and not transfer:
        raise ValueError("The pooling comparison requires a frozen transfer encoder")
    if not transfer:
        run = Path("Results_for_Paper/in-domain") / task.upper() / "EEG-X"
        weights = run / "checkpoints/model_best.pth"
        config = run / "configuration.json"
        n_channels, samples = 14, 256
    else:
        run = Path("Checkpoints/TUAB")
        weights, config = run / "TUAB_Axon.pth", run / "TUAB_configuration.json"
        n_channels = {"kalunga": 8, "crowd": 14, "physio": 64}.get(task, 22)
        samples = 512 if task == "bci" else 256

    model = load_legacy(config, weights)
    width = model.Norm.normalized_shape[0]
    names = []
    if transfer:
        model.predict_head = nn.Identity()
    if task in ("bci", "bci2s", "kalunga", "physio"):
        csv = pd.read_csv("notebooks/electrode_positions.csv")
        bci_order = match_BCI22_electrodes(csv.copy(), csv["label"].to_numpy()).tolist()
        coords = csv.set_index("label")
        if task == "physio":
            from eeg_positions import get_elec_coords

            complete = get_elec_coords(
                elec_names=[*coords.index, "T9", "T10"]
            ).set_index("label")
            pd.testing.assert_frame_equal(
                complete.loc[coords.index], coords, check_exact=True
            )
            coords = complete
        # Match the archive's CSV row order on a montage it implements.
        xy = (coords[["x", "y"]] + [0.8, 1.0]) * 5

        def positions(order):
            return torch.tensor(
                positional_encoding_2d(xy.loc[order].to_numpy(), width)
            ).float()

        torch.testing.assert_close(
            positions(bci_order),
            model.LocationEncoding.BCI22_electrodes__embeddings,
            rtol=0,
            atol=0,
        )
        names = bci_order
        if task == "kalunga":
            names = "Oz O1 O2 PO3 POz PO7 PO8 PO4".split()
        if task == "physio":
            names = [name for name in coords.index if name not in ("P9", "P10")]
        table = positions(names)[:, None, :]
        assert len(set(names)) == n_channels

    generator = torch.Generator().manual_seed(241)
    example = torch.randn(2, n_channels, samples, generator=generator)
    model.eval()
    with torch.inference_mode():
        # The released forward only implements 14, 19 and 22 electrodes.
        mont = (
            patch.object(model.LocationEncoding, "forward", lambda x: table)
            if task in ("kalunga", "physio")
            else nullcontext()
        )
        with mont:
            graph = torch.jit.freeze(
                torch.jit.trace(model, example, check_trace=False).eval()
            )
            for batch_size in (1, 3):
                x = torch.randn(batch_size, n_channels, samples, generator=generator)
                expected = model(x)
                if transfer:
                    torch.testing.assert_close(
                        expected, model.linear_prob(x).reshape_as(expected)
                    )
                torch.testing.assert_close(graph(x), expected, atol=2e-5, rtol=1e-5)
            if per_electrode:
                # The released forward averages axis 1 after the context encoder.
                def expose_patch_axis(module, inputs, tokens):
                    return tokens.unflatten(1, (n_channels, -1)).transpose(1, 2)

                pooled = graph
                model.predict_head = nn.Flatten(1)
                with model.contex_encoder.register_forward_hook(expose_patch_axis):
                    graph = torch.jit.freeze(
                        torch.jit.trace(model, example, check_trace=False).eval()
                    )
                for batch_size in (1, 3):
                    x = torch.randn(
                        batch_size, n_channels, samples, generator=generator
                    )
                    features = graph(x).unflatten(1, (n_channels, width))
                    torch.testing.assert_close(
                        features.mean(1), pooled(x), atol=2e-5, rtol=1e-5
                    )
    meta = {
        "task": task,
        "channel_order": names,
        "samples": samples,
        "source": str(weights),
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    if per_electrode:
        meta["pooling"] = "mean over patches within each electrode"
    torch.jit.save(
        graph, str(destination), _extra_files={"montage.json": json.dumps(meta)}
    )
    print(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=["stew", "dreamer", "bci", "bci2s", "kalunga", "crowd", "physio"],
    )
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--per-electrode",
        action="store_true",
        help="Keep separate features for each electrode in the transfer probe",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(args.task, args.destination, per_electrode=args.per_electrode)
