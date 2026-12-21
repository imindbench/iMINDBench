"""The generic parallel runner serializes dynamically loaded Pipeline classes."""

from importlib.resources import files

import numpy as np
import pytest
import ray.cloudpickle as cloudpickle
from torch_brain.pipeline.runner import import_pipeline_cls_from_file


@pytest.mark.parametrize(
    "dataset", ["neuroprobe_2025", "keles_byd_2024", "berezutskaya_pippi_2022"]
)
def test_installed_resource_helpers_survive_ray_serialization(dataset, tmp_path):
    pipeline = import_pipeline_cls_from_file(
        files("imindbench.pipeline").joinpath(dataset, "pipeline.py")
    )
    restored = cloudpickle.loads(cloudpickle.dumps(pipeline))
    assert restored.brainset_id == dataset
    original_globals = pipeline.process.__globals__
    restored_globals = restored.process.__globals__

    annotation = tmp_path / "labels.csv"
    annotation.write_text("start,label\n1,0\n2,1\n")
    settings = dict(
        splits_enabled=True,
        pre_offset_s=0.0,
        post_offset_s=1.0,
        label_paths={annotation.name: annotation},
    )
    assert restored_globals["preparation_settings"](**settings) == original_globals[
        "preparation_settings"
    ](**settings)

    if dataset == "neuroprobe_2025":
        # Only the preparation worker imports Neuroprobe. The local boundary
        # validator must still be usable after the pipeline is serialized.
        restored_globals["validate_temporal_blocks"](
            {
                "0": {"val": [0, 24], "test": [24, 40], "train": [40, 80]},
                "1": {"train": [0, 40], "val": [40, 56], "test": [56, 80]},
            },
            [0, 80],
            context_width_s=1,
            gap_s=0,
            sampling_rate=2,
        )
    else:
        starts = np.arange(160)
        labels = starts % 2
        expected = original_globals["generate_temporal_folds"](
            starts / 2,
            starts / 2 + 1,
            labels,
            domain=[0, 80],
            balance=True,
            rng=np.random.default_rng(42),
        )
        actual = restored_globals["generate_temporal_folds"](
            starts / 2,
            starts / 2 + 1,
            labels,
            domain=[0, 80],
            balance=True,
            rng=np.random.default_rng(42),
        )
        for fold in (0, 1):
            for split in ("train", "val", "test"):
                for field in ("start", "end", "label"):
                    np.testing.assert_array_equal(
                        getattr(expected[fold][split], field),
                        getattr(actual[fold][split], field),
                    )
    if dataset == "berezutskaya_pippi_2022":
        assert restored_globals["pippi_subset_tiers_for_subject"](1) == (
            "full",
            "high-cov",
        )
