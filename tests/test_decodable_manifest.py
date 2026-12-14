"""Grid targets and training donors share the temporal cohort boundary."""

import json
from pathlib import Path

import pytest

from imindbench import launch
from imindbench.utils import data_adapter
from imindbench.utils.pipeline_contracts import load_decodable_manifest

ACCEPTED_IDENTITIES = [{"derived_version": "1.3.0"}]
REJECTED_IDENTITIES = [
    {"derived_version": version} for version in ["1.1.2", "1.2.0", None, 1.3, ["1.3.0"]]
]
REJECTED_IDENTITIES.append({})
DEFAULT_IDENTITY = {"derived_version": "1.3.0"}
ADAPTER_SELECTION_ARGS = {"fold_idx": 0}
PREPROCESSOR = "temporal_block_multi_stft_2048Hz"


def _payload():
    return {
        **DEFAULT_IDENTITY,
        "tasks": {
            "onset": {
                "subject_sessions": ["sub3_sess0"],
                "subject_session_details": [
                    {"subject_session": "sub3_sess0", "supported_folds": [0]}
                ],
            }
        },
    }


@pytest.fixture(params=["launcher", "adapter"])
def entrypoint(request, tmp_path):
    def select():
        if request.param == "adapter":
            return data_adapter._select_decodable_train_recording_ids(
                manifest_dir=str(tmp_path),
                dataset_provider="neuroprobev2",
                task="onset",
                recording_ids=["sub_4_trial000", "sub_3_trial000"],
                **ADAPTER_SELECTION_ARGS,
            )
        args = launch.parser().parse_args(
            [
                "--dataset",
                "neuroprobev2",
                "--model",
                "logistic",
                "--preprocessor",
                PREPROCESSOR,
                "--experiment",
                "decodable",
                "--task",
                "onset",
                "--target",
                "sub3_sess0",
                "sub4_sess0",
                "--paths",
                "example",
                "--device",
                "cpu",
                "--decodable-dir",
                str(tmp_path),
                "--output-root",
                str(tmp_path / "runs"),
            ]
        )
        jobs = launch.build_commands(args)
        return [Path(job["run_dir"]).name for job in jobs]

    return request.param, select


@pytest.mark.parametrize("identity", ACCEPTED_IDENTITIES)
def test_matching_cohort_identity_selects_only_members(tmp_path, entrypoint, identity):
    (tmp_path / "neuroprobev2.json").write_text(
        json.dumps({"tasks": _payload()["tasks"], **identity})
    )
    name, select = entrypoint
    assert select() == (["sub_3_trial000"] if name == "adapter" else ["sub3_sess0"])
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("identity", REJECTED_IDENTITIES)
def test_custom_cohort_rejects_incompatible_identity(tmp_path, entrypoint, identity):
    (tmp_path / "neuroprobev2.json").write_text(
        json.dumps({"tasks": _payload()["tasks"], **identity})
    )
    with pytest.raises(ValueError, match="derived_version"):
        entrypoint[1]()
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("tasks", [None, [], "onset"])
def test_cohort_tasks_must_be_a_mapping(tmp_path, entrypoint, tasks):
    (tmp_path / "neuroprobev2.json").write_text(
        json.dumps({**_payload(), "tasks": tasks})
    )
    with pytest.raises(ValueError, match="tasks mapping"):
        entrypoint[1]()


def test_cohort_root_must_be_a_mapping(tmp_path, entrypoint):
    (tmp_path / "neuroprobev2.json").write_text("[]")
    with pytest.raises(ValueError, match="tasks mapping"):
        entrypoint[1]()


def test_missing_provider_manifest_reports_its_path(tmp_path, entrypoint):
    with pytest.raises(FileNotFoundError, match="neuroprobev2.json"):
        entrypoint[1]()


def test_invalid_json_is_not_treated_as_a_legacy_manifest(tmp_path, entrypoint):
    (tmp_path / "neuroprobev2.json").write_text("{")
    with pytest.raises(json.JSONDecodeError):
        entrypoint[1]()


def test_empty_membership_preserves_caller_behavior(tmp_path, entrypoint):
    payload = _payload()
    payload["tasks"]["onset"]["subject_sessions"] = []
    (tmp_path / "neuroprobev2.json").write_text(json.dumps(payload))
    if entrypoint[0] == "launcher":
        with pytest.raises(ValueError, match="No evaluations remain"):
            entrypoint[1]()
    else:
        assert entrypoint[1]() == []


def test_missing_task_keeps_a_clear_selection_error(tmp_path, entrypoint):
    (tmp_path / "neuroprobev2.json").write_text(json.dumps({**_payload(), "tasks": {}}))
    with pytest.raises(ValueError, match="onset"):
        entrypoint[1]()


def test_subject_session_validation_stays_with_each_caller(tmp_path, entrypoint):
    payload = _payload()
    payload["tasks"]["onset"]["subject_sessions"] = "sub3_sess0"
    (tmp_path / "neuroprobev2.json").write_text(json.dumps(payload))
    error = ValueError if entrypoint[0] == "launcher" else TypeError
    with pytest.raises(error, match="subject_sessions|unique names"):
        entrypoint[1]()


def test_adapter_rejects_outer_path_whitespace(tmp_path):
    (tmp_path / "neuroprobev2.json").write_text(json.dumps(_payload()))
    with pytest.raises(ValueError, match="surrounding whitespace"):
        data_adapter._select_decodable_train_recording_ids(
            manifest_dir=f" {tmp_path} ",
            dataset_provider="neuroprobev2",
            task="onset",
            recording_ids=["sub_3_trial000"],
            fold_idx=0,
        )


@pytest.mark.parametrize(
    "manifest", sorted((launch.POPULATION_DIR / "processed_1.3.0").glob("*.json"))
)
def test_packaged_manifest_tasks_are_unchanged(manifest):
    assert (
        load_decodable_manifest(
            manifest_dir=str(manifest.parent), dataset_provider=manifest.stem
        )
        == json.loads(manifest.read_text())["tasks"]
    )


@pytest.mark.parametrize("fold_idx,expected", [(0, []), (1, ["sub_3_trial000"])])
def test_adapter_retains_supported_fold_filtering(tmp_path, fold_idx, expected):
    payload = _payload()
    payload["tasks"]["onset"]["subject_session_details"][0]["supported_folds"] = [1]
    (tmp_path / "neuroprobev2.json").write_text(json.dumps(payload))
    assert (
        data_adapter._select_decodable_train_recording_ids(
            manifest_dir=str(tmp_path),
            dataset_provider="neuroprobev2",
            task="onset",
            recording_ids=["sub_3_trial000"],
            fold_idx=fold_idx,
        )
        == expected
    )
