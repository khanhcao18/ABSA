"""Final-Test consent, fixed checkpoint identity and canonical score-only exports."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts/score_baselines_phobert.py"
    spec = importlib.util.spec_from_file_location("score_baselines_phobert", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = load_script()


def test_test_evaluation_requires_final_flag_before_files_are_created(tmp_path):
    with pytest.raises(ValueError, match="--final-test"):
        score.run(SimpleNamespace(final_test=False, output=tmp_path / "result"))
    assert not (tmp_path / "result").exists()


def test_shared_train_dev_hashes_are_enforced():
    identities = dict(split_hashes={s: dict(sha256=s) for s in ("train", "dev")})
    config = dict(datasets={s: dict(sha256=s) for s in ("train", "dev")})
    score.check_references(config, identities)
    config["datasets"]["train"]["sha256"] = "different-data"
    with pytest.raises(ValueError, match="different train"):
        score.check_references(config, identities)


@pytest.mark.parametrize("change", [None, "hash", "epoch", "test_used", "smoke"])
def test_only_user_selected_checkpoint_is_accepted(tmp_path, change):
    record = dict(
        selection_confirmed_by_user=True,
        test_used_for_selection=False,
        checkpoint_epoch=7,
        checkpoint_sha256="pinned",
    )
    predictor = SimpleNamespace(epoch=7, checkpoint_hash="pinned", config=dict(smoke=False))
    if change == "hash":
        predictor.checkpoint_hash = "different"
    elif change == "epoch":
        predictor.epoch = 15
    elif change == "test_used":
        record["test_used_for_selection"] = True
    elif change == "smoke":
        predictor.config["smoke"] = True
    (tmp_path / "selection.json").write_text(json.dumps(record))
    if change:
        with pytest.raises(ValueError, match="user-confirmed"):
            score.check_selected_phobert(tmp_path, predictor)
    else:
        assert score.check_selected_phobert(tmp_path, predictor)["checkpoint_epoch"] == 7


def test_model_labels_are_safe_in_export_paths():
    assert score.model_slug("Joint w/o Share") == "joint_without_share"
    assert score.model_slug("LSTM + Attention") == "lstm_attention"
    assert all("/" not in score.model_slug(name) for name, _, _ in score.BASELINES)
