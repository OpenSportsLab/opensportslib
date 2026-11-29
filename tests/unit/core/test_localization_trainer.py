"""Validation stopping and checkpoint contracts for the native E2E trainer."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from opensportslib.core.trainer import localization_trainer


@pytest.fixture
def e2e_trainer(tmp_path, monkeypatch):
    from opensportslib.apis import Config
    from opensportslib.core.config.runtime_adapter import dict_to_namespace

    monkeypatch.setattr(localization_trainer.wandb, "watch", lambda *args, **kwargs: None)
    monkeypatch.setattr(localization_trainer.wandb, "run", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class EpochModel:
        def __init__(self, values):
            self._model = torch.nn.Linear(1, 1)
            self.values, self.trained = values, 0

        def epoch(self, loader, dali, optimizer=None, *args, **kwargs):
            if optimizer is not None:
                self.trained += 1
                with torch.no_grad():
                    self._model.weight.fill_(self.trained)
            return self.values[self.trained - 1]

        def state_dict(self):
            return self._model.state_dict()

    def build(values, *, patience=2, min_delta=0., criterion="loss", map_every=2, horizon=None, start_validation=0):
        payload = Config.from_file("examples/tennis/localization_skeleton.yaml").get_config()
        payload["TRAIN"]["epochs"] = len(values)
        payload["TRAIN"]["scheduler"]["num_epochs"] = horizon or len(values)
        payload["TRAIN"]["selection"].update(patience=patience, min_delta=min_delta)
        payload["TRAIN"]["execution"].update(criterion_valid=criterion, valid_map_every=map_every,
                                              start_valid_epoch=start_validation)
        model = EpochModel(values)
        optimizer = torch.optim.SGD(model._model.parameters(), lr=.01)
        return localization_trainer.Trainer_e2e(
            dict_to_namespace(payload), model, optimizer, torch.amp.GradScaler("cpu", enabled=False),
            torch.optim.lr_scheduler.StepLR(optimizer, 1), str(tmp_path), False)

    return build


@pytest.mark.parametrize("values,patience,min_delta,completed,selected", [
    ([1., .7, .71, .72, .6], 2, 0., 4, 2),
    ([1., .96, .92, .88, .87, .86, .85, .1], 3, .1, 7, 7),
    ([1., 1., 1.], 0, 0., 3, 1),
])
def test_e2e_validation_plateau_preserves_selected_and_latest_checkpoints(
        e2e_trainer, values, patience, min_delta, completed, selected):
    trainer = e2e_trainer(values, patience=patience, min_delta=min_delta)
    trainer.train([], [], ["swing"])
    summary = json.loads((Path(trainer.save_dir) / "training_summary.json").read_text())
    assert summary["epochs_completed"] == completed and summary["selected_epoch"] == selected
    assert summary["stop_reason"] == ("validation_plateau" if patience else "max_epochs")
    assert [row["epoch"] for row in summary["history"]] == list(range(1, completed+1))
    best = torch.load(trainer.best_checkpoint_path, weights_only=False)
    latest = torch.load(Path(trainer.save_dir) / "latest_checkpoint.pt", weights_only=False)
    assert best["epoch"] == selected-1 and latest["epoch"] == completed-1
    assert best["best_criterion_valid"] == values[selected-1]
    # Final validation uses the actual selected model, including tiny gains on
    # the stopping epoch; checkpoint epoch numbers retain their existing base.
    assert trainer.model._model.weight.item() == selected


@pytest.mark.parametrize("metric,tolerances", [("precise", [0, 1, 2, 4]), ("tight", None)])
def test_e2e_map_patience_counts_only_measurements_and_keeps_zero_map(e2e_trainer, monkeypatch, metric, tolerances):
    trainer = e2e_trainer([1.] * 7, patience=1, criterion="map", map_every=2)
    trainer.cfg_valid_data_frames = SimpleNamespace(dataloader=None, metric=metric)
    dataset = SimpleNamespace()
    monkeypatch.setattr(localization_trainer, "build_dataset", lambda *args, **kwargs:
                        SimpleNamespace(cfg=None, building_dataset=lambda *args, **kwargs: dataset))
    measured = []
    def measure(*args, **kwargs):
        assert kwargs["frame_tolerances"] == tolerances
        measured.append(trainer.model.trained)
        return 0.
    monkeypatch.setattr(localization_trainer, "infer_and_process_predictions_e2e", measure)
    trainer.train([], [], ["swing"])
    assert measured == [1, 3] and trainer.epochs_completed == 3
    assert trainer.best_epoch == 0 and trainer.best_checkpoint_path
    assert trainer.stop_reason == "validation_plateau"


def test_e2e_rejects_nonfinite_validation_loss(e2e_trainer):
    trainer = e2e_trainer([float("nan")])
    with pytest.raises(ValueError, match="not finite at epoch 1"):
        trainer.train([], [], ["swing"])


@pytest.mark.parametrize("settings", [{"patience": -1}, {"min_delta": -.1}, {"min_delta": float("nan")}])
def test_e2e_rejects_invalid_stopping_settings(e2e_trainer, settings):
    with pytest.raises(ValueError, match="Early-stopping"):
        e2e_trainer([1.], **settings)


def test_e2e_uses_configured_one_epoch_limit(e2e_trainer):
    trainer = e2e_trainer([1.], patience=0)
    trainer.train([], [], ["swing"])
    assert trainer.num_epochs == 1 and trainer.epochs_completed == 1
    assert trainer.stop_reason == "max_epochs"
    assert Path(trainer.best_checkpoint_path).is_file()
    checkpoint = torch.load(Path(trainer.save_dir) / "latest_checkpoint.pt", weights_only=False)
    assert checkpoint["epoch"] == 0
    summary = json.loads((Path(trainer.save_dir) / "training_summary.json").read_text())
    assert summary["history"][0]["train"] == 1.


@pytest.mark.parametrize("start_validation", [0, 30])
def test_bounded_e2e_returns_latest_without_extra_or_advanced_validation(e2e_trainer, monkeypatch, start_validation):
    trainer = e2e_trainer([1.], patience=0, criterion="map", horizon=50, start_validation=start_validation)
    trainer.cfg_valid_data_frames = SimpleNamespace(dataloader=None, metric="precise")
    monkeypatch.setattr(localization_trainer, "build_dataset", lambda *a, **k:
                        SimpleNamespace(cfg=None, building_dataset=lambda *a, **k: SimpleNamespace()))
    measured = []
    monkeypatch.setattr(localization_trainer, "infer_and_process_predictions_e2e",
                        lambda *a, **k: measured.append(True) or 0.)
    monkeypatch.setattr(trainer, "_run_final_evaluation", lambda *a, **k: pytest.fail("Bounded runs must not run final evaluation"))
    trainer.train([], [], ["swing"])
    assert measured == ([True] if start_validation == 0 else [])
    assert Path(trainer.best_checkpoint_path).name == "latest_checkpoint.pt"
    assert trainer.config.TRAIN.scheduler.num_epochs == 50
    record = json.loads((Path(trainer.save_dir) / "loss.json").read_text())[0]
    assert record["validation_measured"] is (start_validation == 0)
