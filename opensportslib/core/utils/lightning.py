import pytorch_lightning as pl
from pytorch_lightning.callbacks.progress import TQDMProgressBar
import logging
import json
from pathlib import Path


class CustomProgressBar(TQDMProgressBar):
    """Override the custom progress bar used by pytorch lightning to change some attributes."""

    def get_metrics(self, trainer, pl_module):
        """Override the method to don't show the version number in the progress bar."""
        items = super().get_metrics(trainer, pl_module)
        items.pop("v_num", None)
        return items


class MyCallback(pl.Callback):
    """Override the Callback class of pl to change the behaviour on validation epoch end."""

    def __init__(self):
        super().__init__()

    def on_validation_epoch_end(self, trainer, pl_module):
        loss_validation = pl_module.losses.avg
        state = {
            "epoch": trainer.current_epoch + 1,
            "state_dict": pl_module.model.state_dict(),
            "best_loss": pl_module.best_loss,
            "optimizer": pl_module.optimizer.state_dict(),
        }

        # remember best prec@1 and save checkpoint
        is_better = loss_validation < pl_module.best_loss
        pl_module.best_loss = min(loss_validation, pl_module.best_loss)

        # Save the best model based on loss only if the evaluation frequency too long
        if is_better:
            pl_module.best_state = state
            # torch.save(state, best_model_path)

        # Reduce LR on Plateau after patience reached
        prevLR = pl_module.optimizer.param_groups[0]["lr"]
        pl_module.scheduler.step(loss_validation)
        currLR = pl_module.optimizer.param_groups[0]["lr"]

        if currLR is not prevLR and pl_module.scheduler.num_bad_epochs == 0:
            logging.info("\nPlateau Reached!")
        stop_lr = getattr(getattr(pl_module.cfg_train, "execution", None), "stop_lr", pl_module.scheduler.eps)
        if (
            prevLR < 2 * stop_lr
            and pl_module.scheduler.num_bad_epochs >= pl_module.scheduler.patience
        ):
            logging.info("\nPlateau Reached and no more reduction -> Exiting Loop")
            trainer.should_stop = True


class EpochHistory(pl.Callback):
    """Retain completed train/validation losses for reproduction comparisons."""

    def __init__(self, directory):
        self.path = Path(directory) / "history.json"
        self.history = []

    def on_validation_epoch_start(self, trainer, pl_module):
        self.train_loss = float(pl_module.losses.avg)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        self.history.append({"epoch": trainer.current_epoch, "train_loss": self.train_loss,
                             "valid_loss": float(pl_module.losses.avg),
                             "lr": pl_module.optimizer.param_groups[0]["lr"]})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.history, indent=2, allow_nan=False) + "\n")
        temporary.replace(self.path)
