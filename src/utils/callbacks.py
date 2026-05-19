import time
import torch
from torch.optim.lr_scheduler import _LRScheduler
import pytorch_lightning as pl


class TrainingTimeCallback(pl.Callback):
    def __init__(self):
        self.epoch_times = []

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start_time = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        epoch_end_time = time.time()
        epoch_time = epoch_end_time - self.epoch_start_time
        self.epoch_times.append(epoch_time)


class ModelCheckpoint(pl.Callback):
    def __init__(self, filepath, monitor='val_loss', mode='min', save_best_only=True, verbose=1):
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.verbose = verbose
        self.best = None

    def on_validation_end(self, trainer, pl_module):
        logs = trainer.callback_metrics
        current = logs.get(self.monitor)
        if current is None:
            return

        if self.best is None or (self.mode == 'min' and current < self.best) or (self.mode == 'max' and current > self.best):
            if self.verbose > 0:
                print(f"Epoch {trainer.current_epoch + 1}: {self.monitor} improved from {self.best} to {current}, saving model to {self.filepath}")
            self.best = current
            torch.save(pl_module.state_dict(), self.filepath)
        elif self.verbose > 0:
            print(f"Epoch {trainer.current_epoch + 1}: {self.monitor} did not improve from {self.best}")


class CustomLRScheduler(_LRScheduler):
    def __init__(self, optimizer, threshold1=5, threshold2=15, decay1=0.05, decay2=0.001, last_epoch=-1):
        self.threshold1 = threshold1
        self.threshold2 = threshold2
        self.decay1 = decay1
        self.decay2 = decay2
        super(CustomLRScheduler, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.threshold1:
            return [base_lr for base_lr in self.base_lrs]
        elif self.last_epoch < self.threshold2:
            return [base_lr * torch.exp(-self.decay1) for base_lr in self.base_lrs]
        else:
            return [base_lr * torch.exp(-self.decay2) for base_lr in self.base_lrs]

    def print_lr(self, is_verbose, group, lr, epoch=None):
        if is_verbose:
            epoch_str = f"epoch {epoch}: " if epoch is not None else ""
            print(f"Learning rate for {epoch_str}group {group}: {lr}")


if __name__ == "__main__":
    pass
