# import tensorflow as tf
# from tensorflow import keras
import lightning as L
import torch
from torch import nn
import torch.nn.functional as F
import torchmetrics
import os
from typing import List, Dict, Any

class BaseClassificationModelTorch(L.LightningModule):
    def __init__(self, num_classes, lr, log_path, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.num_classes = num_classes
        self.lr = lr
        self.log_path = log_path

        # Define loss function
        self.loss_fn = nn.CrossEntropyLoss()

        # Metrics for training
        self.train_accuracy = torchmetrics.Accuracy(
            task="multiclass", num_classes=num_classes
        )
        self.train_loss = torchmetrics.MeanMetric()
        self.train_f1 = torchmetrics.F1Score(task="multiclass", num_classes=num_classes)
        self.train_auroc = torchmetrics.AUROC(
            task="multiclass", num_classes=num_classes
        )
        self.train_recall = torchmetrics.Recall(task="multiclass", num_classes=num_classes, average="macro")
        self.train_precision = torchmetrics.Precision(task="multiclass", num_classes=num_classes, average="macro")
        self.train_stats = torchmetrics.StatScores(task="multiclass", num_classes=num_classes, average=None)

        self.train_confusion_matrix = torchmetrics.ConfusionMatrix(
            task="multiclass", num_classes=num_classes, normalize=None
        )

        # Metrics for testing
        self.test_accuracy = torchmetrics.Accuracy(
            task="multiclass", num_classes=num_classes
        )
        self.test_loss = torchmetrics.MeanMetric()
        self.test_f1 = torchmetrics.F1Score(task="multiclass", num_classes=num_classes)
        self.test_auroc = torchmetrics.AUROC(task="multiclass", num_classes=num_classes)
        self.test_recall = torchmetrics.Recall(task="multiclass", num_classes=num_classes, average="macro")
        self.test_precision = torchmetrics.Precision(task="multiclass", num_classes=num_classes, average="macro")
        self.test_stats = torchmetrics.StatScores(task="multiclass", num_classes=num_classes, average=None)

        # # Binary metrics for training
        # self.train_accuracy = torchmetrics.Accuracy("binary")
        # self.train_loss = torchmetrics.MeanMetric()
        # self.train_f1 = torchmetrics.F1Score("binary")
        # self.train_auroc = torchmetrics.AUROC("binary")
        # self.train_recall = torchmetrics.Recall("binary")
        # self.train_precision = torchmetrics.Precision("binary")
        # self.train_specificity = torchmetrics.Specificity("binary")
        # self.train_stats = torchmetrics.StatScores("binary", average=None)
        # # Binary metrics for testing
        # self.test_accuracy = torchmetrics.Accuracy("binary")
        # self.test_loss = torchmetrics.MeanMetric()
        # self.test_f1 = torchmetrics.F1Score("binary")
        # self.test_auroc = torchmetrics.AUROC("binary")
        # self.test_recall = torchmetrics.Recall("binary")
        # self.test_precision = torchmetrics.Precision("binary")
        # self.test_specificity = torchmetrics.Specificity("binary")
        # self.test_stats = torchmetrics.StatScores("binary", average=None)
        self.logger

    def forward(self, x):
        """
        This method should be overridden by subclasses to define the forward pass.

        Args:
            x (torch.Tensor): Input tensor.

        Raises:
            NotImplementedError: If the method is not overridden by a subclass.
        """
        raise NotImplementedError("Override the forward method for inherited class")

    def training_step(self, batch, batch_idx):
        y = batch["label"]
        predictions = self(batch)
        loss = self.loss_fn(predictions, y)
        self.train_loss(loss)
        self.train_accuracy(predictions, y)
        self.train_f1(predictions, y)
        self.train_auroc(predictions, y)
        self.train_recall(predictions, y)
        self.train_precision(predictions, y)
        self.log("train_loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_accuracy", self.train_accuracy, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_f1", self.train_f1, on_step=True, on_epoch=True)
        self.log("train_auroc", self.train_auroc, on_step=True, on_epoch=True)
        self.log("train_recall", self.train_recall, on_step=True, on_epoch=True)
        self.log("train_precision", self.train_precision, on_step=True, on_epoch=True)

        # self.train_confusion_matrix(predictions, y)

        self.train_stats(predictions, y)
        return loss

    def validation_step(self, batch, batch_idx):
        y = batch["label"]
        predictions = self(batch)
        loss = self.loss_fn(predictions, y)
        self.test_loss(loss)
        self.test_accuracy(predictions, y)
        self.test_f1(predictions, y)
        self.test_auroc(predictions, y)
        self.test_recall(predictions, y)
        self.test_precision(predictions, y)
        stats = self.test_stats(predictions, y)
        self.log("val_loss", self.test_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("val_accuracy", self.test_accuracy, on_step=True, on_epoch=True, prog_bar=True)
        self.log("val_f1", self.test_f1, on_step=True, on_epoch=True)
        self.log("val_auroc", self.test_auroc, on_step=True, on_epoch=True)
        self.log("val_recall", self.test_recall, on_step=True, on_epoch=True)
        self.log("val_precision", self.test_precision, on_step=True, on_epoch=True)
        return loss

    def test_step(self, batch, batch_idx):
        y = batch["label"]
        predictions = self(batch)
        loss = self.loss_fn(predictions, y)
        self.test_loss(loss)
        self.test_accuracy(predictions, y)
        self.test_f1(predictions, y)
        self.test_auroc(predictions, y)
        self.test_recall(predictions, y)
        self.test_precision(predictions, y)
        stats = self.test_stats(predictions, y)
        self.log("test_loss", self.test_loss, on_step=True, on_epoch=True)
        self.log("test_accuracy", self.test_accuracy, on_step=True, on_epoch=True)
        self.log("test_f1", self.test_f1, on_step=True, on_epoch=True)
        self.log("test_auroc", self.test_auroc, on_step=True, on_epoch=True)
        self.log("test_recall", self.test_recall, on_step=True, on_epoch=True)
        self.log("test_precision", self.test_precision, on_step=True, on_epoch=True)

        # Log StatScores components separately (only on_epoch)
        return loss

    def on_validation_epoch_end(self):
        # # Log confusion matrix
        # cm = self.test_confusion_matrix.compute()
        # self.log("val_confusion_matrix", cm, on_epoch=True, prog_bar=False)
        # self.log_metrics("val", self.test_loss, self.test_accuracy)
        test_stats = self.test_stats.compute()
        for class_idx in range(self.num_classes):
            tp = test_stats[class_idx, 0]
            fp = test_stats[class_idx, 1]
            tn = test_stats[class_idx, 2]
            fn = test_stats[class_idx, 3]
            sup = test_stats[class_idx, 4]

            self.log(f"val_tp_{class_idx}", tp, on_epoch=True)
            self.log(f"val_fp_{class_idx}", fp, on_epoch=True)
            self.log(f"val_tn_{class_idx}", tn, on_epoch=True)
            self.log(f"val_fn_{class_idx}", fn, on_epoch=True)
            self.log(f"val_sup_{class_idx}", sup, on_epoch=True)
        # Reset metrics after logging
        self.test_stats.reset()

    def on_train_epoch_end(self):
        train_stats = self.train_stats.compute()
        for class_idx in range(self.num_classes):
            tp = train_stats[class_idx, 0]
            fp = train_stats[class_idx, 1]
            tn = train_stats[class_idx, 2]
            fn = train_stats[class_idx, 3]
            sup = train_stats[class_idx, 4]

            self.log(f"train_tp_{class_idx}", tp, on_epoch=True)
            self.log(f"train_fp_{class_idx}", fp, on_epoch=True)
            self.log(f"train_tn_{class_idx}", tn, on_epoch=True)
            self.log(f"train_fn_{class_idx}", fn, on_epoch=True)
            self.log(f"train_sup_{class_idx}", sup, on_epoch=True)
        # Reset metrics after logging
        self.train_stats.reset()

    def on_test_epoch_end(self):
        test_stats = self.test_stats.compute()
        for class_idx in range(self.num_classes):
            tp = test_stats[class_idx, 0]
            fp = test_stats[class_idx, 1]
            tn = test_stats[class_idx, 2]
            fn = test_stats[class_idx, 3]
            sup = test_stats[class_idx, 4]

            self.log(f"test_tp_{class_idx}", tp, on_epoch=True)
            self.log(f"test_fp_{class_idx}", fp, on_epoch=True)
            self.log(f"test_tn_{class_idx}", tn, on_epoch=True)
            self.log(f"test_fn_{class_idx}", fn, on_epoch=True)
            self.log(f"test_sup_{class_idx}", sup, on_epoch=True)
        # Reset metrics after logging
        self.test_stats.reset()
        
    def activation_fun(self):
        if self.activation == "relu":
            return nn.ReLU()
        elif self.activation == "tanh":
            return nn.Tanh()
        elif self.activation == "sigmoid":
            return nn.Sigmoid()
        elif self.activation == "leaky_relu":
            return nn.LeakyReLU()
        else:
            raise ValueError(f"Unsupported activation function: {self.activation}")

    def on_epoch_end(self):
        # Reset metrics at the end of each epoch
        self.train_accuracy.reset()
        self.test_accuracy.reset()
        self.train_recall.reset()
        self.train_precision.reset()
        self.train_stats.reset()
        self.test_recall.reset()
        self.test_precision.reset()
        self.test_stats.reset()
        self.train_f1.reset()
        self.test_f1.reset()
        self.train_auroc.reset()
        self.test_auroc.reset()


    def configure_optimizers(self):
        """
        Configures the optimizer for the model.

        Returns:
            torch.optim.Optimizer: The optimizer to use for training.
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer, patience=10, factor=0.5, mode="min"
        )
        out_dict = {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
            "monitor": "val_loss",
        }
        return out_dict

    def info(self):
        """
        Returns the model information as a dictionary.
        Returns:
            dict: A dictionary containing the model information.
        """
        num_parameters = sum(p.numel() for p in self.parameters() if p.requires_grad)
        model_info = {
            "Model name": self.__class__.__name__,
            "Number of parameters": num_parameters,
            "Number of classes": self.num_classes,
            "Learning rate": self.lr,
            "Activation": self.activation,
        }
        return model_info


    def tabular_activation_fun(self) -> nn.Module:
        if self.tabular_activation == "relu":
            return nn.ReLU()
        elif self.tabular_activation == "sigmoid":
            return nn.Sigmoid()
        elif self.tabular_activation == "tanh":
            return nn.Tanh()
        else:
            raise ValueError(f"Unsupported activation function: {self.tabular_activation}")

    def _build_tabular_network(
        self,
        input_size: int,
        layer_sizes: List[int],
        tabular_dropout_rate: float,
        add_last_activation: bool = True,
    ) -> nn.Module:
        layers: List[nn.Module] = []
        in_features = input_size
        for i, out_features in enumerate(layer_sizes):
            layers.append(nn.Linear(in_features, out_features))
            is_last_layer = i == len(layer_sizes) - 1
            if not is_last_layer or add_last_activation:
                layers.append(self.tabular_activation_fun())
                layers.append(nn.Dropout(tabular_dropout_rate))
            in_features = out_features
        return nn.Sequential(*layers)

if __name__ == "__main__":
    pass
