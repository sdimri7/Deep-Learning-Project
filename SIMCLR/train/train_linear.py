from models.simclr import SimCLRModel
from models.losses.nt_xent import NTXentLoss
from utils.train_utils import Trainer
from utils.data_utils import AverageMeter

import os, json, torch, time, argparse
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import yaml
import numpy as np
from pdb import set_trace


class LinearEvalTrainer(Trainer):
    def __init__(self, config, checkpoint_dir=None, device=None):
        super().__init__(
            config, output_dir=checkpoint_dir, device=device, pretrain=False
        )
        self.net = self._init_model()
        self.optimizer = self._init_optimizer()
        self.criterion = nn.CrossEntropyLoss()

    @staticmethod
    def _build_model(cfg):
        return SimCLRModel(cfg)

    def _init_model(self):
        net = self._build_model(self.config).to(self.device)
        ckpt = torch.load(
            "./checkpoints/simclr_pretrain3_cifar.pth",
            map_location=self.device,
            weights_only=True,
        )
        net.encoder.load_state_dict(ckpt["encoder"])
        for p in net.encoder.parameters():
            p.requires_grad = False
        net.linear_eval = True
        return net

    def _init_optimizer(self):
        if not self.pretrain:
            return torch.optim.SGD(
                self.net.classifier.parameters(),
                lr=self.config.train.lr,
                momentum=self.config.optimizer.momentum,
                weight_decay=self.config.optimizer.weight_decay,
            )
        else:
            return torch.optim.Adam(
                self.net.parameters(),
                lr=self.config.train.lr,
                weight_decay=self.config.optimizer.weight_decay,
            )

    def train(self):
        start = time.time()
        epoch_losses, epoch_accs = [], []

        for epoch in range(self.config.train.n_epochs):
            self.net.train()
            self.net.encoder.eval()
            loss_meter = AverageMeter()
            acc_meter = AverageMeter()
            iter_meter = AverageMeter()
            for i, (images, labels) in enumerate(self.train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                _, logits = self.net(images)
                loss = self.criterion(logits, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                loss_meter.update(loss.item())
                acc_meter.update((logits.argmax(1) == labels).float().mean().item() * 100)

            iter_meter.update(time.time() - start)
            epoch_losses.append(float(loss_meter.avg))
            epoch_accs.append(float(acc_meter.avg))

            print(
                f"Epoch: [{epoch}][{i}/{len(self.train_loader)}]\t"
                f"Loss {loss_meter.val:.3f} ({loss_meter.avg:.3f})\t"
                f"Time {iter_meter.val:.3f} ({iter_meter.avg:.3f})\t"
                f"ACC {acc_meter.val:.3f} ({acc_meter.avg:.3f})\t"
            )

        total_time = time.time() - start
        print(f"Completed in {total_time:.3f}")

        self.save_model(
            self.net, f"{self.output_dir}/simclr_lineareval_{self.dataset.lower()}.pth"
        )

        metrics = {
            "epoch_losses": epoch_losses,
            "epoch_accs": epoch_accs,
            "total_time_s": round(total_time, 3),
            "n_epochs": self.config.train.n_epochs,
            "dataset": self.dataset,
        }
        metrics_path = f"{self.output_dir}/linear_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved to {metrics_path}")

    def test(self):
        CIFAR10_CLASSES = [
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ]

        self.net.eval()
        loss_meter = AverageMeter()
        iter_meter = AverageMeter()
        correct = 0
        total = 0
        num_classes = 10 
        correct_per_class = [0] * num_classes
        total_per_class = [0] * num_classes
        with torch.no_grad():
            for i, (images, labels) in enumerate(self.test_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                _, logits = self.net(images)
                loss = self.criterion(logits, labels)
                loss_meter.update(loss.item())
                preds = logits.argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                for c in range(num_classes):
                    mask = labels == c
                    total_per_class[c] += mask.sum().item()
                    correct_per_class[c] += (preds[mask] == labels[mask]).sum().item()

        acc = 100.0 * correct / total

        print(
            f"FINAL TEST RESULTS\t"
            f"Loss {loss_meter.val:.3f} ({loss_meter.avg:.3f})\t"
            f"Time {iter_meter.val:.3f} ({iter_meter.avg:.3f})\t"
            f"Average Accuracy ({acc})\t"
        )

        per_class_acc = {}
        print("\nPer-class accuracy:")
        for c in range(num_classes):
            if total_per_class[c] > 0:
                class_acc = 100.0 * correct_per_class[c] / total_per_class[c]
                per_class_acc[CIFAR10_CLASSES[c]] = round(class_acc, 2)
                print(f"{CIFAR10_CLASSES[c]}: {class_acc:.2f}%")
            else:
                per_class_acc[CIFAR10_CLASSES[c]] = None
                print(f"{CIFAR10_CLASSES[c]}: No samples")

        test_results = {
            "avg_accuracy": round(acc, 2),
            "avg_loss": round(loss_meter.avg, 4),
            "per_class_accuracy": per_class_acc,
        }
        results_path = f"{self.output_dir}/test_results.json"
        with open(results_path, "w") as f:
            json.dump(test_results, f, indent=2)
        print(f"Test results saved to {results_path}")
