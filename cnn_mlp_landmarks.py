# cnn_mlp_landmarks.py
import torch
import torch.nn as nn
import pytorch_lightning as pl

NUM_CLASSES = 17

class CNN_MLP(pl.LightningModule):
    def __init__(self, lr=1e-3, landmarks_input_dim=234, use_images=False):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.use_images = use_images
        self.landmarks_input_dim = landmarks_input_dim
        self.hidden_dim_cnn = 128

        if self.use_images:
            def make_cnn():
                return nn.Sequential(
                    nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
                    nn.MaxPool2d(kernel_size=4, stride=2),
                    nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
                    nn.MaxPool2d(kernel_size=4, stride=2),
                    nn.Conv2d(32, self.hidden_dim_cnn, kernel_size=5, stride=2, padding=2), nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
                )
            self.cnn_h = make_cnn()
            self.cnn_v = make_cnn()

        self.mlp = nn.Sequential(
            nn.Linear(self.landmarks_input_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU()
        )

        in_dim = (self.hidden_dim_cnn * 2 + 128) if self.use_images else 128
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, NUM_CLASSES)
        )

        self.criterion = nn.CrossEntropyLoss()

    def forward(self, batch):
        lmk_h = batch["landmarks_horizontal"]
        lmk_v = batch["landmarks_vertical"]
        x_mlp = self.mlp(torch.cat((lmk_h, lmk_v), dim=1))

        if self.use_images:
            img_h = batch["image_horizontal_left"]
            img_v = batch["image_vertical_left"]
            fh = self.cnn_h(img_h)
            fv = self.cnn_v(img_v)
            x = torch.cat((fh, fv, x_mlp), dim=1)
        else:
            x = x_mlp

        return self.classifier(x)

    def training_step(self, batch, _):
        logits = self(batch)
        y = batch["label"]
        loss = self.criterion(logits, y)
        self.log("train_loss", loss, prog_bar=False, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, _):
        logits = self(batch)
        y = batch["label"]
        preds = logits.argmax(dim=1)
        acc = (preds == y).float().mean()
        self.log("val_acc", acc, batch_size=y.size(0), prog_bar=True, on_step=False, on_epoch=True)
        return {"val_acc": acc}

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=3, factor=0.5)
        return {"optimizer": opt, "lr_scheduler": sch, "monitor": "val_acc"}
