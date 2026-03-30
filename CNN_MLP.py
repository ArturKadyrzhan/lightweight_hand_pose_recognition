import torch
import torch.nn as nn  # to create nn layers
import pytorch_lightning as pl # to simplify training and validation

class CNN_MLP(pl.LightningModule):
    def __init__(self, lr=1e-3, landmarks_input_dim=234):
        super().__init__()
        self.lr = lr
        self.hidden_dim_cnn = 128
        self.landmarks_input_dim = landmarks_input_dim

        # CNN for img
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2),
            nn.ReLU(),
            nn.MaxPool2d(4, 2),
            nn.Conv2d(16, 32, 5, 2, 2),
            nn.ReLU(),
            nn.MaxPool2d(4, 2),
            nn.Conv2d(32, self.hidden_dim_cnn, 5, 2, 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        # MLP for landmarks
        self.mlp = nn.Sequential(
            nn.Linear(self.landmarks_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # Classificator
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dim_cnn * 2 + 128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 17)
        )

        self.criterion = nn.CrossEntropyLoss()

    # Take two img(horizontal and vertical) send them by same CNN conv_layers
    # then merge landmarks(hor&vertical) send to MLP and in result concatenate them in torch.cat and sent them to classify
    def forward(self, batch):
        img_h = batch["image_horizontal_left"]
        img_v = batch["image_vertical_left"]
        lmk_h = batch["landmarks_horizontal"]
        lmk_v = batch["landmarks_vertical"]

        xh = self.conv_layers(img_h)
        xv = self.conv_layers(img_v)
        x_mlp = self.mlp(torch.cat((lmk_h, lmk_v), dim=1))
        x = torch.cat((xh, xv, x_mlp), dim=1)
        return self.classifier(x)

    # for each batch count predictions and loss then log train_loss
    def training_step(self, batch, _):
        logits = self(batch)
        y = batch["label"]
        loss = self.criterion(logits, y)
        self.log("train_loss", loss)
        return loss

    # compute accuracy val_acc
    def validation_step(self, batch, _):
        logits = self(batch)
        y = batch["label"]
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("val_acc", acc, batch_size=y.size(0))
        return {"val_acc": acc, "n": y.size(0)}

    # reduce lr if after 3 epoch val acc is not growing
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=3, factor=0.5)
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_acc"}
