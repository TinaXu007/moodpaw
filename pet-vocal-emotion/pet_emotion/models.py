import torch
import torch.nn as nn


class M5(nn.Module):
    def __init__(self,
                 kernel_sizes=(80, 3, 3, 3),
                 filters=(16, 16, 32, 64),
                 strides=(16, 1, 1, 1),
                 num_classes=10):
        super().__init__()
        layers = []
        in_ch = 1
        for k, f, s in zip(kernel_sizes, filters, strides):
            layers += [
                nn.Conv1d(in_ch, f, kernel_size=k, stride=s),
                nn.BatchNorm1d(f),
                nn.ReLU(),
                nn.MaxPool1d(4),
                nn.Dropout(0.3),
            ]
            in_ch = f
        layers = layers[:-1]
        self.model = nn.Sequential(*layers)
        self.fc = nn.Linear(filters[-1], num_classes)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x):
        x = self.model(x)
        x = nn.AvgPool1d(x.shape[-1])(x)
        x = x.permute(0, 2, 1)
        x = self.fc(x)
        return self.log_softmax(x)


class DogMLP(nn.Module):
    def __init__(self, in_dim=768, hidden=128, n_classes=3, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)
