"""A shared Transformer backbone with a separate small encoder per feature group."""
import math

import numpy as np
import torch
from torch import nn


class FusionTransformer(nn.Module):
    def __init__(self, dimensions, length=10, modality_dropout=0.15):
        super().__init__()
        self.groups = list(dimensions)
        self.modality_dropout = modality_dropout
        self.encoders = nn.ModuleDict({
            g: nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
            for g, d in dimensions.items()
        })
        # Explicit availability indicators distinguish a missing cue from a measured zero.
        self.project = nn.Linear(17 * len(dimensions), 64)
        pe = torch.zeros(length, 64)
        position = torch.arange(length).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, 64, 2).float() * (-math.log(10000) / 64))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * div), torch.cos(position * div)
        self.register_buffer("position", pe.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(64, 4, dim_feedforward=128, dropout=0.1,
                                           activation="gelu", batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.classifier = nn.Linear(64, 1)

    def forward(self, features, present):
        batch = next(iter(features.values())).shape[0]
        keep = torch.ones(batch, len(self.groups), device=self.position.device)
        if self.training and len(self.groups) > 1:
            keep = (torch.rand_like(keep) >= self.modality_dropout).float()
            # Preserve at least the box when all groups were randomly dropped.
            keep[keep.sum(dim=1) == 0, self.groups.index("box")] = 1
        embeddings = []
        for i, group in enumerate(self.groups):
            mask = present[group].float().unsqueeze(-1) * keep[:, i, None, None]
            encoded = self.encoders[group](features[group]) * mask
            embeddings.extend([encoded, mask])
        tokens = self.project(torch.cat(embeddings, dim=-1)) + self.position
        return self.classifier(self.temporal(tokens).mean(dim=1)).squeeze(-1)


def tensors_for_windows(data, normalized, windows, groups):
    features = {g: torch.from_numpy(normalized[g][windows.indices]) for g in groups}
    present = {g: torch.from_numpy(data.present[g][windows.indices]) for g in groups}
    labels = torch.tensor(windows.metadata.label.to_numpy(dtype=np.float32))
    return features, present, labels


@torch.no_grad()
def predict(model, tensors, batch_size=256):
    model.eval()
    device = next(model.parameters()).device
    features, present, labels = tensors
    predictions = []
    for start in range(0, len(labels), batch_size):
        end = start + batch_size
        x = {g: a[start:end].to(device) for g, a in features.items()}
        m = {g: a[start:end].to(device) for g, a in present.items()}
        predictions.append(torch.sigmoid(model(x, m)).cpu().numpy())
    return np.concatenate(predictions) if predictions else np.empty(0, np.float32)
