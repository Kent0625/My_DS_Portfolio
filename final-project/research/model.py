import torch
from torch import nn

BRANCHES = {
    "he",
    "xavier",
    "random_fixed",
    "program_fixed",
    "random_tuned",
    "program_tuned",
}


def initial_filter(method, seed):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.ones(256) / 16
    weight[:128] *= -1
    if method.startswith("random"):
        weight = weight[torch.randperm(256, generator=generator)]
    elif method in ("he", "xavier"):
        scale = (2 / (256 if method == "he" else 257)) ** 0.5
        weight = torch.randn(256, generator=generator) * scale
    return weight


class Regressor(nn.Module):
    def __init__(self, method, seed, mean, scale):
        super().__init__()
        torch.manual_seed(seed)
        self.method = method
        self.width = 7 if method == "fusion7" else 5
        self.register_buffer("mean", mean[: self.width].clone())
        self.register_buffer("scale", scale[: self.width].clone())
        width = 0
        if method != "mlp5":
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 4, 3, 2, 1),
                nn.ReLU(),
                nn.Conv2d(4, 8, 3, 2, 1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(128, 16),
                nn.ReLU(),
            )
            width += 16
        if method != "cnn":
            self.structured = nn.Sequential(nn.Linear(self.width, 12), nn.ReLU())
            width += 12
        if method in BRANCHES:
            self.spatial = nn.Parameter(
                initial_filter(method, seed), requires_grad=not method.endswith("fixed")
            )
            width += 1
        self.head = nn.Sequential(nn.Linear(width, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, images, features):
        branches = []
        if self.method != "mlp5":
            n, t = images.shape[:2]
            branches.append(
                self.encoder(images.flatten(0, 1)).reshape(n, t, 16).mean(1)
            )
        if self.method != "cnn":
            x = (features[:, : self.width] - self.mean) / self.scale
            branches.append(self.structured(x))
        if self.method in BRANCHES:
            branches.append((images.mean(1).flatten(1) @ self.spatial).unsqueeze(1))
        return self.head(torch.cat(branches, dim=1)).flatten()
