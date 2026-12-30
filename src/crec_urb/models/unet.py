import numpy as np
import rasterio
import torch
from hyperopt import hp
from torch import nn
from torch.nn import functional as F

from ..paths import PROCESSED
from .data import MANY_AREAS

TILE, MARGIN = 512, 64


def load_maps(area, year):
    """Every layer of one area and year as {name: 2-D array}."""
    with rasterio.open(PROCESSED / area / f"capas_{year}.tif") as src:
        return dict(zip(src.descriptions, src.read()))


def _conv(inputs, outputs, dropout):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.GroupNorm(8, outputs),
        nn.ReLU(),
        nn.Dropout2d(dropout),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.GroupNorm(8, outputs),
        nn.ReLU(),
    )


class Net(nn.Module):
    def __init__(self, inputs, depth, filters, dropout):
        super().__init__()
        sizes = [filters * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList(_conv(a, b, dropout) for a, b in zip([inputs, *sizes], sizes))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, 2) for a, b in zip(sizes, sizes[1:]))
        self.merge = nn.ModuleList(_conv(2 * a, a, dropout) for a in sizes[:-1])
        self.out = nn.Conv2d(filters, 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = self.merge[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.out(x)[:, 0]


class UNet:
    """Convolutional network that reads the whole map. Loss and predictions use unbuilt pixels only."""

    name, file = "unet", "modelo.pt"
    random_tries = 5  # each try takes minutes, so few fit in the time limit

    @staticmethod
    def steps(device, areas):
        """Fewest, most and interval of training steps to try."""
        return (60, 200, 20) if device == "cpu" else (200, 1000, 100) if areas < MANY_AREAS else (1000, 3000, 250)

    @staticmethod
    def space(device="cpu", areas=1):
        # Without a GPU the larger networks take hours per combination
        gpu, steps = device != "cpu", hp.quniform("pasos", *UNet.steps(device, areas))
        if gpu and areas >= MANY_AREAS:
            # The national search with the limits below chose the largest filters, steps and crops.
            # Crops stay at 256: beyond that they only add pixels per step, which more steps also do
            return {
                "profundidad": hp.choice("profundidad", [2, 3, 4]),
                "filtros": hp.choice("filtros", [64, 96]),
                "dropout": hp.uniform("dropout", 0, 0.4),
                "lr": hp.loguniform("lr", np.log(1e-4), np.log(3e-3)),
                "weight_decay": hp.loguniform("weight_decay", np.log(1e-6), np.log(1e-2)),
                "pasos": steps,
                "peso_positivos": hp.loguniform("peso_positivos", 0, np.log(6)),
                "recorte": hp.choice("recorte", [256]),
            }
        return {
            "profundidad": hp.choice("profundidad", [2, 3, 4] if gpu else [2, 3]),
            "filtros": hp.choice("filtros", [16, 32, 64] if gpu else [8, 16]),
            "dropout": hp.uniform("dropout", 0, 0.4),
            "lr": hp.loguniform("lr", np.log(3e-4), np.log(1e-2)),
            "weight_decay": hp.loguniform("weight_decay", np.log(1e-6), np.log(1e-2)),
            "pasos": steps,
            "peso_positivos": hp.loguniform("peso_positivos", 0, np.log(15)),
            "recorte": hp.choice("recorte", [128, 192, 256] if gpu else [96, 128]),
        }

    @staticmethod
    def known(params, device, areas):
        """Where a repeated search starts: the settings already chosen, and the same with the most training."""
        return [params, {**params, "pasos": float(UNet.steps(device, areas)[1])}]

    def __init__(self, params, threads=4, device="cpu", tuning=False):
        self.params, self.device = params, device
        torch.set_num_threads(threads)

    def _batch(self, images, rng, size, count):
        """Random crops centred on training pixels, with random flips."""
        xs, ys, ws = [], [], []
        for _ in range(count):
            x, y, w, centres = images[rng.choice(len(images), p=self.share)]
            r, c = centres[rng.integers(len(centres))]
            top = int(np.clip(r - rng.integers(size), 0, max(x.shape[1] - size, 0)))
            left = int(np.clip(c - rng.integers(size), 0, max(x.shape[2] - size, 0)))
            part = [a[..., top : top + size, left : left + size].astype("float32") for a in (x, y, w)]
            gap = [(0, size - part[1].shape[0]), (0, size - part[1].shape[1])]
            part = [np.pad(a, [(0, 0)] * (a.ndim - 2) + gap) for a in part]
            # Flipping the map also flips the slope direction: east-west is the sine, north-south the cosine
            for axis, channel in ((-1, self.sin), (-2, self.cos)):
                if rng.random() < 0.5:
                    part = [np.flip(a, axis).copy() for a in part]
                    part[0][channel] *= -1
            for store, a in zip((xs, ys, ws), part):
                store.append(a)
        return [torch.from_numpy(np.stack(a)).to(self.device) for a in (xs, ys, ws)]

    def fit(self, images, names, seed=0, batch=8):
        """images = [(inputs CxHxW, outcome HxW, pixels to learn from HxW, their row and column)]"""
        torch.manual_seed(seed)
        rng, p = np.random.default_rng(seed), self.params
        self.sin, self.cos = names.index("orientacion_sen"), names.index("orientacion_cos")
        sizes = np.array([len(place) for *_, place in images], float)
        self.share = sizes / sizes.sum()  # every pixel has the same chance, whatever its city
        self.net = Net(len(names), p["profundidad"], p["filtros"], p["dropout"]).to(self.device)
        steps = int(p["pasos"])
        opt = torch.optim.AdamW(self.net.parameters(), p["lr"], weight_decay=p["weight_decay"])
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, p["lr"], total_steps=steps)
        weight = torch.tensor(p["peso_positivos"], device=self.device)
        self.net.train()
        for _ in range(steps):
            x, y, w = self._batch(images, rng, p["recorte"], batch)
            loss = F.binary_cross_entropy_with_logits(self.net(x), y, pos_weight=weight, reduction="none")
            loss = (loss * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            schedule.step()
        return self

    @torch.inference_mode()
    def predict(self, x):
        """Map of probabilities, predicted in overlapping tiles so large cities fit in memory."""
        self.net.eval()
        height, width = x.shape[1:]
        out = np.zeros((height, width), "float32")
        around = np.arange(-MARGIN, TILE + MARGIN)
        for r in range(0, height, TILE):
            for c in range(0, width, TILE):
                rows, cols = np.clip(r + around, 0, height - 1), np.clip(c + around, 0, width - 1)
                block = x[:, rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].astype("float32")
                block = block[:, rows - rows[0]][:, :, cols - cols[0]]
                tile = torch.from_numpy(block)[None].to(self.device)
                score = torch.sigmoid(self.net(tile))[0, MARGIN : MARGIN + TILE, MARGIN : MARGIN + TILE].cpu().numpy()
                out[r : r + TILE, c : c + TILE] = score[: height - r, : width - c]
        return out

    def save(self, path):
        torch.save({"parametros": self.params, "pesos": self.net.state_dict()}, path)
