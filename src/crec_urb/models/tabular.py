import joblib
import numpy as np
import torch
from hyperopt import hp
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, rbf_kernel
from sklearn.svm import SVC
from torch import nn
from xgboost import XGBClassifier

from .data import MANY_AREAS

CHUNK = 20_000


def balanced_sample(y, size, rng):
    """Random undersampling with equal classes, as in the article."""
    half = min(size // 2, int(y.sum()), int((~y).sum()))
    return np.concatenate([rng.choice(np.flatnonzero(y == c), half, replace=False) for c in (True, False)])


class SVM:
    """Penalized SVM. Its cost grows with the square of the rows, so it trains on a balanced sample."""

    name, file = "svm", "modelo.joblib"
    tuning_rows, final_rows = 6_000, 20_000

    @staticmethod
    def space(device="cpu", areas=1):
        kernels = [
            {"kernel": "linear"},
            {"kernel": "rbf", "gamma": hp.loguniform("gamma_rbf", np.log(1e-3), np.log(3))},
            {
                "kernel": "poly",
                "degree": hp.choice("degree", [2, 3, 4, 5]),
                "gamma": hp.loguniform("gamma_poly", np.log(1e-3), np.log(0.3)),
            },
        ]
        return {"C": hp.loguniform("C", np.log(0.1), np.log(100)), "kernel": hp.choice("kernel", kernels)}

    def __init__(self, params, threads=4, device="cpu", tuning=False):
        self.params = {"C": params["C"], **params["kernel"]}
        self.rows = self.tuning_rows if tuning else self.final_rows

    def fit(self, x, y, seed=0):
        rows = balanced_sample(y, self.rows, np.random.default_rng(seed))
        coef0 = {"coef0": 1.0} if self.params["kernel"] == "poly" else {}
        model = SVC(**self.params, **coef0, cache_size=2000, max_iter=3_000_000).fit(x[rows], y[rows])
        self.support, self.weights = model.support_vectors_, model.dual_coef_[0].astype("float32")
        self.bias = float(model.intercept_[0])
        return self

    def _kernel(self, x):
        kind, gamma = self.params["kernel"], self.params.get("gamma")
        if kind == "linear":
            return linear_kernel(x, self.support)
        if kind == "rbf":
            return rbf_kernel(x, self.support, gamma=gamma)
        return polynomial_kernel(x, self.support, degree=self.params["degree"], gamma=gamma, coef0=1)

    def predict(self, x):
        parts = [self._kernel(x[i : i + CHUNK]) @ self.weights + self.bias for i in range(0, len(x), CHUNK)]
        return np.concatenate(parts).astype("float32")

    def save(self, path):
        joblib.dump(self, path)


class Boosting:
    """Runs on the CPU even when there is a GPU; it only needs seconds."""

    name, file = "xgboost", "modelo.json"

    @staticmethod
    def space(device="cpu", areas=1):
        many = areas >= MANY_AREAS  # more data supports more and deeper trees
        return {
            "n_estimators": hp.quniform("n_estimators", 100, 2000 if many else 600, 50),
            "max_depth": hp.quniform("max_depth", 3, 12 if many else 9, 1),
            "learning_rate": hp.loguniform("learning_rate", np.log(0.003 if many else 0.01), np.log(0.3)),
            "min_child_weight": hp.loguniform("min_child_weight", np.log(1), np.log(200)),
            "subsample": hp.uniform("subsample", 0.5, 1),
            "colsample_bytree": hp.uniform("colsample_bytree", 0.4, 1),
            "gamma": hp.uniform("gamma", 0, 5),
            "reg_lambda": hp.loguniform("reg_lambda", np.log(0.1), np.log(50)),
        }

    def __init__(self, params, threads=4, device="cpu", tuning=False):
        whole = {k: int(params[k]) for k in ("n_estimators", "max_depth")}
        self.model = XGBClassifier(**{**params, **whole}, tree_method="hist", n_jobs=threads)

    def fit(self, x, y, seed=0):
        self.model.set_params(random_state=seed).fit(x, y)
        return self

    def predict(self, x):
        return self.model.predict_proba(x)[:, 1]

    def save(self, path):
        self.model.save_model(path)


class Network:
    """Fully connected network with two or three hidden layers."""

    name, file = "red", "modelo.pt"

    @staticmethod
    def space(device="cpu", areas=1):
        layers = [
            [hp.quniform(f"nodos_{n}_{i}", 16, 256, 16) for i in range(1, n + 1)]
            for n in (2, 3)
        ]
        return {
            "nodos": hp.choice("capas", layers),
            "dropout": hp.uniform("dropout", 0, 0.5),
            "lr": hp.loguniform("lr", np.log(1e-4), np.log(1e-2)),
            "weight_decay": hp.loguniform("weight_decay", np.log(1e-6), np.log(1e-2)),
            "epocas": hp.quniform("epocas", 4, 20, 2),
            "peso_positivos": hp.loguniform("peso_positivos", 0, np.log(15)),
        }

    def __init__(self, params, threads=4, device="cpu", tuning=False):
        self.params, self.device = {**params, "nodos": [int(n) for n in params["nodos"]]}, device
        torch.set_num_threads(threads)

    def _build(self, inputs):
        layers = []
        for nodes in self.params["nodos"]:
            layers += [nn.Linear(inputs, nodes), nn.BatchNorm1d(nodes), nn.ReLU(), nn.Dropout(self.params["dropout"])]
            inputs = nodes
        return nn.Sequential(*layers, nn.Linear(inputs, 1)).to(self.device)

    def fit(self, x, y, seed=0, batch=4096):
        torch.manual_seed(seed)
        self.net = self._build(x.shape[1])
        x = torch.from_numpy(x).to(self.device)
        target = torch.from_numpy(y.astype("float32")).to(self.device)
        epochs, steps = int(self.params["epocas"]), max(len(x) // batch, 1)
        opt = torch.optim.AdamW(self.net.parameters(), self.params["lr"], weight_decay=self.params["weight_decay"])
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, self.params["lr"], total_steps=epochs * steps)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.params["peso_positivos"], device=self.device))
        self.net.train()
        for _ in range(epochs):
            order = torch.randperm(len(x), device=x.device)
            for s in range(steps):
                rows = order[s * batch : (s + 1) * batch]
                loss = loss_fn(self.net(x[rows])[:, 0], target[rows])
                opt.zero_grad()
                loss.backward()
                opt.step()
                schedule.step()
        return self

    @torch.inference_mode()
    def predict(self, x):
        self.net.eval()
        parts = [self.net(torch.from_numpy(x[i : i + 65536]).to(self.device)) for i in range(0, len(x), 65536)]
        return torch.sigmoid(torch.cat(parts)[:, 0]).cpu().numpy()

    def save(self, path):
        torch.save({"parametros": self.params, "pesos": self.net.state_dict()}, path)
