"""입모양 시퀀스 분류 모델 (PyTorch GRU)과 학습 루프."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from lip_dataset import augment, preprocess


class LipGRU(nn.Module):
    """(N, T, F) 시퀀스 → GRU → 마지막 은닉 상태 → 클래스 점수 (N, C)."""

    def __init__(self, num_features: int, num_classes: int, hidden: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_features)  # 특징 값 크기를 맞춰 학습을 안정시킨다
        self.gru = nn.GRU(num_features, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(self.norm(x))  # h: (방향 2, N, hidden)
        h = torch.cat([h[0], h[1]], dim=1)  # 앞→뒤, 뒤→앞 두 방향의 요약을 합친다
        return self.head(h)


@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 16
    lr: float = 1e-3
    hidden: int = 64
    augment_copies: int = 4  # 학습 샘플마다 증강본을 몇 개 더 만들지
    seed: int = 0


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)


def build_tensor(seqs: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack([preprocess(s) for s in seqs]))


def predict(model: nn.Module, x: torch.Tensor, device: str) -> np.ndarray:
    """확률 (N, C)을 돌려준다."""
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(x.to(device)), dim=1).cpu().numpy()


def train_model(
    train_seqs: list[np.ndarray],
    train_y: np.ndarray,
    val_seqs: list[np.ndarray],
    val_y: np.ndarray,
    num_classes: int,
    device: str,
    cfg: TrainConfig,
    log=print,
) -> tuple[LipGRU, TrainHistory]:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    x_val = build_tensor(val_seqs) if val_seqs else None
    num_features = build_tensor(train_seqs[:1]).shape[-1]
    model = LipGRU(num_features, num_classes, cfg.hidden).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()
    history = TrainHistory()
    best_state, best_val = None, -1.0

    for epoch in range(1, cfg.epochs + 1):
        # 매 에폭 새 증강본을 만들어서 같은 데이터를 외우지 못하게 한다
        seqs = list(train_seqs)
        ys = list(train_y)
        for s, y in zip(train_seqs, train_y, strict=True):
            for _ in range(cfg.augment_copies):
                seqs.append(augment(s, rng))
                ys.append(y)
        x = build_tensor(seqs)
        y = torch.tensor(ys, dtype=torch.long)
        order = torch.randperm(len(x))

        model.train()
        total_loss, correct = 0.0, 0
        for i in range(0, len(x), cfg.batch_size):
            idx = order[i : i + cfg.batch_size]
            xb, yb = x[idx].to(device), y[idx].to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()

        history.train_loss.append(total_loss / len(x))
        history.train_acc.append(correct / len(x))
        val_acc = history.train_acc[-1]
        if x_val is not None:
            val_acc = float((predict(model, x_val, device).argmax(1) == val_y).mean())
        history.val_acc.append(val_acc)

        # 검증 정확도가 가장 좋았던 순간의 가중치를 저장 (과적합 직전 지점)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
            log(
                f"  epoch {epoch:3d} | loss {history.train_loss[-1]:.3f} | "
                f"train acc {history.train_acc[-1]:.2f} | val acc {val_acc:.2f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
