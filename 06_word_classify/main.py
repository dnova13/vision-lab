"""6단계: 입모양으로 단어 분류 (데이터 수집 → 학습 → 실시간 예측).

입술 랜드마크 40개 점의 '시간 시퀀스'를 PyTorch GRU 모델에 학습시켜
"안녕 / 네 / 아니오 / (무음)"을 구분한다.

실행 순서:
    # 1) 데이터 수집: 단어마다 20번씩 녹화 (화면 안내를 따라 말하기)
    uv run python 06_word_classify/main.py collect --samples 20

    # 2) 학습: 정확도와 혼동 행렬 출력, 모델 저장
    uv run python 06_word_classify/main.py train

    # 3) 실시간 예측
    uv run python 06_word_classify/main.py predict
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

from common import lip
from common.device import pick_device
from common.mp_utils import landmarks_to_array, model_path, to_mp_image, to_pixels
from common.text import draw_texts
from common.video_source import VideoSource

from lip_dataset import confusion_matrix, fill_missing, load_dataset, preprocess, stratified_split
from lip_model import LipGRU, TrainConfig, build_tensor, predict, train_model

DATA_DIR = Path("data/lip_words")
MODEL_FILE = Path("models/lip_words.pt")
OUTPUT_DIR = Path("data/outputs/06_word_classify")
# 폴더 이름(영어) → 화면 표시(한국어)
LABELS = {"annyeong": "안녕", "ne": "네", "aniyo": "아니오", "silence": "(무음)"}
RECORD_SECONDS = 1.5  # 샘플 하나의 녹화 길이
COUNTDOWN_SECONDS = 1.5  # 녹화 전 준비 시간


# ---------------------------------------------------------------------------
# 공통: 얼굴 랜드마크 → 입술 특징
# ---------------------------------------------------------------------------
def make_landmarker() -> FaceLandmarker:
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("face_landmarker.task")),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
    )
    return FaceLandmarker.create_from_options(options)


def extract(landmarker: FaceLandmarker, frame) -> tuple[np.ndarray | None, np.ndarray | None]:
    """프레임에서 (정규화된 입술 특징 (80,), 그리기용 픽셀 좌표)를 얻는다."""
    result = landmarker.detect_for_video(to_mp_image(frame.image), frame.timestamp_ms)
    if not result.face_landmarks:
        return None, None
    pts = landmarks_to_array(result.face_landmarks[0])
    h, w = frame.image.shape[:2]
    return lip.normalize_lips(pts).reshape(-1), to_pixels(pts, w, h)


def draw_lips(image: np.ndarray, px: np.ndarray | None, color=(0, 200, 255)) -> None:
    if px is not None:
        cv2.polylines(image, [px[lip.LIPS_OUTER]], True, color, 2)
        cv2.polylines(image, [px[lip.LIPS_INNER]], True, color, 1)


# ---------------------------------------------------------------------------
# 1) 데이터 수집
# ---------------------------------------------------------------------------
def collect(args) -> None:
    labels = args.labels or list(LABELS)
    print("[수집] 화면에 나오는 단어를 '빨간 테두리'가 보일 때 말하세요. q: 중단")
    print("       조명·거리·얼굴 각도를 조금씩 바꿔 가며 녹화하면 실전에서 더 잘 맞습니다.")

    with make_landmarker() as landmarker, VideoSource(args.source) as src:
        for label in labels:
            out_dir = args.data / label
            out_dir.mkdir(parents=True, exist_ok=True)
            existing = len(list(out_dir.glob("*.npy")))
            for n in range(args.samples):
                word = LABELS.get(label, label)
                # 준비 시간 (카운트다운)
                t0 = time.monotonic()
                for frame in src:
                    _, px = extract(landmarker, frame)
                    left = COUNTDOWN_SECONDS - (time.monotonic() - t0)
                    if left <= 0:
                        break
                    img = frame.image
                    draw_lips(img, px)
                    img = draw_texts(img, [
                        (f"다음: '{word}'  ({n + 1}/{args.samples})", (10, 10), (255, 255, 255)),
                        (f"준비 {left:.1f}초", (10, 50), (0, 255, 255)),
                    ], size=28)  # fmt: skip
                    cv2.imshow("collect", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return

                # 녹화
                feats: list[np.ndarray | None] = []
                t0 = time.monotonic()
                for frame in src:
                    feat, px = extract(landmarker, frame)
                    feats.append(feat)
                    img = frame.image
                    draw_lips(img, px, (0, 0, 255))
                    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 255), 8)
                    img = draw_texts(img, [(f"말하세요: '{word}'", (10, 10), (0, 0, 255))], size=32)
                    cv2.imshow("collect", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return
                    if time.monotonic() - t0 >= RECORD_SECONDS:
                        break

                seq = fill_missing(feats)
                missing = sum(f is None for f in feats)
                if seq is None or missing > len(feats) * 0.3:
                    print(f"  [{label}] 얼굴 인식 실패가 많아 버림 ({missing}/{len(feats)})")
                    continue
                path = out_dir / f"{label}_{existing + n:03d}.npy"
                np.save(path, seq)
                print(f"  [{label}] 저장 {path.name} ({len(seq)}프레임, 놓침 {missing})")
    cv2.destroyAllWindows()
    print(f"[수집 완료] {args.data}")


# ---------------------------------------------------------------------------
# 2) 학습
# ---------------------------------------------------------------------------
def train(args) -> None:
    ds = load_dataset(args.data)
    names = ds.label_names
    counts = {n: int((ds.labels == i).sum()) for i, n in enumerate(names)}
    print(f"[데이터] 총 {len(ds.labels)}개, 클래스별 {counts}")

    tr, va, te = stratified_split(ds.labels, val_ratio=0.15, test_ratio=0.15, seed=args.seed)
    print(f"[분할] 학습 {len(tr)} / 검증 {len(va)} / 테스트 {len(te)}")

    device = pick_device(args.device)
    cfg = TrainConfig(epochs=args.epochs, seed=args.seed)
    print(f"[학습] 장치={device}, 에폭={cfg.epochs}, 증강 {cfg.augment_copies}배")

    def pick(idx):
        return [ds.sequences[i] for i in idx], ds.labels[idx]

    (xs_tr, y_tr), (xs_va, y_va), (xs_te, y_te) = pick(tr), pick(va), pick(te)
    model, hist = train_model(xs_tr, y_tr, xs_va, y_va, len(names), device, cfg)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if len(te):
        prob = predict(model, build_tensor(xs_te), device)
        pred = prob.argmax(1)
        acc = float((pred == y_te).mean())
        cm = confusion_matrix(y_te, pred, len(names))
        print(f"\n[테스트 정확도] {acc:.2%} ({int((pred == y_te).sum())}/{len(y_te)})")
        print("[혼동 행렬] 행=실제, 열=예측")
        print("           " + "".join(f"{n[:8]:>10}" for n in names))
        for i, n in enumerate(names):
            print(f"  {n[:8]:>8} " + "".join(f"{v:>10}" for v in cm[i]))
        save_plots(hist, cm, names)

    args.model_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "label_names": names,
            "num_features": int(build_tensor(xs_tr[:1]).shape[-1]),
            "hidden": cfg.hidden,
        },
        args.model_file,
    )
    print(f"\n[저장] 모델: {args.model_file}")


def save_plots(hist, cm: np.ndarray, names: list[str]) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist.train_acc, label="train acc")
    ax[0].plot(hist.val_acc, label="val acc")
    ax[0].plot(hist.train_loss, label="train loss", alpha=0.6)
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[0].set_title("learning curve")
    ax[1].imshow(cm, cmap="Blues")
    ax[1].set_xticks(range(len(names)), names, rotation=30)
    ax[1].set_yticks(range(len(names)), names)
    ax[1].set_xlabel("predicted")
    ax[1].set_ylabel("actual")
    for i in range(len(names)):
        for j in range(len(names)):
            ax[1].text(j, i, cm[i, j], ha="center", va="center")
    ax[1].set_title("confusion matrix (test)")
    fig.tight_layout()
    path = OUTPUT_DIR / "training.png"
    fig.savefig(path, dpi=120)
    (OUTPUT_DIR / "confusion_matrix.json").write_text(
        json.dumps({"labels": names, "matrix": cm.tolist()}, ensure_ascii=False)
    )
    print(f"[저장] 학습 곡선·혼동 행렬: {path}")


# ---------------------------------------------------------------------------
# 3) 실시간 예측 (슬라이딩 윈도우)
# ---------------------------------------------------------------------------
def load_model(path: Path, device: str) -> tuple[LipGRU, list[str]]:
    if not path.exists():
        raise SystemExit(f"모델이 없습니다: {path} (먼저 train을 실행하세요)")
    ckpt = torch.load(path, map_location="cpu")
    model = LipGRU(ckpt["num_features"], len(ckpt["label_names"]), ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["label_names"]


def run_predict(args) -> None:
    device = pick_device(args.device)
    model, names = load_model(args.model_file, device)
    window: deque[tuple[float, np.ndarray | None]] = deque()
    recent_top: deque[int] = deque(maxlen=args.stable)
    confirmed = "-"
    probs = np.zeros(len(names))

    with make_landmarker() as landmarker, VideoSource(args.source) as src:
        for frame in src:
            feat, px = extract(landmarker, frame)
            now = frame.timestamp_ms / 1000
            window.append((now, feat))
            # 최근 RECORD_SECONDS 초만 남긴다 (학습 데이터와 같은 길이)
            while window and now - window[0][0] > RECORD_SECONDS:
                window.popleft()

            if frame.index % args.every == 0:
                seq = fill_missing([f for _, f in window])
                if seq is not None and len(seq) >= 5:
                    x = torch.from_numpy(preprocess(seq)[None])
                    probs = predict(model, x, device)[0]
                    top = int(probs.argmax())
                    recent_top.append(top if probs[top] >= args.threshold else -1)
                    # 같은 결과가 여러 번 연속으로 나와야 확정 (오인식 방지)
                    if len(recent_top) == args.stable and len(set(recent_top)) == 1:
                        if recent_top[0] >= 0:
                            confirmed = LABELS.get(names[recent_top[0]], names[recent_top[0]])

            img = frame.image
            draw_lips(img, px)
            texts = [(f"인식: {confirmed}", (10, 10), (0, 255, 255))]
            for i, n in enumerate(names):
                y = 60 + i * 34
                bar = int(probs[i] * 200)
                cv2.rectangle(img, (130, y + 4), (130 + bar, y + 26), (0, 200, 0), -1)
                texts.append((f"{LABELS.get(n, n)} {probs[i]:.2f}", (10, y), (255, 255, 255)))
            img = draw_texts(img, texts, size=24, background=False)
            cv2.imshow("lip word predict (q: quit)", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="입모양 단어 분류")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("collect", help="웹캠으로 학습 데이터 수집")
    p.add_argument("--samples", type=int, default=20, help="단어당 녹화 횟수")
    p.add_argument("--labels", nargs="*", help=f"수집할 라벨 (기본: {list(LABELS)})")
    p.add_argument("--source", default="webcam")
    p.set_defaults(func=collect)

    p = sub.add_parser("train", help="모델 학습")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.set_defaults(func=train)

    p = sub.add_parser("predict", help="실시간 예측")
    p.add_argument("--source", default="webcam")
    p.add_argument("--every", type=int, default=3, help="N프레임마다 예측")
    p.add_argument("--threshold", type=float, default=0.6, help="확정 최소 확률")
    p.add_argument("--stable", type=int, default=3, help="연속 몇 번 같아야 확정할지")
    p.add_argument("--device", default=None)
    p.set_defaults(func=run_predict)

    for p in sub.choices.values():
        p.add_argument("--data", type=Path, default=DATA_DIR, help="데이터 폴더")
        p.add_argument("--model-file", type=Path, default=MODEL_FILE, help="모델 파일")

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
