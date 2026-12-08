# 1단계: 영상을 프레임으로 쪼개기

이론: [doc/01_frame_split.md](../doc/01_frame_split.md)

## 실행

웹캠으로 3초 녹화한 뒤 쪼개기:

```bash
uv run python 01_frame_split/main.py --record 3
```

가지고 있는 영상 파일 쪼개기:

```bash
uv run python 01_frame_split/main.py --source data/videos/sample.mp4
```

5장마다 1장만 저장 (프레임 샘플링):

```bash
uv run python 01_frame_split/main.py --source data/videos/sample.mp4 --every 5
```

결과 이미지는 `data/frames/<영상이름>/`에 저장됩니다.

## 확인 포인트

- 3초 × 30fps 영상에서 약 90장이 나오는가?
- 출력된 `(T, H, W, C)` 모양이 이론 문서의 4차원 배열과 같은가?
- "압축 안 했을 때 크기"와 "영상 파일 크기"는 몇 배 차이 나는가?
- 연속 프레임 평균 차이 값이 얼마나 작은가? (이웃 프레임은 거의 같다)
- `--every 5`로 바꾸면 저장 장수가 1/5로 줄어드는가?

## 참고

- macOS에서 웹캠이 열리지 않으면 **시스템 설정 → 개인정보 보호 및 보안 → 카메라**에서 터미널 앱 권한을 켜 주세요.
