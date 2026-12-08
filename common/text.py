"""OpenCV 화면에 한글을 그리는 도구.

`cv2.putText`는 한글 글꼴을 지원하지 않아 '???'로 나온다.
그래서 프레임을 Pillow 이미지로 바꿔 한글을 그린 뒤 다시 NumPy 배열로 되돌린다.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 운영체제별 한글 글꼴 후보
_FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",  # macOS
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",  # macOS
    "C:/Windows/Fonts/malgun.ttf",  # Windows
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",  # Linux
]

Color = tuple[int, int, int]  # BGR


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_texts(
    image: np.ndarray,
    lines: list[tuple[str, tuple[int, int], Color]],
    size: int = 24,
    background: bool = True,
) -> np.ndarray:
    """여러 줄의 (텍스트, 위치, BGR 색)을 한 번에 그린다.

    Pillow 변환 비용이 있으므로 한 프레임에서 한 번만 호출하는 것이 좋다.
    """
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _font(size)
    for text, (x, y), (b, g, r) in lines:
        if background:
            left, top, right, bottom = draw.textbbox((x, y), text, font=font)
            draw.rectangle((left - 4, top - 4, right + 4, bottom + 4), fill=(0, 0, 0))
        draw.text((x, y), text, font=font, fill=(r, g, b))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_text(
    image: np.ndarray,
    text: str,
    pos: tuple[int, int],
    color: Color = (255, 255, 255),
    size: int = 24,
) -> np.ndarray:
    """한 줄짜리 편의 함수."""
    return draw_texts(image, [(text, pos, color)], size=size)
