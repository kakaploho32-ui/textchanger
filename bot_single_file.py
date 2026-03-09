"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         TELEGRAM БОТ — ЗАМЕНА ТЕКСТА НА ИЗОБРАЖЕНИЯХ                       ║
║                                                                              ║
║  УСТАНОВКА:                                                                  ║
║    pip install python-telegram-bot easyocr Pillow numpy scikit-learn        ║
║                                                                              ║
║  ЗАПУСК:                                                                     ║
║    1. Вставь свой BOT_TOKEN ниже (строка ~30)                               ║
║    2. python bot.py                                                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 1 — ИМПОРТЫ
#  Всё что нужно импортировать (не трогай)
# ════════════════════════════════════════════════════════════════════════

import io
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    filters,
)


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 2 — НАСТРОЙКИ
#  ▼▼▼ СЮДА ВСТАВЛЯЙ СВОЙ ТОКЕН ▼▼▼
# ════════════════════════════════════════════════════════════════════════

BOT_TOKEN = os.getenv("BOT_TOKEN", "8696168158:AAEZKLGfQtJl7cxFaKINpjI4ZhCcYwOFWQ4")
# Если запускаешь локально — вставь токен прямо сюда:
# BOT_TOKEN = "7123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw"

# Telegram user_id администраторов — могут видеть /stats
# Как узнать свой ID: напиши @userinfobot в Telegram
ADMIN_IDS = []  # Пример: ADMIN_IDS = [123456789, 987654321]

# Языки OCR. Добавляй нужные: "de","fr","ja","ko","ch_sim","ar" и т.д.
OCR_LANGUAGES = ["en", "ru"]

# Использовать GPU для OCR? True только если есть NVIDIA + CUDA
OCR_USE_GPU = False

# Минимальная уверенность OCR (0.0 – 1.0). Меньше = больше текста, но шумнее
OCR_MIN_CONFIDENCE = 0.25

# Токен Replicate для AI-inpainting (опционально, можно оставить пустым)
# Получить: https://replicate.com → Account → API tokens
REPLICATE_API_TOKEN = ""

# Максимальный размер загружаемого файла в МБ
MAX_IMAGE_SIZE_MB = 10

# Максимальный размер изображения в пикселях (длинная сторона)
MAX_IMAGE_DIM = 4096

# Файл для хранения статистики
STATS_FILE = "stats.json"

# Уровень логов: "DEBUG", "INFO", "WARNING", "ERROR"
LOG_LEVEL = "INFO"


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 3 — ЛОГИРОВАНИЕ (не трогай)
# ════════════════════════════════════════════════════════════════════════

logging.basicConfig(
    stream=sys.stdout,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
)
logger = logging.getLogger("bot")


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 4 — OCR (РАСПОЗНАВАНИЕ ТЕКСТА)
#  Используется нейросеть EasyOCR — не трогай если не знаешь зачем
# ════════════════════════════════════════════════════════════════════════

_ocr_reader = None  # синглтон, создаётся при первом вызове


def _get_ocr_reader():
    """Загружает модель EasyOCR один раз при первом обращении."""
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        logger.info("⏳ Загрузка EasyOCR (первый раз — скачает ~200 МБ моделей)…")
        _ocr_reader = easyocr.Reader(OCR_LANGUAGES, gpu=OCR_USE_GPU, verbose=False)
        logger.info("✅ EasyOCR готов!")
    return _ocr_reader


@dataclass
class TextBlock:
    """Один найденный текстовый блок с координатами и уверенностью."""
    text: str
    confidence: float
    polygon: list  # [[x0,y0],[x1,y1],[x2,y2],[x3,y3]]

    @property
    def x_min(self): return min(p[0] for p in self.polygon)
    @property
    def x_max(self): return max(p[0] for p in self.polygon)
    @property
    def y_min(self): return min(p[1] for p in self.polygon)
    @property
    def y_max(self): return max(p[1] for p in self.polygon)
    @property
    def width(self): return self.x_max - self.x_min
    @property
    def height(self): return self.y_max - self.y_min
    @property
    def bbox(self): return self.x_min, self.y_min, self.x_max, self.y_max

    def contains(self, query: str) -> bool:
        return query.lower().strip() in self.text.lower()

    def __str__(self):
        return f'"{self.text}" ({self.confidence:.0%})'


def ocr_detect(image: Image.Image) -> list:
    """Распознаёт весь текст на изображении, возвращает список TextBlock."""
    reader = _get_ocr_reader()
    arr = np.array(image.convert("RGB"))
    raw = reader.readtext(arr, detail=1, paragraph=False)
    blocks = []
    for poly_raw, text, conf in raw:
        text = text.strip()
        if text and conf >= OCR_MIN_CONFIDENCE:
            poly = [[int(x), int(y)] for x, y in poly_raw]
            blocks.append(TextBlock(text=text, confidence=conf, polygon=poly))
    logger.debug("OCR: найдено %d блоков", len(blocks))
    return blocks


def ocr_find(blocks: list, query: str) -> list:
    """Фильтрует блоки, содержащие query."""
    return [b for b in blocks if b.contains(query)]


def ocr_summary(blocks: list) -> str:
    """Форматированный список блоков для отправки пользователю."""
    lines = []
    for i, b in enumerate(blocks, 1):
        bar = "█" * int(b.confidence * 10) + "░" * (10 - int(b.confidence * 10))
        lines.append(f"{i:2}. {bar} {b.confidence:.0%}  {b.text}")
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 5 — ОБРАБОТКА ИЗОБРАЖЕНИЙ
#  Логика замены текста — не трогай если не знаешь зачем
# ════════════════════════════════════════════════════════════════════════

# Пары шрифтов: (обычный, жирный) — ищем все доступные
_FONT_PAIRS = [
    # Windows
    ("C:/Windows/Fonts/arial.ttf",    "C:/Windows/Fonts/arialbd.ttf"),
    ("C:/Windows/Fonts/times.ttf",    "C:/Windows/Fonts/timesbd.ttf"),
    ("C:/Windows/Fonts/cour.ttf",     "C:/Windows/Fonts/courbd.ttf"),
    ("C:/Windows/Fonts/verdana.ttf",  "C:/Windows/Fonts/verdanab.ttf"),
    ("C:/Windows/Fonts/tahoma.ttf",   "C:/Windows/Fonts/tahomabd.ttf"),
    ("C:/Windows/Fonts/segoeui.ttf",  "C:/Windows/Fonts/segoeuib.ttf"),
    ("C:/Windows/Fonts/calibri.ttf",  "C:/Windows/Fonts/calibrib.ttf"),
    # Linux
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
     "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
    # macOS
    ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Helvetica.ttc"),
    ("/Library/Fonts/Arial.ttf",            "/Library/Fonts/Arial Bold.ttf"),
    # рядом с ботом
    ("fonts/regular.ttf", "fonts/bold.ttf"),
]

_FONT_REGULAR: str | None = None
_FONT_BOLD:    str | None = None
for _reg, _bold in _FONT_PAIRS:
    if os.path.exists(_reg):
        _FONT_REGULAR = _reg
        _FONT_BOLD = _bold if os.path.exists(_bold) else _reg
        break


def _load_font(size: int, bold: bool = False):
    path = (_FONT_BOLD if bold else _FONT_REGULAR) or _FONT_REGULAR
    if path:
        try:
            return ImageFont.truetype(path, max(6, size))
        except Exception:
            pass
    return ImageFont.load_default()


def _dominant_color(pixels: np.ndarray) -> tuple:
    if len(pixels) == 0:
        return (255, 255, 255)
    try:
        from sklearn.cluster import KMeans
        n = min(3, len(pixels))
        km = KMeans(n_clusters=n, n_init=5, random_state=0).fit(pixels)
        counts = np.bincount(km.labels_)
        c = km.cluster_centers_[counts.argmax()]
        return (int(c[0]), int(c[1]), int(c[2]))
    except Exception:
        m = np.median(pixels, axis=0)
        return (int(m[0]), int(m[1]), int(m[2]))


def _sample_background(image: Image.Image, block: TextBlock, pad: int = 10) -> tuple:
    img = image.convert("RGB")
    w, h = img.size
    x1, y1, x2, y2 = block.bbox
    bands = [
        img.crop((max(0,x1-pad), max(0,y1-pad), min(w,x2+pad), max(0,y1))),
        img.crop((max(0,x1-pad), min(h,y2),     min(w,x2+pad), min(h,y2+pad))),
        img.crop((max(0,x1-pad), max(0,y1),     max(0,x1),     min(h,y2))),
        img.crop((min(w,x2),     max(0,y1),     min(w,x2+pad), min(h,y2))),
    ]
    pixels = []
    for band in bands:
        if band.width > 0 and band.height > 0:
            pixels.extend(band.getdata())
    return _dominant_color(np.array(pixels, dtype=np.float32)) if pixels else (255, 255, 255)


def _sample_text_color(image: Image.Image, block: TextBlock) -> tuple:
    img = image.convert("RGB")
    w, h = img.size
    x1, y1, x2, y2 = block.bbox
    cx1, cy1 = max(0, x1+2), max(0, y1+2)
    cx2, cy2 = min(w, x2-2), min(h, y2-2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    region = img.crop((cx1, cy1, cx2, cy2))
    pixels = np.array(list(region.getdata()), dtype=np.float32)
    if len(pixels) < 4:
        return None
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=2, n_init=5, random_state=0).fit(pixels)
        counts = np.bincount(km.labels_)
        text_idx = counts.argmin()
        c = km.cluster_centers_[text_idx]
        return (int(c[0]), int(c[1]), int(c[2]))
    except Exception:
        return None


def _is_bold(image: Image.Image, block: TextBlock) -> bool:
    img = image.convert("L")
    w, h = img.size
    x1, y1, x2, y2 = block.bbox
    region = np.array(img.crop((max(0,x1), max(0,y1), min(w,x2), min(h,y2))))
    if region.size == 0:
        return False
    bg_color = _sample_background(image, block)
    bg_lum = int(0.299*bg_color[0] + 0.587*bg_color[1] + 0.114*bg_color[2])
    if bg_lum > 128:
        text_pixels = np.sum(region < bg_lum - 40)
    else:
        text_pixels = np.sum(region > bg_lum + 40)
    return (text_pixels / region.size) > 0.30


def _exact_font_size(text: str, target_h: int, bold: bool) -> tuple:
    lo, hi = 4, target_h * 2
    best_font = _load_font(target_h, bold)
    best_diff = 9999
    best_tw = best_th = 0
    for _ in range(20):
        mid = (lo + hi) // 2
        font = _load_font(mid, bold)
        bb = font.getbbox(text)
        tw, th = bb[2]-bb[0], bb[3]-bb[1]
        diff = abs(th - target_h)
        if diff < best_diff:
            best_diff = diff
            best_font = font
            best_tw, best_th = tw, th
        if th < target_h:
            lo = mid + 1
        elif th > target_h:
            hi = mid - 1
        else:
            break
    return best_font, best_tw, best_th


def _restore_background(
    result: Image.Image,
    image: Image.Image,
    rx1: int, ry1: int, rx2: int, ry2: int,
) -> None:
    """
    2D-инпейнтинг фона: билинейная интерполяция из всех 4 сторон (top/bot/left/right).
    Каждый пиксель = взвешенная сумма 4 краёв, веса = обратное расстояние до края.
    Это точно воспроизводит градиенты, блики и текстуры фона без артефактов.
    """
    iw, ih = image.size
    box_w = rx2 - rx1
    box_h = ry2 - ry1
    if box_w <= 0 or box_h <= 0:
        return

    img_rgb = image.convert("RGB")

    # Толщина полосы сэмплирования с каждой стороны
    sw = max(4, min(box_w // 4, 20))  # горизонт
    sh = max(4, min(box_h // 4, 20))  # вертикаль

    # ── Четыре граничных полосы ────────────────────────────────────
    def get_strip(x1, y1, x2, y2) -> np.ndarray | None:
        """Медиана пикселей вдоль полосы → усреднённый 1D профиль."""
        if x2 <= x1 or y2 <= y1:
            return None
        crop = img_rgb.crop((max(0,x1), max(0,y1), min(iw,x2), min(ih,y2)))
        if crop.width == 0 or crop.height == 0:
            return None
        return np.array(crop, dtype=np.float32)

    # Верхняя полоса  → профиль по горизонтали (W, 3)
    arr_top_raw = get_strip(rx1, ry1 - sh, rx2, ry1)
    row_top = np.median(arr_top_raw, axis=0) if arr_top_raw is not None else None

    # Нижняя полоса  → профиль по горизонтали (W, 3)
    arr_bot_raw = get_strip(rx1, ry2, rx2, ry2 + sh)
    row_bot = np.median(arr_bot_raw, axis=0) if arr_bot_raw is not None else None

    # Левая полоса   → профиль по вертикали (H, 3)
    arr_lft_raw = get_strip(rx1 - sw, ry1, rx1, ry2)
    col_lft = np.median(arr_lft_raw, axis=1) if arr_lft_raw is not None else None

    # Правая полоса  → профиль по вертикали (H, 3)
    arr_rgt_raw = get_strip(rx2, ry1, rx2 + sw, ry2)
    col_rgt = np.median(arr_rgt_raw, axis=1) if arr_rgt_raw is not None else None

    # ── Собираем 4 слоя и взвешиваем по расстоянию ───────────────
    patch = np.zeros((box_h, box_w, 3), dtype=np.float32)
    weight = np.zeros((box_h, box_w, 1), dtype=np.float32)

    # Нормированные координаты внутри bbox
    ys = np.linspace(0.0, 1.0, box_h)   # (H,)
    xs = np.linspace(0.0, 1.0, box_w)   # (W,)

    def add_layer(profile: np.ndarray, axis: str, pos: float):
        """
        axis='x' → profile форма (W, 3), размазываем по высоте
        axis='y' → profile форма (H, 3), размазываем по ширине
        pos: 0.0 = верх/лево, 1.0 = низ/право
        """
        nonlocal patch, weight
        if axis == 'x':
            # расстояние каждой строки до этой горизонтальной полосы
            dist = np.abs(ys - pos)[:, None, None] * box_h + 1.0  # (H,1,1)
            w = 1.0 / dist
            layer = np.broadcast_to(profile[None, :, :], (box_h, box_w, 3))
        else:
            dist = np.abs(xs - pos)[None, :, None] * box_w + 1.0  # (1,W,1)
            w = 1.0 / dist
            layer = np.broadcast_to(profile[:, None, :], (box_h, box_w, 3))
        patch  += layer * w
        weight += w

    if row_top is not None:
        add_layer(row_top, 'x', 0.0)
    if row_bot is not None:
        add_layer(row_bot, 'x', 1.0)
    if col_lft is not None:
        add_layer(col_lft, 'y', 0.0)
    if col_rgt is not None:
        add_layer(col_rgt, 'y', 1.0)

    if weight.max() > 0:
        patch = (patch / np.maximum(weight, 1e-6)).clip(0, 255).astype(np.uint8)
        result.paste(Image.fromarray(patch, "RGB"), (rx1, ry1))
    else:
        # Крайний fallback
        pad = max(8, box_h)
        surround = img_rgb.crop((
            max(0, rx1-pad), max(0, ry1-pad),
            min(iw, rx2+pad), min(ih, ry2+pad),
        ))
        arr = np.array(surround, dtype=np.float32).reshape(-1, 3)
        med = tuple(int(v) for v in np.median(arr, axis=0))
        ImageDraw.Draw(result).rectangle([rx1, ry1, rx2, ry2], fill=med)


def img_replace_text(image: Image.Image, block: TextBlock, new_text: str) -> Image.Image:
    result = image.copy().convert("RGB")
    iw, ih = image.size

    x1, y1, x2, y2 = block.bbox
    rx1, ry1 = max(0, x1-2), max(0, y1-2)
    rx2, ry2 = min(iw, x2+2), min(ih, y2+2)
    box_w, box_h = rx2 - rx1, ry2 - ry1
    if box_w <= 0 or box_h <= 0:
        return result

    # 1. Восстанавливаем фон из реальных пикселей (без шакалинга)
    _restore_background(result, image, rx1, ry1, rx2, ry2)

    # 2. Цвет и жирность текста
    tc   = _sample_text_color(image, block)
    bg   = _sample_background(image, block)
    if tc is None:
        lum = 0.299*bg[0] + 0.587*bg[1] + 0.114*bg[2]
        tc  = (15, 15, 15) if lum > 128 else (240, 240, 240)
    bold = False  # всегда тонкий (regular) шрифт

    # 3. Точный подбор размера шрифта
    target_h = max(6, int(box_h * 0.82))
    font, tw, th = _exact_font_size(new_text, target_h, bold)
    if tw > box_w:
        font, tw, th = _exact_font_size(new_text, int(target_h * box_w / max(tw, 1)), bold)

    # 4. Рисуем текст по центру bbox
    draw = ImageDraw.Draw(result)
    cx = rx1 + (box_w - tw) // 2
    cy = ry1 + (box_h - th) // 2
    draw.text((cx, cy), new_text, fill=tc, font=font)

    return result


def img_replace_all(image: Image.Image, blocks: list, new_text: str) -> Image.Image:
    """Применяет замену ко всем блокам из списка последовательно."""
    result = image
    for b in blocks:
        result = img_replace_text(result, b, new_text)
    return result


def img_debug_overlay(image: Image.Image, blocks: list) -> Image.Image:
    """Рисует зелёные bounding-box вокруг всех найденных блоков."""
    result = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", result.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for b in blocks:
        x1, y1, x2, y2 = b.bbox
        draw.rectangle([x1, y1, x2, y2], outline=(50, 220, 50, 200), width=2)
        font = _load_font(max(10, b.height // 3))
        draw.text((x1, max(0, y1-b.height//2-2)), f"{b.confidence:.0%}",
                  fill=(255, 220, 0, 230), font=font)
    return Image.alpha_composite(result, overlay).convert("RGB")


def img_resize(image: Image.Image, max_dim: int = 4096) -> Image.Image:
    """Уменьшает изображение если нужно."""
    w, h = image.size
    if max(w, h) <= max_dim:
        return image
    r = max_dim / max(w, h)
    return image.resize((int(w*r), int(h*r)), Image.LANCZOS)


def img_to_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


async def img_ai_inpaint(image: Image.Image, blocks: list, new_text: str) -> Image.Image:
    """
    Удаляет текст с помощью Stable Diffusion inpainting (через Replicate).
    Требует: pip install replicate httpx  +  REPLICATE_API_TOKEN
    """
    import base64
    import httpx
    import replicate

    os.environ["REPLICATE_API_TOKEN"] = REPLICATE_API_TOKEN

    def to_b64(img):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    # Создаём маску: белый = область текста
    mask = Image.new("L", image.size, 0)
    d = ImageDraw.Draw(mask)
    for b in blocks:
        x1, y1, x2, y2 = b.bbox
        d.rectangle([max(0, x1-8), max(0, y1-8),
                     min(image.width, x2+8), min(image.height, y2+8)], fill=255)

    output = replicate.run(
        "stability-ai/stable-diffusion-inpainting:95b7223104132402a9ae91cc677285bc5eb997834bd2349fa486f53910fd68b3",
        input={
            "image": to_b64(image.convert("RGB")),
            "mask": to_b64(mask),
            "prompt": "seamless background, no text, clean surface",
            "negative_prompt": "text, letters, watermark, blurry",
            "num_inference_steps": 25,
        },
    )

    url = output[0] if isinstance(output, list) else output
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.get(url)
    inpainted = Image.open(io.BytesIO(resp.content)).convert("RGB")

    return img_replace_all(inpainted, blocks, new_text)


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 6 — СТАТИСТИКА
#  Сохраняет данные в файл stats.json — не трогай
# ════════════════════════════════════════════════════════════════════════

_stats_lock = Lock()


def _stats_load() -> dict:
    if os.path.exists(STATS_FILE):
        try:
            with open(STATS_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "total_users": 0, "total_images": 0, "total_replacements": 0,
        "users": {},
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


def _stats_save(data: dict):
    try:
        with open(STATS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("Не удалось сохранить статистику: %s", e)


def stats_record(user_id: int, username: str | None,
                 add_image: bool = False, add_replacement: bool = False):
    with _stats_lock:
        data = _stats_load()
        uid = str(user_id)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if uid not in data["users"]:
            data["total_users"] += 1
            data["users"][uid] = {"username": username or "?", "first_seen": now,
                                  "images": 0, "replacements": 0}
        data["users"][uid]["last_seen"] = now
        if username:
            data["users"][uid]["username"] = username
        if add_image:
            data["total_images"] += 1
            data["users"][uid]["images"] += 1
        if add_replacement:
            data["total_replacements"] += 1
            data["users"][uid]["replacements"] += 1
        _stats_save(data)


def stats_summary() -> str:
    data = _stats_load()
    top = sorted(data["users"].items(),
                 key=lambda x: x[1].get("replacements", 0), reverse=True)[:5]
    top_str = "\n".join(
        f"  {i+1}. @{u['username']} — {u['replacements']} замен"
        for i, (_, u) in enumerate(top)
    ) or "  (пусто)"
    return (
        f"📊 *Статистика бота*\n\n"
        f"👤 Пользователей: {data['total_users']}\n"
        f"🖼 Изображений:   {data['total_images']}\n"
        f"✏️  Замен текста:  {data['total_replacements']}\n"
        f"🕒 Работает с:    {data['started_at']}\n\n"
        f"🏆 *Топ-5 пользователей:*\n{top_str}"
    )


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 7 — СОСТОЯНИЯ ДИАЛОГА И КОНСТАНТЫ
#  Ключи сессии и callback-данные кнопок — не трогай
# ════════════════════════════════════════════════════════════════════════

# Шаги ConversationHandler
ST_WAIT_IMAGE, ST_WAIT_OLD_TEXT, ST_WAIT_NEW_TEXT = range(3)

# Ключи в context.user_data (данные сессии одного пользователя)
K_IMAGE       = "image"        # PIL.Image текущего изображения
K_BLOCKS      = "blocks"       # список TextBlock
K_OLD_TEXT    = "old_text"     # что заменяем
K_MATCHED     = "matched"      # совпавшие блоки
K_NEW_TEXT    = "new_text"     # на что заменяем
K_REPLACE_N   = "replace_n"   # счётчик замен

# Данные inline-кнопок
CB_REPLACE_MORE = "more"
CB_DEBUG        = "debug"
CB_DONE         = "done"
CB_AI           = "ai"


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 8 — ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ БОТА
# ════════════════════════════════════════════════════════════════════════

def _kb_after_replace() -> InlineKeyboardMarkup:
    """Клавиатура после успешной замены."""
    rows = [
        [InlineKeyboardButton("✏️ Заменить ещё текст", callback_data=CB_REPLACE_MORE)],
        [
            InlineKeyboardButton("🔍 Показать OCR-разметку", callback_data=CB_DEBUG),
            InlineKeyboardButton("✅ Готово", callback_data=CB_DONE),
        ],
    ]
    if REPLICATE_API_TOKEN:
        rows.insert(1, [InlineKeyboardButton("🤖 AI-режим (SD Inpainting)", callback_data=CB_AI)])
    return InlineKeyboardMarkup(rows)


async def _send_photo(update: Update, image: Image.Image,
                      caption: str = "", reply_markup=None):
    """Отправляет изображение в чат."""
    buf = io.BytesIO(img_to_bytes(image))
    buf.name = "result.png"
    send = (
        update.callback_query.message.reply_photo
        if update.callback_query
        else update.message.reply_photo
    )
    await send(photo=buf, caption=caption,
               parse_mode=ParseMode.MARKDOWN, reply_markup=reply_markup)


async def _typing(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = (update.callback_query.message.chat_id
           if update.callback_query else update.message.chat_id)
    await context.bot.send_chat_action(chat_id=cid, action=ChatAction.UPLOAD_PHOTO)


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 9 — ОБРАБОТЧИКИ КОМАНД
#  /start, /help, /stats, /cancel
# ════════════════════════════════════════════════════════════════════════

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    user = update.effective_user
    stats_record(user.id, user.username)
    context.user_data.clear()
    ai_line = "• Stable Diffusion — AI удаление фона ✨\n" if REPLICATE_API_TOKEN else ""
    await update.message.reply_text(
        f"👋 Привет, {user.first_name}!\n\n"
        "Я умею *заменять текст прямо на фотографиях*.\n\n"
        "📌 *Как пользоваться:*\n"
        "1️⃣ Отправь изображение\n"
        "2️⃣ Напиши текст, который хочешь заменить\n"
        "3️⃣ Напиши новый текст — готово!\n\n"
        "🧠 *Технологии:*\n"
        "• EasyOCR — нейросеть распознавания текста\n"
        "• Pillow — обработка и редактирование изображений\n"
        f"{ai_line}\n"
        f"🌐 Языки OCR: `{', '.join(OCR_LANGUAGES)}`\n\n"
        "/help — справка  |  /cancel — отмена",
        parse_mode=ParseMode.MARKDOWN,
    )
    return ST_WAIT_IMAGE


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📖 *Справка*\n\n"
        "*Сценарий:*\n"
        "Фото → что заменить → на что → получаешь результат\n\n"
        "*Советы:*\n"
        "• Чёткие фото с контрастным текстом\n"
        "• Текст не должен быть сильно наклонён\n"
        "• Чем крупнее шрифт на фото — тем лучше результат\n\n"
        "*Кнопки после замены:*\n"
        "✏️ Ещё замена — заменить другой текст\n"
        "🔍 OCR-разметка — посмотреть что распознано\n"
        "✅ Готово — завершить\n\n"
        "*Команды:*\n"
        "/start — начать заново\n"
        "/cancel — отменить\n"
        "/stats — статистика (только для админов)",
        parse_mode=ParseMode.MARKDOWN,
    )


async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if ADMIN_IDS and update.effective_user.id not in ADMIN_IDS:
        await update.message.reply_text("⛔️ Нет доступа.")
        return
    await update.message.reply_text(stats_summary(), parse_mode=ParseMode.MARKDOWN)


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data.clear()
    await update.message.reply_text(
        "❌ Сессия отменена.\nОтправь /start или новое изображение чтобы начать заново."
    )
    return ConversationHandler.END


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 10 — ШАГ 1: ПРИЁМ ИЗОБРАЖЕНИЯ
# ════════════════════════════════════════════════════════════════════════

async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    user = update.effective_user
    stats_record(user.id, user.username)

    # Определяем откуда берём файл
    if update.message.photo:
        file_obj = await update.message.photo[-1].get_file()
        file_size = update.message.photo[-1].file_size or 0
    elif update.message.document:
        doc = update.message.document
        if not doc.mime_type or not doc.mime_type.startswith("image/"):
            await update.message.reply_text(
                "⚠️ Отправь *изображение* (jpg, png, webp и т.д.)",
                parse_mode=ParseMode.MARKDOWN,
            )
            return ST_WAIT_IMAGE
        file_obj = await doc.get_file()
        file_size = doc.file_size or 0
    else:
        await update.message.reply_text("📸 Отправь изображение или напиши /start")
        return ST_WAIT_IMAGE

    # Проверка размера файла
    if file_size > MAX_IMAGE_SIZE_MB * 1024 * 1024:
        await update.message.reply_text(
            f"⚠️ Файл слишком большой (>{MAX_IMAGE_SIZE_MB} МБ). Сожми изображение."
        )
        return ST_WAIT_IMAGE

    status = await update.message.reply_text("🔍 Распознаю текст на изображении…")
    await _typing(update, context)

    # Загружаем изображение
    try:
        buf = io.BytesIO()
        await file_obj.download_to_memory(buf)
        buf.seek(0)
        image = Image.open(buf).convert("RGB")
    except Exception as e:
        logger.warning("Ошибка чтения изображения: %s", e)
        await status.edit_text("❌ Не удалось открыть изображение. Попробуй другой файл.")
        return ST_WAIT_IMAGE

    image = img_resize(image, MAX_IMAGE_DIM)
    blocks = ocr_detect(image)
    stats_record(user.id, user.username, add_image=True)

    if not blocks:
        await status.edit_text(
            "😕 *Текст не обнаружен.*\n\n"
            "Советы:\n"
            "• Нужно чёткое изображение с контрастным текстом\n"
            "• Попробуй более крупное изображение\n"
            "• Убедись что текст не слишком наклонён",
            parse_mode=ParseMode.MARKDOWN,
        )
        return ST_WAIT_IMAGE

    # Сохраняем в сессии
    context.user_data[K_IMAGE]     = image
    context.user_data[K_BLOCKS]    = blocks
    context.user_data[K_REPLACE_N] = 0

    await status.edit_text(
        f"✅ Найдено *{len(blocks)}* текстовых элементов:\n\n"
        f"```\n{ocr_summary(blocks)}\n```\n\n"
        "✏️ Напиши текст, который хочешь *заменить* (или его часть):",
        parse_mode=ParseMode.MARKDOWN,
    )
    return ST_WAIT_OLD_TEXT


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 11 — ШАГ 2: ПРИЁМ ТЕКСТА ДЛЯ ЗАМЕНЫ (старый текст)
# ════════════════════════════════════════════════════════════════════════

async def handle_old_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.message.text.strip()
    blocks = context.user_data.get(K_BLOCKS, [])
    matched = ocr_find(blocks, query)

    if not matched:
        candidates = "\n".join(f"  • {b.text}" for b in blocks[:8])
        await update.message.reply_text(
            f'⚠️ «{query}» не найден на изображении.\n\n'
            f"Распознанные тексты:\n{candidates}\n\n"
            "Попробуй скопировать нужный текст из списка выше.",
        )
        return ST_WAIT_OLD_TEXT

    context.user_data[K_OLD_TEXT] = query
    context.user_data[K_MATCHED]  = matched

    found_info = (
        f"Все {len(matched)} совпадения будут заменены."
        if len(matched) > 1 else
        f'Найдено: «{matched[0].text}»'
    )
    await update.message.reply_text(
        f"✅ {found_info}\n\n✏️ Введи *новый текст*:",
        parse_mode=ParseMode.MARKDOWN,
    )
    return ST_WAIT_NEW_TEXT


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 12 — ШАГ 3: ПРИЁМ НОВОГО ТЕКСТА И ЗАМЕНА
# ════════════════════════════════════════════════════════════════════════

async def _do_replace(update: Update, context: ContextTypes.DEFAULT_TYPE,
                      new_text: str, use_ai: bool = False) -> int:
    """Общая функция замены текста."""
    old_text = context.user_data[K_OLD_TEXT]
    image    = context.user_data[K_IMAGE]
    matched  = context.user_data[K_MATCHED]

    await _typing(update, context)
    reply = (update.callback_query.message.reply_text
             if update.callback_query else update.message.reply_text)
    status = await reply("⚙️ Обрабатываю изображение…")

    try:
        if use_ai and REPLICATE_API_TOKEN:
            result = await img_ai_inpaint(image, matched, new_text)
        else:
            result = img_replace_all(image, matched, new_text)
    except Exception as e:
        logger.exception("Ошибка замены: %s", e)
        await status.edit_text(
            f"❌ Ошибка: {e}\n\nПопробуй снова или /cancel"
        )
        return ST_WAIT_OLD_TEXT

    await status.delete()

    # Обновляем изображение в сессии
    context.user_data[K_IMAGE]   = result
    context.user_data[K_NEW_TEXT] = new_text
    n = context.user_data.get(K_REPLACE_N, 0) + 1
    context.user_data[K_REPLACE_N] = n
    stats_record(update.effective_user.id, update.effective_user.username,
                 add_replacement=True)

    mode = "🤖 AI inpainting" if use_ai else "🖊 Стандартный режим"
    await _send_photo(
        update, result,
        caption=f'✅ Замена #{n}: «{old_text}» → «{new_text}»\n{mode}',
        reply_markup=_kb_after_replace(),
    )
    return ST_WAIT_OLD_TEXT


async def handle_new_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    new_text = update.message.text.strip()
    context.user_data[K_NEW_TEXT] = new_text
    return await _do_replace(update, context, new_text, use_ai=False)


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 13 — INLINE-КНОПКИ
# ════════════════════════════════════════════════════════════════════════

async def cb_replace_more(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """Кнопка «Заменить ещё текст»."""
    await update.callback_query.answer()
    blocks  = context.user_data.get(K_BLOCKS, [])
    n       = context.user_data.get(K_REPLACE_N, 0)
    summary = ocr_summary(blocks)
    await update.callback_query.message.reply_text(
        f"Выполнено замен: *{n}*\n\n"
        f"Все найденные тексты:\n```\n{summary}\n```\n\n"
        "✏️ Напиши текст для замены:",
        parse_mode=ParseMode.MARKDOWN,
    )
    return ST_WAIT_OLD_TEXT


async def cb_debug(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """Кнопка «Показать OCR-разметку»."""
    await update.callback_query.answer("Рисую разметку…")
    image  = context.user_data.get(K_IMAGE)
    blocks = context.user_data.get(K_BLOCKS, [])
    if not image:
        await update.callback_query.message.reply_text("Нет активного изображения.")
        return ST_WAIT_OLD_TEXT
    debug = img_debug_overlay(image, blocks)
    await _send_photo(
        update, debug,
        caption="🔍 *OCR-разметка*\nЗелёные рамки — найденные тексты, цифры — уверенность",
    )
    return ST_WAIT_OLD_TEXT


async def cb_ai(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """Кнопка «AI-режим»: применяет SD inpainting с последним new_text."""
    await update.callback_query.answer("🤖 AI режим…")
    new_text = context.user_data.get(K_NEW_TEXT)
    if not new_text:
        await update.callback_query.message.reply_text("✏️ Сначала введи новый текст:")
        return ST_WAIT_NEW_TEXT
    return await _do_replace(update, context, new_text, use_ai=True)


async def cb_done(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """Кнопка «Готово»."""
    await update.callback_query.answer()
    n = context.user_data.get(K_REPLACE_N, 0)
    await update.callback_query.message.reply_text(
        f"👍 Готово! Выполнено замен: *{n}*\n\nОтправь новое фото или /start.",
        parse_mode=ParseMode.MARKDOWN,
    )
    context.user_data.clear()
    return ConversationHandler.END


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 14 — ОБРАБОТЧИК ОШИБОК И НЕИЗВЕСТНЫХ СООБЩЕНИЙ
# ════════════════════════════════════════════════════════════════════════

async def handle_unknown(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤔 Не понял. Отправь изображение или /start для начала."
    )


async def handle_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    logger.error("Ошибка: %s", context.error, exc_info=True)
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text(
            "😔 Внутренняя ошибка. Попробуй /cancel и начни заново."
        )


# ════════════════════════════════════════════════════════════════════════
#  РАЗДЕЛ 15 — СБОРКА И ЗАПУСК БОТА
#  Не трогай — здесь регистрируются все обработчики
# ════════════════════════════════════════════════════════════════════════

def main():
    # Проверка токена
    if not BOT_TOKEN:
        print("\n" + "="*60)
        print("  ОШИБКА: BOT_TOKEN не установлен!")
        print("  Открой этот файл и замени:")
        print('  BOT_TOKEN = "ВСТАВЬ_ТОКЕН_ОТ_BOTFATHER_СЮДА"')
        print("  на токен от @BotFather в Telegram")
        print("="*60 + "\n")
        sys.exit(1)

    app = Application.builder().token(BOT_TOKEN).build()

    # ConversationHandler — основной диалог
    conv = ConversationHandler(
        entry_points=[
            CommandHandler("start", cmd_start),
            MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_image),
        ],
        states={
            ST_WAIT_IMAGE: [
                MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_image),
            ],
            ST_WAIT_OLD_TEXT: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, handle_old_text),
                CallbackQueryHandler(cb_replace_more, pattern=CB_REPLACE_MORE),
                CallbackQueryHandler(cb_debug,        pattern=CB_DEBUG),
                CallbackQueryHandler(cb_done,         pattern=CB_DONE),
                # Если прислал новое фото — начинаем с ним
                MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_image),
            ],
            ST_WAIT_NEW_TEXT: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, handle_new_text),
                CallbackQueryHandler(cb_ai, pattern=CB_AI),
            ],
        },
        fallbacks=[
            CommandHandler("cancel", cmd_cancel),
            CommandHandler("start",  cmd_start),
        ],
        per_user=True,
        per_chat=False,
        allow_reentry=True,
    )

    app.add_handler(conv)
    app.add_handler(CommandHandler("help",  cmd_help))
    app.add_handler(CommandHandler("stats", cmd_stats))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_unknown))
    app.add_error_handler(handle_error)

    logger.info("=" * 50)
    logger.info("  БОТ ЗАПУЩЕН! Нажми Ctrl+C для остановки.")
    logger.info("=" * 50)

    app.run_polling(drop_pending_updates=True, allowed_updates=Update.ALL_TYPES)


# ════════════════════════════════════════════════════════════════════════
#  ТОЧКА ВХОДА
# ════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
