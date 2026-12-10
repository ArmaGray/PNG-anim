import asyncio
import base64
import gzip
import io
import json
import logging
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Tuple

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from PIL import Image, ImageDraw, ImageFont

BOT_TOKEN = os.getenv("BOT_TOKEN", "YOUR_BOT_TOKEN_HERE")
PORT = int(os.getenv("PORT", "8080"))

ALLOWED_USERS = set()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("png_anim_bot")


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, format, *args):
        return


def start_health_server():
    try:
        server = HTTPServer(("0.0.0.0", PORT), HealthHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        logger.info("Health server started on port %s", PORT)
    except Exception as exc:
        logger.warning("Health server failed to start: %s", exc)


class BotStates(StatesGroup):
    waiting_text = State()


USER_DATA: Dict[int, Dict[str, Any]] = {}
USER_LOCKS: Dict[int, asyncio.Lock] = {}
LAST_GEN_TS: Dict[int, float] = {}


def get_user_lock(user_id: int) -> asyncio.Lock:
    if user_id not in USER_LOCKS:
        USER_LOCKS[user_id] = asyncio.Lock()
    return USER_LOCKS[user_id]


def get_default_settings() -> Dict[str, Any]:
    return {
        "image_bytes": None,
        "effect": "rot_cw",
        "page": 1,
        "speed": "norm",
        "amp": "med",
        "render": "smooth",
        "custom_text": "",
    }


def get_user_state(user_id: int) -> Dict[str, Any]:
    if user_id not in USER_DATA:
        USER_DATA[user_id] = get_default_settings()
    return USER_DATA[user_id]


# 70 плавных анимаций (7 страниц по 10 эффектов)
EFFECTS: List[Tuple[str, str]] = [
    # Страница 1: Базовые и вращение
    ("rot_cw", "🔄 Вращение ↻"),
    ("rot_ccw", "🔃 Вращение ↺"),
    ("spin_stop", "🎡 Юла"),
    ("pendulum", "🔔 Маятник"),
    ("swing", "🎪 Качели"),
    ("jump", "🦘 Прыжок"),
    ("float", "☁️ Парение"),
    ("pulse", "💓 Пульс"),
    ("jelly", "🍮 Желе"),
    ("shake", "🫨 Тряска"),
    # Страница 2: Прыжки и падения
    ("bounce_high", "🏀 Высокий отскок"),
    ("bounce_double", "🐇 Двойной прыжок"),
    ("hop_left", "⬅️ Прыжок влево"),
    ("hop_right", "➡️ Прыжок вправо"),
    ("drop_in", "⬇️ Падение сверху"),
    ("pop_up", "⬆️ Выпрыгивание"),
    ("trampoline", "🤸 Батут"),
    ("pogo", "📍 Пого-стик"),
    ("step_march", "🚶 Марш"),
    ("skip_joy", "🎶 Подскок"),
    # Страница 3: Вращения и наклоны
    ("spin_fast2", "🌀 Двойной оборот"),
    ("spin_wobble", "💫 Пьяный волчок"),
    ("tilt_left", "↖️ Наклон влево"),
    ("tilt_right", "↗️ Наклон вправо"),
    ("nod_yes", "🙂 Кивок «Да»"),
    ("shake_no", "🙅 Мотание «Нет»"),
    ("metronome", "⏱️ Метроном"),
    ("rock_boat", "⛵ На волнах"),
    ("flip_360", "🔄 Кувырок"),
    ("sway_tree", "🌴 На ветру"),
    # Страница 4: Деформации (Желе / Резина)
    ("squash_h", "↔️ Растяжка шире"),
    ("stretch_v", "↕️ Вытяжка выше"),
    ("rubber_band", "🧶 Резинка"),
    ("wobble_soft", "🫧 Мягкий холодец"),
    ("breathe", "🌬️ Дыхание"),
    ("heartbeat", "❤️ Сердцебиение"),
    ("inflate", "🎈 Надувание"),
    ("deflate", "💨 Сдувание"),
    ("slime", "🟢 Слайм"),
    ("spring_coil", "🌀 Пружина"),
    # Страница 5: Тряска и вибрация
    ("vibrate", "📳 Вибрация"),
    ("shiver", "🥶 Озноб"),
    ("earthquake", "🌋 Землетрясение"),
    ("buzz", "🐝 Жужжание"),
    ("panic", "😱 Паника"),
    ("glitch_pos", "⚡ Сдвиг-рывок"),
    ("drum_beat", "🥁 Барабан"),
    ("tick_tock", "🕰️ Тик-так"),
    ("nervous", "😬 Нервный тик"),
    ("impact", "💥 Удар"),
    # Страница 6: Траектории и орбиты
    ("orbit_cw", "🪐 Орбита ↻"),
    ("orbit_ccw", "🌑 Орбита ↺"),
    ("figure8", "♾️ Восьмёрка"),
    ("wave_sine", "🌊 Синусоида"),
    ("zigzag", "⚡ Зигзаг"),
    ("spiral_in", "🐚 Спираль"),
    ("pendulum_wide", "🏗️ Широкий маятник"),
    ("hover_ufo", "🛸 НЛО"),
    ("drift", "🍃 Дрейф"),
    ("swirl", "🌪️ Вихрь"),
    # Страница 7: Эффекты появления и акцента
    ("zoom_in_out", "🔍 Зум туда-сюда"),
    ("flash_pop", "✨ Вспышка-поп"),
    ("fade_pulse", "👻 Призрак"),
    ("blink", "👁️ Мигание"),
    ("spotlight", "🔦 Прожектор"),
    ("tada", "🎉 Та-дам!"),
    ("attention", "📢 Внимание!"),
    ("dance_disco", "🕺 Диско"),
    ("party_bounce", "🥳 Вечеринка"),
    ("zen_float", "🧘 Дзен"),
]

PER_PAGE = 10
TOTAL_PAGES = (len(EFFECTS) + PER_PAGE - 1) // PER_PAGE


def build_keyboard(state: Dict[str, Any]) -> InlineKeyboardMarkup:
    eff = state["effect"]
    page = max(1, min(TOTAL_PAGES, state["page"]))
    speed = state["speed"]
    amp = state["amp"]
    render = state["render"]

    start_idx = (page - 1) * PER_PAGE
    page_items = EFFECTS[start_idx : start_idx + PER_PAGE]
    rows: List[List[InlineKeyboardButton]] = []

    for i in range(0, len(page_items), 2):
        row = []
        for code, label in page_items[i : i + 2]:
            prefix = "✅ " if eff == code else ""
            row.append(
                InlineKeyboardButton(
                    text=f"{prefix}{label}",
                    callback_data=f"eff:{code}",
                )
            )
        rows.append(row)

    prev_page = TOTAL_PAGES if page == 1 else page - 1
    next_page = 1 if page == TOTAL_PAGES else page + 1
    rows.append(
        [
            InlineKeyboardButton(text="⬅️", callback_data=f"page:{prev_page}"),
            InlineKeyboardButton(text=f"📄 {page}/{TOTAL_PAGES} ({len(EFFECTS)} аним.)", callback_data="noop"),
            InlineKeyboardButton(text="➡️", callback_data=f"page:{next_page}"),
        ]
    )

    speeds = [
        ("slow", "🐢 Медленно"),
        ("norm", "▶️ Норма"),
        ("fast", "⚡ Быстро"),
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'🔘 ' if speed == k else ''}{v}",
                callback_data=f"spd:{k}",
            )
            for k, v in speeds
        ]
    )

    amps = [
        ("weak", "🔹 Слабо"),
        ("med", "🔸 Средне"),
        ("strong", "🔺 Сильно"),
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'🔘 ' if amp == k else ''}{v}",
                callback_data=f"amp:{k}",
            )
            for k, v in amps
        ]
    )

    renders = [
        ("smooth", "✨ Гладкий (PNG)"),
        ("hd", "🖼️ HD (PNG)"),
        ("pixel", "👾 Пиксель-арт"),
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'✅ ' if render == k else ''}{v}",
                callback_data=f"rnd:{k}",
            )
            for k, v in renders
        ]
    )

    txt_mark = " ✅" if state.get("custom_text") else ""
    rows.append(
        [
            InlineKeyboardButton(
                text=f"✍️ Свой текст{txt_mark}",
                callback_data="set_text",
            ),
            InlineKeyboardButton(
                text="🚀 Сгенерировать TGS",
                callback_data="generate",
            ),
        ]
    )

    return InlineKeyboardMarkup(inline_keyboard=rows)


def is_allowed(user_id: int) -> bool:
    if not ALLOWED_USERS:
        return True
    return user_id in ALLOWED_USERS


def make_kf(t: int, s: List[float], e: List[float], linear: bool = False) -> Dict[str, Any]:
    dims = len(s)
    if linear:
        return {
            "t": t,
            "s": s,
            "e": e,
            "i": {"x": [0.5] * dims, "y": [0.5] * dims},
            "o": {"x": [0.5] * dims, "y": [0.5] * dims},
        }
    return {
        "t": t,
        "s": s,
        "e": e,
        "i": {"x": [0.42] * dims, "y": [1.0] * dims},
        "o": {"x": [0.58] * dims, "y": [0.0] * dims},
    }


def sample_wave_keyframes(
    frames: int,
    steps: int,
    fn,
    linear: bool = False,
) -> List[Dict[str, Any]]:
    kfs: List[Dict[str, Any]] = []
    for i in range(steps):
        t0 = round(i * frames / steps)
        t1 = round((i + 1) * frames / steps)
        p0 = i / steps
        p1 = (i + 1) / steps
        kfs.append(make_kf(t0, fn(p0), fn(p1), linear=linear))
    kfs.append({"t": frames, "s": fn(1.0)})
    return kfs


def build_transform(effect: str, speed: str, amp: str, frames: int) -> Dict[str, Any]:
    amp_mult = {"weak": 0.55, "med": 1.0, "strong": 1.55}.get(amp, 1.0)
    cycles = {"slow": 1, "norm": 1, "fast": 2}.get(speed, 1)

    rot_effects = {"rot_cw", "rot_ccw", "spin_stop", "spin_fast2", "spin_wobble", "flip_360", "swirl"}
    base_scale = 70.0 if effect in rot_effects else 82.0

    pos: Any = {"a": 0, "k": [256.0, 256.0, 0.0]}
    scale: Any = {"a": 0, "k": [base_scale, base_scale, 100.0]}
    rot: Any = {"a": 0, "k": 0.0}
    opacity: Any = {"a": 0, "k": 100.0}

    # --- 1. Непрерывные вращения (линейные от 0 до ±360*N, без скачков) ---
    if effect == "rot_cw":
        deg = 360.0 * cycles
        rot = {"a": 1, "k": [make_kf(0, [0.0], [deg], linear=True), {"t": frames, "s": [deg]}]}
    elif effect == "rot_ccw":
        deg = -360.0 * cycles
        rot = {"a": 1, "k": [make_kf(0, [0.0], [deg], linear=True), {"t": frames, "s": [deg]}]}
    elif effect == "spin_fast2":
        deg = 720.0 * cycles
        rot = {"a": 1, "k": [make_kf(0, [0.0], [deg], linear=True), {"t": frames, "s": [deg]}]}
    elif effect == "spin_stop":
        deg = 360.0 * cycles
        rot = {"a": 1, "k": [make_kf(0, [0.0], [deg], linear=False), {"t": frames, "s": [deg]}]}
    elif effect == "flip_360":
        deg = 360.0 * cycles
        rot = {"a": 1, "k": [make_kf(0, [0.0], [deg], linear=False), {"t": frames, "s": [deg]}]}
        scale = {
            "a": 1,
            "k": sample_wave_keyframes(
                frames,
                4 * cycles,
                lambda p: [
                    base_scale + 10.0 * amp_mult * math.sin(2 * math.pi * cycles * p),
                    base_scale + 10.0 * amp_mult * math.sin(2 * math.pi * cycles * p),
                    100.0,
                ],
            ),
        }
    elif effect == "spin_wobble":
        deg = 360.0 * cycles
        rot = {"a": 1, "k": [make_kf(0, [0.0], [deg], linear=True), {"t": frames, "s": [deg]}]}
        pos = {
            "a": 1,
            "k": sample_wave_keyframes(
                frames,
                8 * cycles,
                lambda p: [
                    256.0 + 18.0 * amp_mult * math.sin(2 * math.pi * cycles * p),
                    256.0 + 18.0 * amp_mult * math.cos(2 * math.pi * cycles * p),
                    0.0,
                ],
                linear=True,
            ),
        }
    elif effect == "swirl":
        deg = 360.0 * cycles
        rot = {"a": 1, "k": [make_kf(0, [0.0], [deg], linear=True), {"t": frames, "s": [deg]}]}
        scale = {
            "a": 1,
            "k": sample_wave_keyframes(
                frames,
                4 * cycles,
                lambda p: [
                    base_scale - 14.0 * amp_mult * (0.5 - 0.5 * math.cos(2 * math.pi * cycles * p)),
                    base_scale - 14.0 * amp_mult * (0.5 - 0.5 * math.cos(2 * math.pi * cycles * p)),
                    100.0,
                ],
            ),
        }

    # --- 2. Маятники и наклоны ---
    elif effect in ("pendulum", "pendulum_wide", "metronome", "rock_boat", "sway_tree", "nod_yes", "shake_no", "tilt_left", "tilt_right"):
        if effect == "pendulum":
            max_deg = 16.0 * amp_mult
        elif effect == "pendulum_wide":
            max_deg = 32.0 * amp_mult
        elif effect == "metronome":
            max_deg = 22.0 * amp_mult
        elif effect == "rock_boat":
            max_deg = 14.0 * amp_mult
        elif effect == "sway_tree":
            max_deg = 10.0 * amp_mult
        elif effect == "nod_yes":
            max_deg = 12.0 * amp_mult
        elif effect == "shake_no":
            max_deg = 15.0 * amp_mult
        elif effect == "tilt_left":
            max_deg = -18.0 * amp_mult
        else:
            max_deg = 18.0 * amp_mult

        if effect in ("tilt_left", "tilt_right"):
            rot = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    4 * cycles,
                    lambda p: [max_deg * (0.5 - 0.5 * math.cos(2 * math.pi * cycles * p))],
                ),
            }
        else:
            rot = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [max_deg * math.sin(2 * math.pi * cycles * p)],
                ),
            }

        if effect == "rock_boat":
            pos = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [
                        256.0 + 14.0 * amp_mult * math.sin(2 * math.pi * cycles * p),
                        256.0 + 10.0 * amp_mult * math.cos(4 * math.pi * cycles * p),
                        0.0,
                    ],
                ),
            }
        elif effect == "nod_yes":
            pos = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [256.0, 256.0 + 18.0 * amp_mult * math.sin(2 * math.pi * cycles * p), 0.0],
                ),
            }
        elif effect == "shake_no":
            pos = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [256.0 + 20.0 * amp_mult * math.sin(2 * math.pi * cycles * p), 256.0, 0.0],
                ),
            }

    elif effect == "swing":
        deg = 22.0 * amp_mult
        dx = 26.0 * amp_mult
        rot = {
            "a": 1,
            "k": sample_wave_keyframes(frames, 8 * cycles, lambda p: [deg * math.sin(2 * math.pi * cycles * p)]),
        }
        pos = {
            "a": 1,
            "k": sample_wave_keyframes(
                frames,
                8 * cycles,
                lambda p: [256.0 + dx * math.sin(2 * math.pi * cycles * p), 256.0, 0.0],
            ),
        }

    # --- 3. Прыжки и падения ---
    elif effect in ("jump", "bounce_high", "bounce_double", "hop_left", "hop_right", "drop_in", "pop_up", "trampoline", "pogo", "step_march", "skip_joy"):
        dy = (62.0 if effect in ("bounce_high", "trampoline", "drop_in", "pop_up") else 42.0) * amp_mult
        dx = 0.0
        if effect == "hop_left":
            dx = -28.0 * amp_mult
        elif effect == "hop_right":
            dx = 28.0 * amp_mult
        elif effect in ("step_march", "skip_joy"):
            dx = 18.0 * amp_mult

        mult_freq = 2 if effect == "bounce_double" else 1
        freq = cycles * mult_freq

        pos = {
            "a": 1,
            "k": sample_wave_keyframes(
                frames,
                8 * freq,
                lambda p: [
                    256.0 + dx * math.sin(2 * math.pi * cycles * p),
                    268.0 - dy * abs(math.sin(math.pi * freq * p)),
                    0.0,
                ],
            ),
        }
        scale = {
            "a": 1,
            "k": sample_wave_keyframes(
                frames,
                8 * freq,
                lambda p: [
                    base_scale - 6.0 * amp_mult * math.sin(2 * math.pi * freq * p),
                    base_scale + 7.0 * amp_mult * math.sin(2 * math.pi * freq * p),
                    100.0,
                ],
            ),
        }
        if effect in ("skip_joy", "step_march"):
            rot = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [10.0 * amp_mult * math.sin(2 * math.pi * cycles * p)],
                ),
            }

    # --- 4. Парение и траектории ---
    elif effect in ("float", "hover_ufo", "drift", "zen_float", "wave_sine", "zigzag", "figure8", "orbit_cw", "orbit_ccw", "spiral_in"):
        r = 26.0 * amp_mult
        if effect in ("float", "hover_ufo", "zen_float"):
            pos = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [256.0, 256.0 + r * math.sin(2 * math.pi * cycles * p), 0.0],
                ),
            }
            if effect == "hover_ufo":
                rot = {
                    "a": 1,
                    "k": sample_wave_keyframes(
                        frames,
                        8 * cycles,
                        lambda p: [8.0 * amp_mult * math.cos(2 * math.pi * cycles * p)],
                    ),
                }
        elif effect in ("drift", "wave_sine", "zigzag"):
            pos = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    12 * cycles,
                    lambda p: [
                        256.0 + r * math.sin(2 * math.pi * cycles * p),
                        256.0 + (r * 0.7) * math.sin(4 * math.pi * cycles * p),
                        0.0,
                    ],
                    linear=(effect == "zigzag"),
                ),
            }
        elif effect == "figure8":
            pos = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    16 * cycles,
                    lambda p: [
                        256.0 + (r * 1.2) * math.sin(2 * math.pi * cycles * p),
                        256.0 + (r * 0.65) * math.sin(4 * math.pi * cycles * p),
                        0.0,
                    ],
                    linear=True,
                ),
            }
        elif effect in ("orbit_cw", "orbit_ccw", "spiral_in"):
            sgn = 1.0 if effect != "orbit_ccw" else -1.0
            pos = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    16 * cycles,
                    lambda p: [
                        256.0 + r * math.cos(sgn * 2 * math.pi * cycles * p),
                        256.0 + r * math.sin(sgn * 2 * math.pi * cycles * p),
                        0.0,
                    ],
                    linear=True,
                ),
            }

    # --- 5. Деформации и пульсации ---
    elif effect in ("pulse", "breathe", "heartbeat", "inflate", "deflate", "jelly", "squash_h", "stretch_v", "rubber_band", "wobble_soft", "slime", "spring_coil", "zoom_in_out", "tada", "attention", "dance_disco", "party_bounce"):
        ds = 13.0 * amp_mult
        if effect in ("pulse", "breathe", "inflate", "deflate", "zoom_in_out"):
            mult = 1.5 if effect == "zoom_in_out" else 1.0
            scale = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [
                        base_scale + ds * mult * math.sin(2 * math.pi * cycles * p),
                        base_scale + ds * mult * math.sin(2 * math.pi * cycles * p),
                        100.0,
                    ],
                ),
            }
        elif effect == "heartbeat":
            scale = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    16 * cycles,
                    lambda p: [
                        base_scale + ds * max(0.0, math.sin(4 * math.pi * cycles * p)) * (1.0 if (p * cycles) % 1.0 < 0.55 else 0.0),
                        base_scale + ds * max(0.0, math.sin(4 * math.pi * cycles * p)) * (1.0 if (p * cycles) % 1.0 < 0.55 else 0.0),
                        100.0,
                    ],
                ),
            }
        elif effect in ("jelly", "squash_h", "stretch_v", "rubber_band", "wobble_soft", "slime", "spring_coil"):
            scale = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [
                        base_scale + ds * math.sin(2 * math.pi * cycles * p),
                        base_scale - ds * math.sin(2 * math.pi * cycles * p),
                        100.0,
                    ],
                ),
            }
        else:  # tada, attention, dance_disco, party_bounce
            scale = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [
                        base_scale + (ds * 0.8) * math.sin(4 * math.pi * cycles * p),
                        base_scale + (ds * 0.8) * math.sin(4 * math.pi * cycles * p),
                        100.0,
                    ],
                ),
            }
            rot = {
                "a": 1,
                "k": sample_wave_keyframes(
                    frames,
                    8 * cycles,
                    lambda p: [14.0 * amp_mult * math.sin(2 * math.pi * cycles * p)],
                ),
            }

    # --- 6. Тряска и вибрация ---
    elif effect in ("shake", "vibrate", "shiver", "earthquake", "buzz", "panic", "glitch_pos", "drum_beat", "tick_tock", "nervous", "impact"):
        dx = (20.0 if effect in ("earthquake", "panic", "impact") else 12.0) * amp_mult
        freq = 8 * cycles
        pos = {
            "a": 1,
            "k": sample_wave_keyframes(
                frames,
                16 * cycles,
                lambda p: [
                    256.0 + dx * math.sin(2 * math.pi * freq * p),
                    256.0 + (dx * 0.45 if effect in ("earthquake", "buzz", "panic") else 0.0) * math.cos(2 * math.pi * freq * p),
                    0.0,
                ],
                linear=True,
            ),
        }

    # --- 7. Прозрачность / мигание ---
    elif effect in ("flash_pop", "fade_pulse", "blink", "spotlight"):
        min_op = 25.0 if effect in ("fade_pulse", "blink") else 55.0
        opacity = {
            "a": 1,
            "k": sample_wave_keyframes(
                frames,
                8 * cycles,
                lambda p: [min_op + (100.0 - min_op) * (0.5 + 0.5 * math.cos(2 * math.pi * cycles * p))],
            ),
        }
        scale = {
            "a": 1,
            "k": sample_wave_keyframes(
                frames,
                8 * cycles,
                lambda p: [
                    base_scale + 6.0 * amp_mult * math.sin(2 * math.pi * cycles * p),
                    base_scale + 6.0 * amp_mult * math.sin(2 * math.pi * cycles * p),
                    100.0,
                ],
            ),
        }

    return {
        "o": opacity,
        "r": rot,
        "p": pos,
        "a": {"a": 0, "k": [256.0, 256.0, 0.0]},
        "s": scale,
    }


def overlay_custom_text(img: Image.Image, text: str) -> Image.Image:
    if not text:
        return img
    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    font_size = max(32, w // 9)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = max(12, (w - tw) // 2)
    ty = max(12, h - th - int(h * 0.07))

    for ox in range(-3, 4):
        for oy in range(-3, 4):
            if ox != 0 or oy != 0:
                draw.text((tx + ox, ty + oy), text, font=font, fill=(0, 0, 0, 255))
    draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 255))
    return canvas


def prepare_highres_png_data_url(state: Dict[str, Any]) -> str:
    raw = state["image_bytes"]
    img = Image.open(io.BytesIO(raw)).convert("RGBA")

    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    max_side = max(img.width, img.height)
    square = Image.new("RGBA", (max_side, max_side), (0, 0, 0, 0))
    square.paste(img, ((max_side - img.width) // 2, (max_side - img.height) // 2))

    render_mode = state["render"]
    if render_mode == "pixel":
        # Намеренный пиксель-арт только если пользователь сам выбрал эту кнопку
        small = square.resize((48, 48), Image.Resampling.NEAREST)
        canvas = small.resize((512, 512), Image.Resampling.NEAREST)
        if state.get("custom_text"):
            canvas = overlay_custom_text(canvas, state["custom_text"])
        buf = io.BytesIO()
        canvas.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    target_size = 512 if render_mode == "hd" else 384
    canvas = square.resize((target_size, target_size), Image.Resampling.LANCZOS)
    if state.get("custom_text"):
        canvas = overlay_custom_text(canvas, state["custom_text"])

    # Подбираем оптимальное сжатие PNG, чтобы итоговый .tgs гарантированно уложился в 64 КБ Telegram
    for colors in (None, 256, 128, 64):
        work = canvas if colors is None else canvas.quantize(colors=colors, method=Image.Quantize.FASTOCTREE).convert("RGBA")
        buf = io.BytesIO()
        work.save(buf, format="PNG", optimize=True)
        png_bytes = buf.getvalue()
        if len(png_bytes) <= 44 * 1024:
            b64 = base64.b64encode(png_bytes).decode("ascii")
            return f"data:image/png;base64,{b64}"

    # Fallback с чуть меньшим разрешением, если исходник крайне сложный
    canvas_small = canvas.resize((256, 256), Image.Resampling.LANCZOS).quantize(
        colors=128, method=Image.Quantize.FASTOCTREE
    ).convert("RGBA")
    buf = io.BytesIO()
    canvas_small.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_tgs_bytes(state: Dict[str, Any]) -> bytes:
    data_url = prepare_highres_png_data_url(state)
    img_size = 512 if state["render"] in ("hd", "pixel") else 384
    if "256" in data_url[:64]:
        img_size = 384

    # Реальное разрешение холста, которое отдаётся в asset
    raw_b64 = data_url.split(",", 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(raw_b64))) as im:
        aw, ah = im.size

    fps = 60
    frames = 120
    ks = build_transform(state["effect"], state["speed"], state["amp"], frames)
    # Корректируем точку опоры под точный размер встроенного PNG (aw x ah)
    ks["a"] = {"a": 0, "k": [aw / 2.0, ah / 2.0, 0.0]}
    base_scale_factor = 512.0 / aw
    if ks["s"]["a"] == 0:
        ks["s"]["k"] = [
            round(ks["s"]["k"][0] * base_scale_factor, 2),
            round(ks["s"]["k"][1] * base_scale_factor, 2),
            100.0,
        ]
    else:
        for kf in ks["s"]["k"]:
            if "s" in kf:
                kf["s"] = [
                    round(kf["s"][0] * base_scale_factor, 2),
                    round(kf["s"][1] * base_scale_factor, 2),
                    100.0,
                ]
            if "e" in kf:
                kf["e"] = [
                    round(kf["e"][0] * base_scale_factor, 2),
                    round(kf["e"][1] * base_scale_factor, 2),
                    100.0,
                ]

    lottie = {
        "v": "5.5.2",
        "fr": fps,
        "ip": 0,
        "op": frames,
        "w": 512,
        "h": 512,
        "nm": "Sticker",
        "ddd": 0,
        "assets": [
            {
                "id": "img_0",
                "w": aw,
                "h": ah,
                "u": "",
                "p": data_url,
                "e": 1,
            }
        ],
        "layers": [
            {
                "ddd": 0,
                "ind": 1,
                "ty": 2,
                "nm": "ImageLayer",
                "refId": "img_0",
                "sr": 1,
                "ks": ks,
                "ao": 0,
                "ip": 0,
                "op": frames,
                "st": 0,
                "bm": 0,
            }
        ],
    }

    json_bytes = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
    return gzip.compress(json_bytes, compresslevel=9)


router = Router()


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext):
    if not is_allowed(message.from_user.id):
        return
    await state.clear()
    await message.answer(
        "👋 Отправь мне **PNG / WebP / фото** (лучше без фона), и я сделаю из него плавный HD анимированный **.tgs** стикер с выбором из **70 анимаций**!"
    )


@router.message(BotStates.waiting_text, F.text)
async def handle_custom_text(message: Message, state: FSMContext):
    if not is_allowed(message.from_user.id):
        return
    user_state = get_user_state(message.from_user.id)
    txt = message.text.strip()
    user_state["custom_text"] = "" if txt == "-" else txt[:24]
    await state.clear()

    if user_state.get("image_bytes"):
        await message.answer(
            "✅ Текст сохранён! Выбери анимацию и нажми **🚀 Сгенерировать TGS**:",
            reply_markup=build_keyboard(user_state),
        )
    else:
        await message.answer("✅ Текст сохранён! Теперь отправь картинку.")


@router.message(F.photo | F.document | F.sticker)
async def handle_image(message: Message, bot: Bot, state: FSMContext):
    if not is_allowed(message.from_user.id):
        return
    await state.clear()

    file_id = None
    if message.photo:
        file_id = message.photo[-1].file_id
    elif message.document:
        mime = message.document.mime_type or ""
        if mime.startswith("image/"):
            file_id = message.document.file_id
    elif message.sticker and not message.sticker.is_animated and not message.sticker.is_video:
        file_id = message.sticker.file_id

    if not file_id:
        await message.answer("⚠️ Пожалуйста, отправь изображение (PNG, WebP или JPG).")
        return

    tg_file = await bot.get_file(file_id)
    buf = io.BytesIO()
    await bot.download_file(tg_file.file_path, destination=buf)

    user_state = get_user_state(message.from_user.id)
    user_state["image_bytes"] = buf.getvalue()

    await message.answer(
        "✅ Картинка загружена! Выбери любую из **70 анимаций** и нажми **🚀 Сгенерировать TGS**:",
        reply_markup=build_keyboard(user_state),
    )


@router.callback_query(F.data == "noop")
async def cb_noop(callback: CallbackQuery):
    await callback.answer()


@router.callback_query(F.data.startswith(("eff:", "page:", "spd:", "amp:", "rnd:")))
async def cb_settings(callback: CallbackQuery):
    if not is_allowed(callback.from_user.id):
        await callback.answer()
        return

    user_state = get_user_state(callback.from_user.id)
    key, val = callback.data.split(":", 1)

    if key == "eff":
        user_state["effect"] = val
    elif key == "page":
        user_state["page"] = int(val)
    elif key == "spd":
        user_state["speed"] = val
    elif key == "amp":
        user_state["amp"] = val
    elif key == "rnd":
        user_state["render"] = val

    try:
        await callback.message.edit_reply_markup(reply_markup=build_keyboard(user_state))
    except Exception:
        pass
    await callback.answer()


@router.callback_query(F.data == "set_text")
async def cb_set_text(callback: CallbackQuery, state: FSMContext):
    if not is_allowed(callback.from_user.id):
        await callback.answer()
        return
    await state.set_state(BotStates.waiting_text)
    await callback.message.answer("✍️ Введи текст для стикера (до 24 символов) или `-`, чтобы убрать:")
    await callback.answer()


@router.callback_query(F.data == "generate")
async def cb_generate(callback: CallbackQuery):
    user_id = callback.from_user.id
    if not is_allowed(user_id):
        await callback.answer()
        return

    lock = get_user_lock(user_id)
    if lock.locked():
        await callback.answer("⏳ Стикер уже собирается, подожди секунду...", show_alert=False)
        return

    now = time.monotonic()
    if now - LAST_GEN_TS.get(user_id, 0.0) < 2.0:
        await callback.answer()
        return

    async with lock:
        LAST_GEN_TS[user_id] = time.monotonic()
        user_state = get_user_state(user_id)

        if not user_state.get("image_bytes"):
            await callback.answer("⚠️ Сначала отправь картинку!", show_alert=True)
            return

        await callback.answer("⚙️ Генерирую HD TGS...")

        try:
            tgs_bytes = await asyncio.to_thread(generate_tgs_bytes, dict(user_state))
            doc = BufferedInputFile(tgs_bytes, filename="sticker.tgs")
            await callback.message.answer_sticker(sticker=doc)
        except Exception as exc:
            logger.exception("TGS generation error: %s", exc)
            await callback.message.answer(f"❌ Ошибка генерации: {exc}")


async def main():
    start_health_server()
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)
    await bot.delete_webhook(drop_pending_updates=True)
    logger.info("Bot polling started")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
