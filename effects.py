import math
import random
import re

STANDARD_EFFECTS = {
    "bounce": ("🏀 Прыжок", "прыжок"),
    "pulse": ("💓 Пульс", "пульс"),
    "shake": ("🫨 Тряска", "тряска"),
    "spin_cw": ("🔄 Вращение ↻", "вращение по часовой"),
    "spin_ccw": ("🔃 Вращение ↺", "вращение против часовой"),
    "swing": ("🔔 Маятник", "маятник"),
    "float": ("☁️ Парение", "парение"),
    "wobble": ("🍮 Желе", "желе"),
    "heartbeat": ("❤️ Сердцебиение", "сердцебиение"),
    "blink": ("👁️ Мигание", "мигание"),
    "fade": ("👻 Исчезновение", "затухание"),
    "zoom_in": ("🔍 Приближение", "приближение"),
    "zoom_out": ("🔎 Отдаление", "отдаление"),
    "slide_lr": ("↔️ Влево-вправо", "влево вправо"),
    "slide_ud": ("↕️ Вверх-вниз", "вверх вниз"),
    "wave": ("🌊 Волна", "волна"),
    "pendulum": ("🕰️ Качание", "качание"),
    "flip_x": ("🪞 Отражение X", "отражение горизонтально"),
    "flip_y": ("🙃 Отражение Y", "отражение вертикально"),
    "tada": ("🎉 Та-да!", "тада праздник"),
    "jello": ("🟢 Студень", "студень"),
    "rubber": ("🎈 Резина", "резина растяжение"),
    "flash": ("⚡ Вспышка", "вспышка"),
    "roll_in": ("🛞 Вкат", "вкат"),
    "roll_out": ("💨 Выкат", "выкат"),
    "vibrate": ("📳 Вибрация", "вибрация"),
    "nod": ("🙂 Кивок", "кивок"),
    "headshake": ("🙅 Нет-нет", "мотание головой"),
    "orbit": ("🪐 Орбита", "орбита круг"),
    "figure8": ("♾️ Восьмёрка", "восьмёрка"),
    "zigzag": ("⚡ Зигзаг", "зигзаг"),
    "spiral": ("🌀 Спираль", "спираль"),
    "glitch": ("📺 Глитч", "глитч помехи"),
    "pop": ("💥 Поп-ап", "поп выскакивание"),
    "drop": ("⬇️ Падение", "падение"),
    "rise": ("⬆️ Взлёт", "взлёт"),
    "sway": ("🌿 Колыхание", "колыхание"),
    "rock": ("⛵ Качка", "качка на волнах"),
    "tilt": ("📐 Наклон", "наклон"),
    "breathe": ("🌬️ Дыхание", "дыхание"),
    "levitate": ("🧘 Левитация", "левитация"),
    "hop": ("🐇 Подскок", "подскок"),
    "gallop": ("🐎 Галоп", "галоп"),
    "twist": ("🌪️ Скручивание", "скручивание"),
    "squash": ("🥞 Сплющивание", "сплющивание"),
    "stretch": ("🦒 Вытягивание", "вытягивание"),
    "ricochet": ("🔫 Рикошет", "рикошет"),
    "pendulum_fast": ("⏱️ Быстрый маятник", "быстрый маятник"),
    "alarm": ("⏰ Будильник", "будильник звонок"),
    "disco": ("🪩 Диско", "диско танцы"),
    "tornado": ("🌪️ Торнадо", "торнадо смерч"),
    "earthquake": ("🌋 Землетрясение", "землетрясение"),
    "radar": ("📡 Радар", "радар"),
    "spring": ("🌀 Пружина", "пружина"),
}

EMOTION_EFFECTS = {
    "joy": ("😄 Радость", "радость веселье"),
    "love": ("😍 Влюблённость", "любовь сердечки"),
    "laugh": ("😂 Смех", "смех хохот"),
    "angry": ("😡 Злость", "злость ярость гнев"),
    "sad": ("😢 Грусть", "грусть печаль"),
    "fear": ("😱 Страх", "страх испуг"),
    "surprise": ("😲 Удивление", "удивление шок"),
    "cool": ("😎 Крутость", "крутой пафос"),
    "sleepy": ("😴 Сонливость", "сон дремота"),
    "party": ("🥳 Вечеринка", "вечеринка тусовка"),
    "shy": ("😳 Смущение", "смущение стеснение"),
    "proud": ("😤 Гордость", "гордость"),
    "confused": ("😕 Растерянность", "растерянность непонимание"),
    "excited": ("🤩 Восторг", "восторг экстаз"),
    "nervous": ("😰 Нервозность", "нервы волнение"),
    "dizzy": ("😵 Головокружение", "головокружение"),
    "evil": ("😈 Коварство", "коварство злодей"),
    "angel": ("😇 Невинность", "ангел нимб"),
    "cry": ("😭 Плач", "плач рыдание"),
    "kiss": ("😘 Поцелуй", "поцелуй чмок"),
}

ALL_EFFECTS = {**STANDARD_EFFECTS, **EMOTION_EFFECTS}

SPEED_MODES = {
    "slow": ("🐢 Медленно", 0.5),
    "normal": ("▶️ Нормально", 1.0),
    "fast": ("⚡ Быстро", 2.0),
}

INTENSITY_MODES = {
    "low": ("🔹 Слабо", 0.55),
    "medium": ("🔸 Средне", 1.0),
    "high": ("🔺 Сильно", 1.55),
}


def _wave(t, freq=1.0, phase=0.0):
    return math.sin(2.0 * math.pi * freq * t + phase)


def _cos(t, freq=1.0, phase=0.0):
    return math.cos(2.0 * math.pi * freq * t + phase)


def parse_custom_prompt(text: str) -> dict:
    """Разбирает произвольный текст на набор базовых движений и модификаторов."""
    q = text.lower().strip()
    recipe = {
        "dx": 0.0,
        "dy": 0.0,
        "rot": 0.0,
        "spin": 0,
        "sx": 0.0,
        "sy": 0.0,
        "alpha": 0.0,
        "freq": 1.0,
        "jitter": 0.0,
        "bounce_mode": False,
        "orbit_mode": False,
    }

    if any(w in q for w in ("быстр", "резк", "ускор", "бешен", "турбо", "молниенос")):
        recipe["freq"] = 2.0
    elif any(w in q for w in ("медлен", "плавн", "тягуч", "спокойн", "нежн")):
        recipe["freq"] = 0.5

    if any(w in q for w in ("крут", "вращ", "оборот", "вокруг", "волчок", "круж")):
        recipe["spin"] = -1 if any(w in q for w in ("против", "назад", "влево")) else 1

    if any(w in q for w in ("кач", "маятник", "наклон", "болта", "колых")):
        recipe["rot"] += 22.0

    if any(w in q for w in ("прыг", "подпрыг", "скач", "подскок", "отскок")):
        recipe["bounce_mode"] = True
        recipe["dy"] += 55.0

    if any(w in q for w in ("вверх", "вниз", "парит", "летит", "поднима", "опуска", "левит")):
        recipe["dy"] += 45.0

    if any(w in q for w in ("влево", "вправо", "сторон", "горизонт", "бега", "ката")):
        recipe["dx"] += 55.0

    if any(w in q for w in ("диагонал", "наискос", "угл")):
        recipe["dx"] += 45.0
        recipe["dy"] += 45.0

    if any(w in q for w in ("круг", "орбит", "восьмер", "восьмёр")):
        recipe["orbit_mode"] = True
        recipe["dx"] += 45.0
        recipe["dy"] += 45.0

    if any(w in q for w in ("тряс", "дрож", "вибр", "нерв", "зуб", "лихорад", "глитч")):
        recipe["jitter"] += 16.0

    if any(w in q for w in ("пульс", "увелич", "уменьш", "приближ", "отдал", "раст", "дыш", "бьет", "бьёт")):
        recipe["sx"] += 22.0
        recipe["sy"] += 22.0

    if any(w in q for w in ("сплющ", "сжим", "растяг", "желе", "студен", "резин", "деформ")):
        recipe["sx"] += 26.0
        recipe["sy"] -= 22.0

    if any(w in q for w in ("миг", "мерц", "исчез", "появ", "прозрач", "вспыш", "призрак")):
        recipe["alpha"] = 55.0

    if not any([
        recipe["dx"], recipe["dy"], recipe["rot"], recipe["spin"],
        recipe["sx"], recipe["sy"], recipe["alpha"], recipe["jitter"]
    ]):
        recipe["dy"] = 35.0
        recipe["rot"] = 12.0
        recipe["sx"] = 10.0
        recipe["sy"] = 10.0

    return recipe


def get_frame_transform(effect_key: str, t: float, intensity: float = 1.0, custom_text: str = "") -> dict:
    """
    Возвращает параметры трансформации кадра для прогресса цикла t в [0.0, 1.0):
    x, y (смещение в px от центра 256, 256), sx, sy (масштаб в %), r (угол в град.), o (непрозрачность 0..100).
    """
    cx, cy = 256.0, 256.0
    dx, dy = 0.0, 0.0
    sx, sy = 100.0, 100.0
    rot = 0.0
    opacity = 100.0
    k = intensity

    if effect_key == "custom":
        rec = parse_custom_prompt(custom_text)
        f = rec["freq"]
        phase = (t * f) % 1.0
        w = _wave(t, f)
        c = _cos(t, f)

        if rec["bounce_mode"]:
            dy = -abs(_wave(t, f)) * rec["dy"] * k
            squash = max(0.0, 1.0 - abs(_wave(t, f)) * 4.0)
            sx += squash * 16.0 * k
            sy -= squash * 16.0 * k
        elif rec["orbit_mode"]:
            dx = c * rec["dx"] * k
            dy = w * rec["dy"] * k
        else:
            dx = w * rec["dx"] * k
            dy = (_wave(t, f, 0.5) if rec["dx"] and rec["dy"] else w) * rec["dy"] * k

        if rec["spin"] != 0:
            rot += rec["spin"] * 360.0 * phase
        rot += w * rec["rot"] * k

        sx += w * rec["sx"] * k
        sy += (w if rec["sy"] >= 0 else -w) * abs(rec["sy"]) * k

        if rec["jitter"] > 0:
            rng = random.Random(int(t * 1000))
            dx += rng.uniform(-1.0, 1.0) * rec["jitter"] * k
            dy += rng.uniform(-1.0, 1.0) * rec["jitter"] * k

        if rec["alpha"] > 0:
            opacity = max(15.0, 100.0 - abs(w) * rec["alpha"] * min(1.3, k))

        return {"x": cx + dx, "y": cy + dy, "sx": max(10.0, sx), "sy": max(10.0, sy), "r": rot, "o": opacity}

    w1 = _wave(t, 1.0)
    w2 = _wave(t, 2.0)
    w4 = _wave(t, 4.0)
    c1 = _cos(t, 1.0)

    if effect_key in ("bounce", "hop"):
        h = 65.0 if effect_key == "bounce" else 42.0
        dy = -abs(w1) * h * k
        sq = max(0.0, 1.0 - abs(w1) * 5.0)
        sx += sq * 18.0 * k
        sy -= sq * 18.0 * k
    elif effect_key in ("pulse", "breathe"):
        amp = 20.0 if effect_key == "pulse" else 11.0
        sx += w1 * amp * k
        sy += w1 * amp * k
    elif effect_key in ("shake", "vibrate", "earthquake", "nervous"):
        amp = {"shake": 18.0, "vibrate": 9.0, "earthquake": 28.0, "nervous": 12.0}[effect_key]
        freq = 6.0 if effect_key in ("vibrate", "earthquake") else 4.0
        dx = _wave(t, freq) * amp * k
        if effect_key == "earthquake":
            dy = _cos(t, freq * 1.2) * amp * 0.6 * k
            rot = _wave(t, freq) * 6.0 * k
    elif effect_key == "spin_cw":
        rot = 360.0 * t
    elif effect_key == "spin_ccw":
        rot = -360.0 * t
    elif effect_key in ("swing", "pendulum", "pendulum_fast", "rock", "sway", "tilt"):
        freq = 2.0 if effect_key == "pendulum_fast" else 1.0
        amp = {"swing": 24.0, "pendulum": 18.0, "pendulum_fast": 22.0, "rock": 15.0, "sway": 10.0, "tilt": 16.0}[effect_key]
        rot = _wave(t, freq) * amp * k
        if effect_key in ("rock", "sway"):
            dx = _wave(t, freq) * 18.0 * k
    elif effect_key in ("float", "levitate"):
        dy = w1 * (24.0 if effect_key == "float" else 34.0) * k
        rot = c1 * 5.0 * k
    elif effect_key in ("wobble", "jello", "rubber", "squash", "stretch"):
        sx += w2 * 22.0 * k
        sy -= w2 * 22.0 * k
        if effect_key == "wobble":
            rot = w1 * 12.0 * k
    elif effect_key in ("heartbeat", "love", "excited"):
        beat = abs(_wave(t, 2.0)) ** 3
        sx += beat * 26.0 * k
        sy += beat * 26.0 * k
        if effect_key == "love":
            rot = w1 * 10.0 * k
    elif effect_key in ("blink", "flash"):
        freq = 3.0 if effect_key == "flash" else 2.0
        opacity = 20.0 + 80.0 * (0.5 + 0.5 * _cos(t, freq))
    elif effect_key == "fade":
        opacity = 15.0 + 85.0 * (0.5 + 0.5 * c1)
    elif effect_key == "zoom_in":
        s = 70.0 + 45.0 * (0.5 - 0.5 * c1) * k
        sx, sy = s, s
    elif effect_key == "zoom_out":
        s = 125.0 - 45.0 * (0.5 - 0.5 * c1) * k
        sx, sy = s, s
    elif effect_key == "slide_lr":
        dx = w1 * 65.0 * k
    elif effect_key == "slide_ud":
        dy = w1 * 65.0 * k
    elif effect_key == "wave":
        dx = w1 * 35.0 * k
        dy = w2 * 22.0 * k
        rot = c1 * 12.0 * k
    elif effect_key == "flip_x":
        sx = 100.0 * c1
        if abs(sx) < 8.0:
            sx = 8.0 if sx >= 0 else -8.0
    elif effect_key == "flip_y":
        sy = 100.0 * c1
        if abs(sy) < 8.0:
            sy = 8.0 if sy >= 0 else -8.0
    elif effect_key in ("tada", "party", "disco"):
        sx += abs(w2) * 20.0 * k
        sy += abs(w2) * 20.0 * k
        rot = w4 * 18.0 * k
        if effect_key == "disco":
            dy = -abs(w2) * 25.0 * k
    elif effect_key in ("roll_in", "roll_out"):
        direction = 1.0 if effect_key == "roll_in" else -1.0
        dx = direction * w1 * 70.0 * k
        rot = direction * w1 * 180.0 * k
    elif effect_key == "nod":
        dy = w2 * 22.0 * k
        sy -= abs(w2) * 8.0 * k
    elif effect_key == "headshake":
        dx = w2 * 26.0 * k
        rot = w2 * 10.0 * k
    elif effect_key == "orbit":
        dx = c1 * 48.0 * k
        dy = w1 * 48.0 * k
    elif effect_key == "figure8":
        dx = w1 * 55.0 * k
        dy = w2 * 30.0 * k
    elif effect_key == "zigzag":
        dx = w1 * 55.0 * k
        dy = w4 * 25.0 * k
    elif effect_key in ("spiral", "tornado", "dizzy"):
        r_amp = (0.5 + 0.5 * w1) * 45.0 * k
        dx = _cos(t, 2.0) * r_amp
        dy = _wave(t, 2.0) * r_amp
        rot = 360.0 * t if effect_key == "tornado" else w1 * 25.0 * k
    elif effect_key == "glitch":
        rng = random.Random(int(t * 24))
        if rng.random() > 0.55:
            dx = rng.uniform(-28.0, 28.0) * k
            dy = rng.uniform(-14.0, 14.0) * k
            sx += rng.uniform(-20.0, 25.0) * k
            opacity = rng.choice([45.0, 80.0, 100.0])
    elif effect_key in ("pop", "surprise"):
        burst = math.exp(-((t * 3.0) % 1.0) * 4.0) * math.sin(((t * 3.0) % 1.0) * 12.0)
        sx += burst * 32.0 * k
        sy += burst * 32.0 * k
    elif effect_key == "drop":
        dy = (-60.0 + 120.0 * t) * k
        opacity = 100.0 * math.sin(math.pi * t)
    elif effect_key == "rise":
        dy = (60.0 - 120.0 * t) * k
        opacity = 100.0 * math.sin(math.pi * t)
    elif effect_key == "gallop":
        dx = w1 * 40.0 * k
        dy = -abs(w2) * 35.0 * k
        rot = c1 * 12.0 * k
    elif effect_key == "twist":
        rot = w1 * 35.0 * k
        sx += abs(w1) * 18.0 * k
        sy -= abs(w1) * 18.0 * k
    elif effect_key == "ricochet":
        dx = abs(w1) * 65.0 * k - 32.0 * k
        dy = abs(_wave(t, 1.5)) * 65.0 * k - 32.0 * k
    elif effect_key == "alarm":
        rot = _wave(t, 8.0) * 16.0 * k
        dy = -abs(w2) * 18.0 * k
    elif effect_key == "radar":
        rot = 360.0 * t
        sx = 90.0 + 15.0 * abs(w1)
        sy = sx
    elif effect_key == "spring":
        dy = w2 * 35.0 * k
        sy += w2 * 24.0 * k
        sx -= w2 * 14.0 * k
    elif effect_key in ("joy", "laugh"):
        dy = -abs(_wave(t, 3.0)) * 32.0 * k
        rot = _wave(t, 3.0) * 12.0 * k
    elif effect_key == "angry":
        dx = _wave(t, 6.0) * 16.0 * k
        sx += abs(w1) * 18.0 * k
        sy += abs(w1) * 18.0 * k
    elif effect_key in ("sad", "cry"):
        dy = 18.0 * k + w1 * 8.0 * k
        rot = w1 * 6.0 * k
        if effect_key == "cry":
            dx = _wave(t, 5.0) * 7.0 * k
    elif effect_key == "fear":
        dx = _wave(t, 7.0) * 14.0 * k
        sx -= 10.0 * k
        sy -= 10.0 * k
    elif effect_key == "cool":
        rot = w1 * 10.0 * k
        sx += 8.0 * k
        sy += 8.0 * k
    elif effect_key == "sleepy":
        rot = 12.0 * k + w1 * 8.0 * k
        dy = 12.0 * k + w1 * 10.0 * k
    elif effect_key == "shy":
        dx = w1 * 10.0 * k
        sx -= 8.0 * k
        sy -= 8.0 * k
        rot = -8.0 * k + w1 * 5.0 * k
    elif effect_key == "proud":
        dy = -16.0 * k - abs(w1) * 10.0 * k
        sx += 12.0 * k
        sy += 12.0 * k
    elif effect_key == "confused":
        rot = 18.0 * k * (1.0 if t < 0.5 else -1.0)
    elif effect_key == "evil":
        rot = w1 * 14.0 * k
        sx += w2 * 12.0 * k
        sy += w2 * 12.0 * k
    elif effect_key == "angel":
        dy = -20.0 * k + w1 * 16.0 * k
        opacity = 85.0 + 15.0 * c1
    elif effect_key == "kiss":
        sx += abs(w1) * 24.0 * k
        sy += abs(w1) * 24.0 * k
        rot = w1 * 14.0 * k

    return {
        "x": round(cx + dx, 2),
        "y": round(cy + dy, 2),
        "sx": round(sx, 2),
        "sy": round(sy, 2),
        "r": round(rot, 2),
        "o": round(max(0.0, min(100.0, opacity)), 2),
    }
