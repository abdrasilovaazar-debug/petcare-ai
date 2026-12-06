import streamlit as st
import streamlit.components.v1 as components
import requests
import base64
import io
import os
import glob
import re
from collections import deque
from datetime import datetime, timezone, timedelta
from PIL import Image
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Эмпатика — Платформа заботы о питомцах",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

PAGES = [
    "🏠 Главная страница",
    "🩺 Анализ симптомов по фото",
    "📱 Посты для пристройства",
    "🥣 ML-подбор рациона",
    "🎮 Голос хвостатого (Детям)",
    "🕒 История обращений"
]

if "active_page" not in st.session_state:
    st.session_state.active_page = PAGES[0]
if "history" not in st.session_state:
    st.session_state.history = []
if "game_pet" not in st.session_state:
    st.session_state.game_pet = "kitten"
if "game_hearts" not in st.session_state:
    st.session_state.game_hearts = 2
if "game_step" not in st.session_state:
    st.session_state.game_step = 0
if "game_last_reply" not in st.session_state:
    st.session_state.game_last_reply = ""
if "game_last_delta" not in st.session_state:
    st.session_state.game_last_delta = 0
if "game_celebrated" not in st.session_state:
    st.session_state.game_celebrated = False

def go_to(page_name):
    st.session_state.active_page = page_name
    st.rerun()

def add_to_history(module_name, query_summary, result_text):
    kz_time = datetime.now(timezone(timedelta(hours=5))).strftime("%H:%M")
    st.session_state.history.append({
        "time": kz_time,
        "module": module_name,
        "query": query_summary,
        "result": result_text
    })

# --- ЗАГРУЗКА НАРИСОВАННЫХ СТИКЕРОВ С ВЫРЕЗКОЙ БЕЛОГО, СЕРОГО И ШАХМАТНОГО ФОНА ---
@st.cache_data(show_spinner=False)
def process_sticker_to_b64(filepath):
    img = Image.open(filepath).convert("RGBA")
    img.thumbnail((540, 540), Image.Resampling.LANCZOS)
    w, h = img.size
    pixels = img.load()

    corners = [pixels[0, 0], pixels[w - 1, 0], pixels[0, h - 1], pixels[w - 1, h - 1]]
    already_transparent = any(c[3] < 128 for c in corners)

    if not already_transparent:
        white_corners = sum(1 for r, g, b, a in corners if r >= 245 and g >= 245 and b >= 245)
        visited = bytearray(w * h)
        queue = deque()

        if white_corners >= 3:
            def is_white_bg(r, g, b):
                return r >= 242 and g >= 242 and b >= 242

            for x in range(w):
                for y in (0, h - 1):
                    if is_white_bg(*pixels[x, y][:3]):
                        idx = y * w + x
                        if not visited[idx]:
                            visited[idx] = 1
                            queue.append((x, y))
            for y in range(h):
                for x in (0, w - 1):
                    if is_white_bg(*pixels[x, y][:3]):
                        idx = y * w + x
                        if not visited[idx]:
                            visited[idx] = 1
                            queue.append((x, y))

            while queue:
                cx, cy = queue.popleft()
                pixels[cx, cy] = (255, 255, 255, 0)
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < w and 0 <= ny < h:
                        nidx = ny * w + nx
                        if not visited[nidx] and is_white_bg(*pixels[nx, ny][:3]):
                            visited[nidx] = 1
                            queue.append((nx, ny))
        else:
            cls = bytearray(w * h)
            for y in range(h):
                row_off = y * w
                for x in range(w):
                    r, g, b, _ = pixels[x, y]
                    mx = max(r, g, b)
                    mn = min(r, g, b)
                    diff = mx - mn
                    if diff <= 16 and 115 <= mn and mx <= 232:
                        cls[row_off + x] = 1
                    elif diff <= 14 and mn >= 233:
                        cls[row_off + x] = 2

            for _ in range(2):
                for y in range(h):
                    row_off = y * w
                    x = 0
                    while x < w:
                        if cls[row_off + x] == 2:
                            start = x
                            while x < w and cls[row_off + x] == 2:
                                x += 1
                            if x - start <= 38:
                                left_c = 1 if start == 0 else cls[row_off + start - 1]
                                right_c = 1 if x == w else cls[row_off + x]
                                if left_c == 1 and right_c == 1:
                                    for k in range(start, x):
                                        cls[row_off + k] = 1
                        else:
                            x += 1

                for x in range(w):
                    y = 0
                    while y < h:
                        if cls[y * w + x] == 2:
                            start = y
                            while y < h and cls[y * w + x] == 2:
                                y += 1
                            if y - start <= 38:
                                top_c = 1 if start == 0 else cls[(start - 1) * w + x]
                                bot_c = 1 if y == h else cls[y * w + x]
                                if top_c == 1 and bot_c == 1:
                                    for k in range(start, y):
                                        cls[k * w + x] = 1
                        else:
                            y += 1

            for x in range(w):
                for y in (0, h - 1):
                    idx = y * w + x
                    if cls[idx] == 1 and not visited[idx]:
                        visited[idx] = 1
                        queue.append((x, y))
            for y in range(h):
                for x in (0, w - 1):
                    idx = y * w + x
                    if cls[idx] == 1 and not visited[idx]:
                        visited[idx] = 1
                        queue.append((x, y))

            while queue:
                cx, cy = queue.popleft()
                pixels[cx, cy] = (255, 255, 255, 0)
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < w and 0 <= ny < h:
                        nidx = ny * w + nx
                        if not visited[nidx] and cls[nidx] == 1:
                            visited[nidx] = 1
                            queue.append((nx, ny))

    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

def get_sticker_html(base_name, css_class="", alt="Питомец", fallback_svg_body="", fb_w=120, fb_h=120):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    matches = []
    for ext in ("png", "jpg", "jpeg", "webp", "PNG", "JPG", "JPEG", "WEBP"):
        matches.extend(glob.glob(os.path.join(base_dir, f"{base_name}*.{ext}")))
        matches.extend(glob.glob(f"{base_name}*.{ext}"))

    if matches:
        b64 = process_sticker_to_b64(matches[0])
        return f'<img src="data:image/png;base64,{b64}" class="{css_class}" alt="{alt}" />'

    svg_full = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {fb_w} {fb_h}" width="{fb_w}" height="{fb_h}">{fallback_svg_body}</svg>'
    b64_svg = base64.b64encode(svg_full.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{b64_svg}" class="{css_class}" alt="{alt}" />'

# Лапка вместо первой буквы "а" в логотипе "Эмп[лапка]тика"
LOGO_PAW_IMG = get_sticker_html(
    "logo_paw", "logo-paw", "а",
    '<ellipse cx="32" cy="43" rx="14" ry="11" fill="#FCE29C"/>'
    '<ellipse cx="15" cy="27" rx="5.5" ry="7.5" transform="rotate(-22 15 27)" fill="#FCE29C"/>'
    '<ellipse cx="26" cy="19" rx="5.5" ry="8" transform="rotate(-8 26 19)" fill="#FCE29C"/>'
    '<ellipse cx="38" cy="19" rx="5.5" ry="8" transform="rotate(8 38 19)" fill="#FCE29C"/>'
    '<ellipse cx="49" cy="27" rx="5.5" ry="7.5" transform="rotate(22 49 27)" fill="#FCE29C"/>',
    64, 64
)

# 1. Нарисованный щенок и котёнок в баннер (banner_pets.*)
BANNER_PETS_IMG = get_sticker_html(
    "banner_pets", "banner-duo-sticker", "Щенок и котёнок",
    '<circle cx="95" cy="70" r="45" fill="#F4CFA0"/><circle cx="195" cy="80" r="40" fill="#B5C7AA"/>',
    280, 160
)

# 2. Рыжий котик сбоку баннера (hanging_cat.*)
HANGING_CAT_IMG = get_sticker_html(
    "hanging_cat", "hanging-cat-sticker", "Любопытный котик сбоку баннера",
    '<ellipse cx="65" cy="95" rx="35" ry="55" fill="#F2AD78"/>',
    130, 190
)

# 3. Выглядывающий котёнок на верхнем крае табличек (peek_cat.*)
PEEK_CAT_IMG = get_sticker_html(
    "peek_cat", "card-peeker-sticker", "Любопытный котёнок",
    '<ellipse cx="70" cy="60" rx="40" ry="30" fill="#9DB391"/>',
    140, 100
)
PEEK_CAT_FLIP_IMG = get_sticker_html(
    "peek_cat", "card-peeker-sticker flip-x", "Любопытный котёнок",
    '<ellipse cx="70" cy="60" rx="40" ry="30" fill="#9DB391"/>',
    140, 100
)

# 4. Выглядывающий щенок на верхнем крае табличек (peek_puppy.*)
PEEK_PUPPY_IMG = get_sticker_html(
    "peek_puppy", "card-peeker-sticker", "Любопытный щенок",
    '<ellipse cx="70" cy="60" rx="40" ry="30" fill="#F4CFA0"/>',
    140, 100
)
PEEK_PUPPY_FLIP_IMG = get_sticker_html(
    "peek_puppy", "card-peeker-sticker flip-x", "Любопытный щенок",
    '<ellipse cx="70" cy="60" rx="40" ry="30" fill="#F4CFA0"/>',
    140, 100
)

# --- ЭМОЦИОНАЛЬНЫЕ ПОРТРЕТЫ ПИТОМЦЕВ ДЛЯ МИНИ-ИГРЫ ---
KITTEN_HAPPY_SVG = (
    '<ellipse cx="110" cy="184" rx="58" ry="12" fill="#E8DFCE"/>'
    '<path d="M148 158 Q185 130 172 98" stroke="#E5A972" stroke-width="14" stroke-linecap="round" fill="none"/>'
    '<ellipse cx="110" cy="144" rx="42" ry="38" fill="#F9E8D2" stroke="#8C6D53" stroke-width="2.5"/>'
    '<path d="M90 128 Q110 156 130 128" fill="#FFFDF9"/>'
    '<ellipse cx="92" cy="176" rx="12" ry="9" fill="#FFFDF9" stroke="#8C6D53" stroke-width="2.2"/>'
    '<ellipse cx="128" cy="176" rx="12" ry="9" fill="#FFFDF9" stroke="#8C6D53" stroke-width="2.2"/>'
    '<polygon points="68,78 60,34 95,58" fill="#F2B880" stroke="#8C6D53" stroke-width="2.5" stroke-linejoin="round"/>'
    '<polygon points="71,72 66,44 89,60" fill="#F7C5BE"/>'
    '<polygon points="152,78 160,34 125,58" fill="#F2B880" stroke="#8C6D53" stroke-width="2.5" stroke-linejoin="round"/>'
    '<polygon points="149,72 154,44 131,60" fill="#F7C5BE"/>'
    '<ellipse cx="110" cy="86" rx="48" ry="41" fill="#FBEAD6" stroke="#8C6D53" stroke-width="2.5"/>'
    '<path d="M103 48 L103 60 M110 46 L110 62 M117 48 L117 60" stroke="#D9965B" stroke-width="3" stroke-linecap="round"/>'
    '<path d="M64 82 L76 82 M64 90 L75 90 M144 82 L156 82 M145 90 L156 90" stroke="#D9965B" stroke-width="3" stroke-linecap="round"/>'
    '<path d="M84 84 Q92 74 100 84" stroke="#5A4636" stroke-width="3.2" stroke-linecap="round" fill="none"/>'
    '<path d="M120 84 Q128 74 136 84" stroke="#5A4636" stroke-width="3.2" stroke-linecap="round" fill="none"/>'
    '<ellipse cx="81" cy="95" rx="8" ry="5" fill="#F6A292" opacity="0.7"/>'
    '<ellipse cx="139" cy="95" rx="8" ry="5" fill="#F6A292" opacity="0.7"/>'
    '<polygon points="106,94 114,94 110,99" fill="#E88B84"/>'
    '<path d="M101 103 Q106 108 110 101 Q114 108 119 103" stroke="#5A4636" stroke-width="2.3" stroke-linecap="round" fill="none"/>'
    '<path d="M52 88 L76 92 M52 98 L76 97 M144 92 L168 88 M144 97 L168 98" stroke="#8C6D53" stroke-width="1.6" stroke-linecap="round"/>'
    '<path d="M84 122 Q110 132 136 122" stroke="#8FA882" stroke-width="8" stroke-linecap="round" fill="none"/>'
    '<polygon points="110,126 94,117 94,135" fill="#9DB391" stroke="#68805B" stroke-width="1.8"/>'
    '<polygon points="110,126 126,117 126,135" fill="#9DB391" stroke="#68805B" stroke-width="1.8"/>'
    '<circle cx="110" cy="126" r="5" fill="#8FA882" stroke="#68805B" stroke-width="1.8"/>'
    '<path d="M38 52 C38 46 30 46 30 53 C30 60 38 65 38 65 C38 65 46 60 46 53 C46 46 38 46 38 52 Z" fill="#F28D70"/>'
    '<path d="M180 42 C180 37 173 37 173 43 C173 49 180 53 180 53 C180 53 187 49 187 43 C187 37 180 37 180 42 Z" fill="#F28D70"/>'
)

KITTEN_CAUTIOUS_SVG = (
    '<ellipse cx="110" cy="184" rx="58" ry="12" fill="#E8DFCE"/>'
    '<path d="M74 166 Q58 148 76 136" stroke="#E5A972" stroke-width="13" stroke-linecap="round" fill="none"/>'
    '<ellipse cx="110" cy="144" rx="41" ry="38" fill="#F9E8D2" stroke="#8C6D53" stroke-width="2.5"/>'
    '<path d="M92 128 Q110 154 128 128" fill="#FFFDF9"/>'
    '<ellipse cx="94" cy="176" rx="11" ry="9" fill="#FFFDF9" stroke="#8C6D53" stroke-width="2.2"/>'
    '<ellipse cx="126" cy="176" rx="11" ry="9" fill="#FFFDF9" stroke="#8C6D53" stroke-width="2.2"/>'
    '<polygon points="68,80 58,38 94,58" fill="#F2B880" stroke="#8C6D53" stroke-width="2.5" stroke-linejoin="round"/>'
    '<polygon points="71,74 64,47 88,60" fill="#F7C5BE"/>'
    '<polygon points="152,80 162,38 126,58" fill="#F2B880" stroke="#8C6D53" stroke-width="2.5" stroke-linejoin="round"/>'
    '<polygon points="149,74 156,47 132,60" fill="#F7C5BE"/>'
    '<ellipse cx="110" cy="86" rx="48" ry="41" fill="#FBEAD6" stroke="#8C6D53" stroke-width="2.5"/>'
    '<path d="M103 48 L103 60 M110 46 L110 62 M117 48 L117 60" stroke="#D9965B" stroke-width="3" stroke-linecap="round"/>'
    '<circle cx="91" cy="84" r="9.5" fill="#5A4636"/>'
    '<circle cx="88" cy="81" r="3.2" fill="#FFFFFF"/>'
    '<circle cx="129" cy="84" r="9.5" fill="#5A4636"/>'
    '<circle cx="126" cy="81" r="3.2" fill="#FFFFFF"/>'
    '<ellipse cx="81" cy="96" rx="7" ry="4" fill="#F6A292" opacity="0.45"/>'
    '<ellipse cx="139" cy="96" rx="7" ry="4" fill="#F6A292" opacity="0.45"/>'
    '<polygon points="106,95 114,95 110,100" fill="#E88B84"/>'
    '<path d="M104 105 Q110 103 116 105" stroke="#5A4636" stroke-width="2.2" stroke-linecap="round" fill="none"/>'
    '<path d="M52 90 L76 93 M52 99 L76 98 M144 93 L168 90 M144 98 L168 99" stroke="#8C6D53" stroke-width="1.6" stroke-linecap="round"/>'
    '<path d="M84 122 Q110 132 136 122" stroke="#8FA882" stroke-width="8" stroke-linecap="round" fill="none"/>'
    '<polygon points="110,126 94,117 94,135" fill="#9DB391" stroke="#68805B" stroke-width="1.8"/>'
    '<polygon points="110,126 126,117 126,135" fill="#9DB391" stroke="#68805B" stroke-width="1.8"/>'
    '<circle cx="110" cy="126" r="5" fill="#8FA882" stroke="#68805B" stroke-width="1.8"/>'
)

KITTEN_SCARED_SVG = (
    '<ellipse cx="110" cy="184" rx="54" ry="11" fill="#E4DDD3"/>'
    '<ellipse cx="110" cy="150" rx="44" ry="33" fill="#F9E8D2" stroke="#8C6D53" stroke-width="2.5"/>'
    '<ellipse cx="94" cy="177" rx="11" ry="8" fill="#FFFDF9" stroke="#8C6D53" stroke-width="2.2"/>'
    '<ellipse cx="126" cy="177" rx="11" ry="8" fill="#FFFDF9" stroke="#8C6D53" stroke-width="2.2"/>'
    '<polygon points="66,90 36,78 78,66" fill="#F2B880" stroke="#8C6D53" stroke-width="2.5" stroke-linejoin="round"/>'
    '<polygon points="154,90 184,78 142,66" fill="#F2B880" stroke="#8C6D53" stroke-width="2.5" stroke-linejoin="round"/>'
    '<ellipse cx="110" cy="96" rx="49" ry="40" fill="#FBEAD6" stroke="#8C6D53" stroke-width="2.5"/>'
    '<path d="M82 74 L98 79 M138 74 L122 79" stroke="#5A4636" stroke-width="2.8" stroke-linecap="round"/>'
    '<circle cx="91" cy="91" r="11" fill="#FFFDF9" stroke="#5A4636" stroke-width="2"/>'
    '<circle cx="91" cy="91" r="4.5" fill="#3D2E22"/>'
    '<circle cx="129" cy="91" r="11" fill="#FFFDF9" stroke="#5A4636" stroke-width="2"/>'
    '<circle cx="129" cy="91" r="4.5" fill="#3D2E22"/>'
    '<polygon points="106,104 114,104 110,108" fill="#E88B84"/>'
    '<path d="M100 116 Q105 111 110 116 Q115 111 120 116" stroke="#5A4636" stroke-width="2.3" stroke-linecap="round" fill="none"/>'
    '<path d="M52 100 L76 100 M52 108 L76 105 M144 100 L168 100 M144 105 L168 108" stroke="#8C6D53" stroke-width="1.6" stroke-linecap="round"/>'
    '<path d="M84 130 Q110 138 136 130" stroke="#8FA882" stroke-width="8" stroke-linecap="round" fill="none"/>'
    '<polygon points="110,134 95,126 95,142" fill="#9DB391" stroke="#68805B" stroke-width="1.8"/>'
    '<polygon points="110,134 125,126 125,142" fill="#9DB391" stroke="#68805B" stroke-width="1.8"/>'
    '<path d="M166 48 C166 48 159 58 159 63 C159 67 162 70 166 70 C170 70 173 67 173 63 C173 58 166 48 166 48 Z" fill="#89C4E1"/>'
    '<path d="M44 56 L50 64 M40 66 L48 70" stroke="#D97154" stroke-width="2.4" stroke-linecap="round"/>'
)

PUPPY_HAPPY_SVG = (
    '<ellipse cx="110" cy="184" rx="60" ry="12" fill="#E8DFCE"/>'
    '<path d="M148 156 Q182 132 178 104" stroke="#DDA368" stroke-width="14" stroke-linecap="round" fill="none"/>'
    '<path d="M166 96 Q184 102 188 118" stroke="#F28D70" stroke-width="2.4" stroke-linecap="round" fill="none"/>'
    '<ellipse cx="110" cy="144" rx="43" ry="38" fill="#E8B882" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="110" cy="146" rx="22" ry="26" fill="#FDF3E4"/>'
    '<ellipse cx="92" cy="176" rx="13" ry="9" fill="#FDF3E4" stroke="#7A5638" stroke-width="2.2"/>'
    '<ellipse cx="128" cy="176" rx="13" ry="9" fill="#FDF3E4" stroke="#7A5638" stroke-width="2.2"/>'
    '<ellipse cx="64" cy="84" rx="16" ry="30" transform="rotate(18 64 84)" fill="#C68B53" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="156" cy="84" rx="16" ry="30" transform="rotate(-18 156 84)" fill="#C68B53" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="110" cy="84" rx="46" ry="41" fill="#F0C493" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="110" cy="99" rx="24" ry="18" fill="#FFF8EE"/>'
    '<path d="M84 78 Q92 68 100 78" stroke="#4D3624" stroke-width="3.2" stroke-linecap="round" fill="none"/>'
    '<path d="M120 78 Q128 68 136 78" stroke="#4D3624" stroke-width="3.2" stroke-linecap="round" fill="none"/>'
    '<ellipse cx="79" cy="88" rx="8" ry="5" fill="#F69D82" opacity="0.7"/>'
    '<ellipse cx="141" cy="88" rx="8" ry="5" fill="#F69D82" opacity="0.7"/>'
    '<ellipse cx="110" cy="93" rx="8" ry="6" fill="#4D3624"/>'
    '<path d="M98 103 Q110 114 122 103" stroke="#4D3624" stroke-width="2.4" stroke-linecap="round" fill="none"/>'
    '<path d="M105 107 Q110 118 115 107" fill="#F28D70" stroke="#7A5638" stroke-width="1.6"/>'
    '<polygon points="82,122 138,122 110,145" fill="#F28D70" stroke="#B8563B" stroke-width="2"/>'
    '<path d="M38 48 C38 42 30 42 30 49 C30 56 38 61 38 61 C38 61 46 56 46 49 C46 42 38 42 38 48 Z" fill="#F28D70"/>'
)

PUPPY_CAUTIOUS_SVG = (
    '<ellipse cx="110" cy="184" rx="58" ry="12" fill="#E8DFCE"/>'
    '<ellipse cx="110" cy="145" rx="42" ry="37" fill="#E8B882" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="110" cy="147" rx="21" ry="25" fill="#FDF3E4"/>'
    '<ellipse cx="93" cy="176" rx="12" ry="9" fill="#FDF3E4" stroke="#7A5638" stroke-width="2.2"/>'
    '<ellipse cx="127" cy="176" rx="12" ry="9" fill="#FDF3E4" stroke="#7A5638" stroke-width="2.2"/>'
    '<ellipse cx="64" cy="88" rx="15" ry="29" transform="rotate(10 64 88)" fill="#C68B53" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="156" cy="88" rx="15" ry="29" transform="rotate(-10 156 88)" fill="#C68B53" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="110" cy="85" rx="46" ry="41" fill="#F0C493" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="110" cy="100" rx="24" ry="18" fill="#FFF8EE"/>'
    '<circle cx="91" cy="79" r="9" fill="#4D3624"/>'
    '<circle cx="88" cy="76" r="3" fill="#FFFFFF"/>'
    '<circle cx="129" cy="79" r="9" fill="#4D3624"/>'
    '<circle cx="126" cy="76" r="3" fill="#FFFFFF"/>'
    '<ellipse cx="110" cy="94" rx="8" ry="6" fill="#4D3624"/>'
    '<path d="M102 106 Q110 104 118 106" stroke="#4D3624" stroke-width="2.2" stroke-linecap="round" fill="none"/>'
    '<polygon points="82,123 138,123 110,145" fill="#F28D70" stroke="#B8563B" stroke-width="2"/>'
)

PUPPY_SCARED_SVG = (
    '<ellipse cx="110" cy="184" rx="54" ry="11" fill="#E4DDD3"/>'
    '<ellipse cx="110" cy="150" rx="44" ry="33" fill="#E8B882" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="94" cy="177" rx="12" ry="8" fill="#FDF3E4" stroke="#7A5638" stroke-width="2.2"/>'
    '<ellipse cx="126" cy="177" rx="12" ry="8" fill="#FDF3E4" stroke="#7A5638" stroke-width="2.2"/>'
    '<ellipse cx="62" cy="106" rx="14" ry="28" transform="rotate(28 62 106)" fill="#C68B53" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="158" cy="106" rx="14" ry="28" transform="rotate(-28 158 106)" fill="#C68B53" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="110" cy="94" rx="47" ry="40" fill="#F0C493" stroke="#7A5638" stroke-width="2.5"/>'
    '<ellipse cx="110" cy="108" rx="24" ry="17" fill="#FFF8EE"/>'
    '<path d="M82 74 L98 79 M138 74 L122 79" stroke="#4D3624" stroke-width="2.8" stroke-linecap="round"/>'
    '<circle cx="91" cy="88" r="10.5" fill="#FFFDF9" stroke="#4D3624" stroke-width="2"/>'
    '<circle cx="91" cy="88" r="4.5" fill="#3A2718"/>'
    '<circle cx="129" cy="88" r="10.5" fill="#FFFDF9" stroke="#4D3624" stroke-width="2"/>'
    '<circle cx="129" cy="88" r="4.5" fill="#3A2718"/>'
    '<ellipse cx="110" cy="102" rx="8" ry="6" fill="#4D3624"/>'
    '<path d="M100 115 Q110 109 120 115" stroke="#4D3624" stroke-width="2.3" stroke-linecap="round" fill="none"/>'
    '<polygon points="84,130 136,130 110,149" fill="#F28D70" stroke="#B8563B" stroke-width="2"/>'
    '<path d="M166 52 C166 52 159 62 159 67 C159 71 162 74 166 74 C170 74 173 71 173 67 C173 62 166 52 166 52 Z" fill="#89C4E1"/>'
)

PET_EMOTION_STICKERS = {
    ("kitten", "happy"): get_sticker_html("kitten_happy", "emotion-img anim-happy", "Радостный котёнок", KITTEN_HAPPY_SVG, 220, 200),
    ("kitten", "cautious"): get_sticker_html("kitten_cautious", "emotion-img anim-cautious", "Осторожный котёнок", KITTEN_CAUTIOUS_SVG, 220, 200),
    ("kitten", "scared"): get_sticker_html("kitten_scared", "emotion-img anim-scared", "Напуганный котёнок", KITTEN_SCARED_SVG, 220, 200),
    ("puppy", "happy"): get_sticker_html("puppy_happy", "emotion-img anim-happy", "Радостный щенок", PUPPY_HAPPY_SVG, 220, 200),
    ("puppy", "cautious"): get_sticker_html("puppy_cautious", "emotion-img anim-cautious", "Осторожный щенок", PUPPY_CAUTIOUS_SVG, 220, 200),
    ("puppy", "scared"): get_sticker_html("puppy_scared", "emotion-img anim-scared", "Напуганный щенок", PUPPY_SCARED_SVG, 220, 200),
}

# --- СТИЛИ, ПАЛИТРА, ДОРОЖКА ИЗ ЛАПОК И АДАПТАЦИЯ ПОД ПК И ТЕЛЕФОНЫ ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Comfortaa:wght@600;700&family=Nunito:wght@400;600;700;800&display=swap');

    footer {visibility: hidden !important;}
    [data-testid="stDeployButton"] {display: none !important;}

    html, body, [class*="css"] {
        font-family: 'Nunito', sans-serif;
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
        overflow-x: hidden !important;
        max-width: 100vw !important;
    }

    [data-testid="stAppViewContainer"], .stApp {
        background-color: #FFFDF7;
        background-image:
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='1440' height='560' viewBox='0 0 1440 560'%3E%3Cg fill='%238FA882' fill-opacity='0.34'%3E%3Cg transform='translate(55, 65) rotate(-16)'%3E%3Cellipse cx='24' cy='32' rx='10' ry='8'/%3E%3Ccircle cx='12' cy='20' r='4.2'/%3E%3Ccircle cx='20' cy='14' r='4.5'/%3E%3Ccircle cx='28' cy='14' r='4.5'/%3E%3Ccircle cx='36' cy='20' r='4.2'/%3E%3C/g%3E%3Cg transform='translate(105, 195) rotate(14)'%3E%3Cellipse cx='24' cy='32' rx='10' ry='8'/%3E%3Ccircle cx='12' cy='20' r='4.2'/%3E%3Ccircle cx='20' cy='14' r='4.5'/%3E%3Ccircle cx='28' cy='14' r='4.5'/%3E%3Ccircle cx='36' cy='20' r='4.2'/%3E%3C/g%3E%3Cg transform='translate(1310, 120) rotate(-14)'%3E%3Cellipse cx='24' cy='32' rx='10' ry='8'/%3E%3Ccircle cx='12' cy='20' r='4.2'/%3E%3Ccircle cx='20' cy='14' r='4.5'/%3E%3Ccircle cx='28' cy='14' r='4.5'/%3E%3Ccircle cx='36' cy='20' r='4.2'/%3E%3C/g%3E%3Cg transform='translate(1355, 390) rotate(16)'%3E%3Cellipse cx='24' cy='32' rx='10' ry='8'/%3E%3Ccircle cx='12' cy='20' r='4.2'/%3E%3Ccircle cx='20' cy='14' r='4.5'/%3E%3Ccircle cx='28' cy='14' r='4.5'/%3E%3Ccircle cx='36' cy='20' r='4.2'/%3E%3C/g%3E%3C/g%3E%3Cg fill='%23F28D70' fill-opacity='0.34'%3E%3Cg transform='translate(52, 335) rotate(-15)'%3E%3Cellipse cx='24' cy='32' rx='10' ry='8'/%3E%3Ccircle cx='12' cy='20' r='4.2'/%3E%3Ccircle cx='20' cy='14' r='4.5'/%3E%3Ccircle cx='28' cy='14' r='4.5'/%3E%3Ccircle cx='36' cy='20' r='4.2'/%3E%3C/g%3E%3Cg transform='translate(102, 465) rotate(15)'%3E%3Cellipse cx='24' cy='32' rx='10' ry='8'/%3E%3Ccircle cx='12' cy='20' r='4.2'/%3E%3Ccircle cx='20' cy='14' r='4.5'/%3E%3Ccircle cx='28' cy='14' r='4.5'/%3E%3Ccircle cx='36' cy='20' r='4.2'/%3E%3C/g%3E%3Cg transform='translate(1355, 255) rotate(14)'%3E%3Cellipse cx='24' cy='32' rx='10' ry='8'/%3E%3Ccircle cx='12' cy='20' r='4.2'/%3E%3Ccircle cx='20' cy='14' r='4.5'/%3E%3Ccircle cx='28' cy='14' r='4.5'/%3E%3Ccircle cx='36' cy='20' r='4.2'/%3E%3C/g%3E%3Cg transform='translate(1308, 515) rotate(-14)'%3E%3Cellipse cx='24' cy='32' rx='10' ry='8'/%3E%3Ccircle cx='12' cy='20' r='4.2'/%3E%3Ccircle cx='20' cy='14' r='4.5'/%3E%3Ccircle cx='28' cy='14' r='4.5'/%3E%3Ccircle cx='36' cy='20' r='4.2'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E"),
            linear-gradient(135deg, rgba(157, 179, 145, 0.22) 0%, rgba(246, 157, 130, 0.18) 50%, rgba(252, 226, 156, 0.28) 100%);
        background-repeat: repeat-y, no-repeat;
        background-position: center top, center top;
        background-size: 1440px 560px, cover;
        background-attachment: local, fixed;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    .block-container {
        padding-top: 2.3rem !important;
        padding-bottom: 3.5rem !important;
        max-width: 1120px;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #F4F7F1 0%, #FFF4EF 52%, #FFFBE8 100%);
        border-right: 1px solid #E5DEC9;
    }
    .sidebar-brand {
        background: linear-gradient(125deg, #7D9970 0%, #E8866A 58%, #E5B95C 100%);
        padding: 1.15rem 1.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 8px 20px rgba(232, 134, 106, 0.22);
    }
    .sidebar-brand-title {
        font-family: 'Comfortaa', cursive, sans-serif;
        font-weight: 700;
        font-size: 1.45rem;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        letter-spacing: 0.3px;
    }
    .sidebar-brand-title .logo-paw {
        width: 0.85em;
        height: 0.85em;
        margin: 0 1px;
        filter: drop-shadow(0 1px 3px rgba(0,0,0,0.18));
    }
    .sidebar-brand p {
        color: rgba(255,255,255,0.95);
        margin: 5px 0 0 0;
        font-size: 0.83rem;
    }

    @keyframes floatGentle {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-6px); }
    }
    @keyframes swingCat {
        0%, 100% { transform: rotate(0deg); }
        50% { transform: rotate(3.5deg); }
    }
    @keyframes happyBounce {
        0%, 100% { transform: translateY(0px) scale(1); }
        45% { transform: translateY(-8px) scale(1.04); }
    }
    @keyframes cautiousTilt {
        0%, 100% { transform: rotate(0deg); }
        50% { transform: rotate(-2.5deg); }
    }
    @keyframes scaredShiver {
        0%, 100% { transform: translateX(0px) scale(0.96); }
        25% { transform: translateX(-3px) scale(0.96); }
        75% { transform: translateX(3px) scale(0.96); }
    }

    .split-hero {
        position: relative;
        display: flex;
        flex-wrap: wrap;
        border-radius: 28px;
        overflow: visible;
        margin-bottom: 1.8rem;
        box-shadow: 0 18px 40px rgba(133, 145, 114, 0.22);
        border: 2.5px solid #FFFFFF;
        background: #FFFDF8;
        box-sizing: border-box;
    }
    .split-hero-left {
        flex: 1.25 1 420px;
        background: linear-gradient(135deg, #8DA680 0%, #B4C19B 45%, #F29B7E 100%);
        padding: 2.7rem 2.4rem;
        color: #FFFFFF;
        display: flex;
        flex-direction: column;
        justify-content: center;
        border-radius: 25px 0 0 25px;
        box-sizing: border-box;
        min-width: 0;
    }
    .split-hero-right {
        flex: 1 1 340px;
        background: linear-gradient(145deg, #FFF8E3 0%, #FCE29C 55%, #FDE5D9 100%);
        padding: 1.2rem 1.8rem 0.8rem 1.2rem;
        display: flex;
        align-items: flex-end;
        justify-content: center;
        position: relative;
        min-height: 275px;
        border-left: 2px dashed rgba(217, 166, 94, 0.5);
        border-radius: 0 25px 25px 0;
        box-sizing: border-box;
        min-width: 0;
    }
    @media (max-width: 820px) {
        .split-hero-left { border-radius: 25px 25px 0 0; }
        .split-hero-right { border-radius: 0 0 25px 25px; border-left: none; border-top: 2px dashed rgba(217, 166, 94, 0.5); }
    }

    .hero-pill {
        display: inline-block;
        width: fit-content;
        max-width: 100%;
        background: rgba(255, 255, 255, 0.25);
        backdrop-filter: blur(6px);
        border: 1px solid rgba(255, 255, 255, 0.45);
        padding: 6px 15px;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 700;
        margin-bottom: 0.9rem;
        box-sizing: border-box;
    }
    .hero-logo-title {
        font-family: 'Comfortaa', cursive, sans-serif !important;
        color: #FFFFFF !important;
        font-size: 3.35rem !important;
        font-weight: 700 !important;
        margin: 0 0 0.65rem 0 !important;
        text-shadow: 0 4px 14px rgba(68, 52, 38, 0.22);
        letter-spacing: 0.5px;
        display: flex;
        align-items: baseline;
        white-space: nowrap;
        line-height: 1.1;
    }
    .hero-logo-title .logo-paw {
        width: 0.78em;
        height: 0.78em;
        margin: 0 2px;
        transform: translateY(0.06em);
        filter: drop-shadow(0 3px 8px rgba(68, 52, 38, 0.22));
    }
    .hero-subtitle {
        color: rgba(255, 255, 255, 0.98);
        font-size: 1.06rem;
        line-height: 1.55;
        margin: 0 0 1.2rem 0;
        text-shadow: 0 1px 6px rgba(68, 52, 38, 0.16);
    }
    .hero-tags-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .hero-mini-tag {
        background: rgba(255, 253, 248, 0.94);
        color: #4E6B41;
        font-size: 0.82rem;
        font-weight: 700;
        padding: 5px 12px;
        border-radius: 12px;
        box-shadow: 0 3px 8px rgba(0, 0, 0, 0.08);
    }

    .banner-duo-sticker {
        width: 305px;
        max-width: 95%;
        height: auto;
        filter: drop-shadow(0 8px 16px rgba(110, 88, 62, 0.22));
        animation: floatGentle 4.8s ease-in-out infinite;
        transition: transform 0.3s ease;
    }
    .banner-duo-sticker:hover {
        transform: scale(1.04);
    }
    .hanging-cat-sticker {
        position: absolute;
        right: -86px;
        top: 22px;
        width: 112px;
        height: auto;
        z-index: 25;
        transform-origin: 12px 55px;
        filter: drop-shadow(0 6px 14px rgba(95, 75, 55, 0.24));
        animation: swingCat 4.2s ease-in-out infinite;
        transition: transform 0.3s ease;
    }
    .hanging-cat-sticker:hover {
        transform: rotate(6deg) scale(1.05);
    }
    @media (max-width: 1050px) {
        .hanging-cat-sticker {
            right: -12px;
            width: 82px;
        }
    }
    .sparkle-badge {
        position: absolute;
        color: #E59838;
        font-size: 1.3rem;
        font-weight: 800;
        user-select: none;
    }

    .reveal-card {
        transition: opacity 0.65s cubic-bezier(0.22, 1, 0.36, 1),
                    transform 0.65s cubic-bezier(0.22, 1, 0.36, 1),
                    box-shadow 0.3s ease;
    }
    .reveal-card.scroll-hidden {
        opacity: 0;
        transform: translateY(36px) scale(0.97);
    }
    .reveal-card.scroll-visible {
        opacity: 1;
        transform: translateY(0) scale(1);
    }
    .reveal-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 14px 28px rgba(125, 153, 112, 0.16);
    }

    .about-box {
        position: relative;
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 1.6rem 2rem;
        border: 1.5px solid #DCE6D5;
        border-left: 6px solid #9DB391;
        box-shadow: 0 6px 20px rgba(114, 143, 100, 0.08);
        margin-bottom: 2.6rem;
    }
    .about-box h3 {
        font-family: 'Comfortaa', cursive, sans-serif;
        color: #5B784E;
        margin-top: 0;
        margin-bottom: 0.55rem;
        font-size: 1.28rem;
    }
    .about-box p {
        color: #3B3A36;
        font-size: 1.02rem;
        line-height: 1.65;
        margin: 0;
    }

    .feature-table-card {
        position: relative;
        overflow: visible;
        background: rgba(255, 255, 255, 0.96);
        border-radius: 20px;
        padding: 1.65rem 1.6rem 1.5rem 1.6rem;
        border: 1.5px solid #EAE4D7;
        box-shadow: 0 8px 22px rgba(120, 105, 85, 0.06);
        height: 100%;
        margin-top: 44px;
        margin-bottom: 0.6rem;
    }
    .card-peeker-sticker {
        position: absolute;
        top: -66px;
        right: 22px;
        width: 118px;
        height: auto;
        z-index: 15;
        filter: drop-shadow(0 4px 10px rgba(90, 75, 55, 0.18));
        transition: transform 0.3s ease;
    }
    .card-peeker-sticker.flip-x {
        transform: scaleX(-1);
    }
    .feature-table-card:hover .card-peeker-sticker {
        transform: translateY(-4px) scale(1.05);
    }
    .feature-table-card:hover .card-peeker-sticker.flip-x {
        transform: scaleX(-1) translateY(-4px) scale(1.05);
    }

    .feature-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 10px;
        font-size: 0.79rem;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }
    .feature-table-card h4 {
        font-family: 'Comfortaa', cursive, sans-serif;
        color: #2E352B;
        margin: 0 0 0.6rem 0;
        font-size: 1.12rem;
    }
    .feature-table-card p {
        color: #4D4B45;
        font-size: 0.94rem;
        line-height: 1.55;
        margin: 0 0 0.85rem 0;
    }
    .feature-specs {
        background: #FAF8F2;
        border-radius: 12px;
        padding: 0.7rem 0.9rem;
        font-size: 0.84rem;
        color: #3F3D38;
        border: 1px solid #EFE9D8;
    }

    .place-card {
        background: rgba(255, 255, 255, 0.96);
        border-radius: 18px;
        padding: 1.35rem 1.55rem;
        border: 1px solid #EAE4D7;
        box-shadow: 0 6px 16px rgba(120, 105, 85, 0.05);
        margin-bottom: 1rem;
    }
    .place-type-clinic {
        display: inline-block;
        background: #EBF2E7;
        color: #4E6B41;
        font-size: 0.79rem;
        font-weight: 700;
        padding: 4px 11px;
        border-radius: 9px;
        margin-bottom: 0.45rem;
    }
    .place-type-shelter {
        display: inline-block;
        background: #FDECE6;
        color: #BD593D;
        font-size: 0.79rem;
        font-weight: 700;
        padding: 4px 11px;
        border-radius: 9px;
        margin-bottom: 0.45rem;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #EC8B6E 0%, #D97154 100%);
        color: white;
        border-radius: 12px;
        padding: 0.58rem 1.3rem;
        font-weight: 700;
        border: none;
        box-shadow: 0 5px 14px rgba(217, 113, 84, 0.25);
    }
    .stButton > button[kind="secondary"] {
        background-color: rgba(255, 255, 255, 0.94);
        border: 1.5px solid #CBD8C3;
        color: #4A633F;
        border-radius: 12px;
        font-weight: 700;
    }
    .empty-state {
        text-align: center;
        padding: 2.5rem 1rem;
        color: #6B6860;
    }
    .empty-state-icon {
        font-size: 2.5rem;
        margin-bottom: 0.6rem;
    }
    .food-card {
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid #EAE4D7;
        border-left: 6px solid #9DB391;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .food-tag {
        display: inline-block;
        background: #FEF5DC;
        color: #8F6914;
        font-size: 0.79rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 12px;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .trust-banner {
        background: linear-gradient(135deg, #F2F7EF 0%, #FFF7E2 100%);
        border: 1.5px solid #D3E0CB;
        border-radius: 16px;
        padding: 1rem 1.3rem;
        margin-bottom: 1rem;
    }

    /* --- СЦЕНА С ЭМОЦИЯМИ ПИТОМЦА В ИГРЕ --- */
    .emotion-stage {
        border-radius: 18px;
        padding: 1rem 1rem 0.85rem 1rem;
        text-align: center;
        margin-bottom: 0.85rem;
        border: 1.5px solid #EFE7D6;
        transition: background 0.4s ease, border-color 0.4s ease;
    }
    .emotion-stage.stage-happy {
        background: radial-gradient(circle at center, #FFFDF5 0%, #EBF5E5 100%);
        border-color: #B4CCA7;
    }
    .emotion-stage.stage-cautious {
        background: radial-gradient(circle at center, #FFFDF8 0%, #FFF6DF 100%);
        border-color: #EAD7A8;
    }
    .emotion-stage.stage-scared {
        background: radial-gradient(circle at center, #FFFBF8 0%, #FCEAE4 100%);
        border-color: #E8B4A2;
    }
    .emotion-img {
        width: 175px;
        max-width: 78%;
        height: auto;
        display: inline-block;
        filter: drop-shadow(0 6px 12px rgba(95, 78, 58, 0.16));
    }
    .anim-happy {
        animation: happyBounce 2.2s ease-in-out infinite;
    }
    .anim-cautious {
        animation: cautiousTilt 3.4s ease-in-out infinite;
    }
    .anim-scared {
        animation: scaredShiver 0.55s ease-in-out infinite;
    }
    .emotion-pill {
        display: inline-block;
        margin-top: 0.45rem;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .pill-happy {
        background: #E2F0DA;
        color: #466639;
    }
    .pill-cautious {
        background: #FDF0CE;
        color: #8A6514;
    }
    .pill-scared {
        background: #FBE0D7;
        color: #B34D32;
    }

    .pet-speech {
        background: #FFF9E6;
        border: 1px solid #F7DF9B;
        border-left: 5px solid #F69D82;
        border-radius: 14px;
        padding: 1.05rem 1.25rem;
        margin-top: 0.5rem;
        color: #2E2D29;
        line-height: 1.55;
    }
    .diploma-card {
        background: linear-gradient(135deg, #FCE29C 0%, #FDECE6 52%, #EBF2E7 100%);
        border: 2px solid #9DB391;
        border-radius: 18px;
        padding: 1.5rem 1.4rem;
        text-align: center;
        margin-top: 0.4rem;
    }
    .diploma-card.cautious {
        background: linear-gradient(135deg, #FFF7E2 0%, #F4EFE6 100%);
        border: 2px solid #D9B872;
    }
    .diploma-card.scared {
        background: linear-gradient(135deg, #FDECE6 0%, #FFF8F2 100%);
        border: 2px solid #E5987E;
    }

    /* --- АДАПТАЦИЯ ПОД СМАРТФОНЫ --- */
    @media (max-width: 640px) {
        .block-container {
            padding-top: 1.5rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-bottom: 2.5rem !important;
        }
        .split-hero {
            border-radius: 22px;
            margin-bottom: 1.35rem;
        }
        .split-hero-left {
            flex: 1 1 100%;
            padding: 1.45rem 1.15rem 1.25rem 1.15rem;
            border-radius: 20px 20px 0 0;
        }
        .split-hero-right {
            flex: 1 1 100%;
            min-height: 185px;
            padding: 0.9rem 1rem 0.5rem 1rem;
            border-radius: 0 0 20px 20px;
        }
        .hero-pill {
            font-size: 0.72rem;
            padding: 5px 10px;
            max-width: calc(100% - 58px);
            line-height: 1.35;
            margin-bottom: 0.7rem;
        }
        .hero-logo-title {
            font-size: 2.15rem !important;
            white-space: nowrap;
            margin-bottom: 0.55rem !important;
        }
        .hero-subtitle {
            font-size: 0.93rem;
            line-height: 1.48;
            margin-bottom: 0.95rem;
        }
        .hero-tags-row {
            gap: 6px;
        }
        .hero-mini-tag {
            font-size: 0.75rem;
            padding: 4px 9px;
            border-radius: 10px;
        }
        .hanging-cat-sticker {
            right: -6px;
            top: 8px;
            width: 64px;
        }
        .banner-duo-sticker {
            width: 220px;
        }
        .about-box {
            padding: 1.2rem 1.15rem;
            border-radius: 16px;
            margin-bottom: 1.8rem;
        }
        .about-box h3 {
            font-size: 1.12rem;
        }
        .about-box p {
            font-size: 0.93rem;
            line-height: 1.55;
        }
        .feature-table-card {
            margin-top: 38px;
            padding: 1.25rem 1.15rem 1.15rem 1.15rem;
            border-radius: 16px;
        }
        .card-peeker-sticker {
            width: 88px;
            top: -50px;
            right: 14px;
        }
        .feature-table-card h4 {
            font-size: 1.02rem;
        }
        .feature-table-card p {
            font-size: 0.89rem;
        }
        .place-card, .food-card, .trust-banner {
            padding: 1rem 1.05rem;
        }
        .emotion-img {
            width: 140px;
        }
        .diploma-card {
            padding: 1.2rem 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# --- ФУНКЦИИ ИИ И ДАННЫХ ---
def encode_image(uploaded_file):
    img = Image.open(uploaded_file).convert("RGB")
    img.thumbnail((800, 800))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

@st.cache_data(ttl=3600)
def get_available_models(api_key):
    preferred = ["gemini-3.8-flash"]
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        resp = requests.get(url, timeout=6)
        if resp.status_code == 200:
            found = []
            for m in resp.json().get("models", []):
                name = m.get("name", "").replace("models/", "")
                methods = m.get("supportedGenerationMethods", [])
                if "generateContent" in methods:
                    lower = name.lower()
                    if any(k in lower for k in ["gemini", "gemma-3"]):
                        if not any(bad in lower for bad in ["embedding", "tts", "audio", "imagen", "veo", "aqa"]):
                            if name not in preferred:
                                found.append(name)
            found.sort(key=lambda x: (0 if "flash" in x else 1 if "pro" in x else 2 if "27b" in x else 3, x))
            return preferred + found
    except Exception:
        pass
    return preferred

def ask_gemini(prompt, uploaded_file=None):
    try:
        api_key = st.secrets["GEMINI_API_KEY"].strip()
    except Exception:
        raise RuntimeError("Не найден GEMINI_API_KEY в настройках Secrets.")

    parts = [{"text": prompt}]
    if uploaded_file is not None:
        parts.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": encode_image(uploaded_file)
            }
        })

    payload = {"contents": [{"parts": parts}]}
    models = get_available_models(api_key)
    statuses = []

    for model_name in models[:6]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            resp = requests.post(url, json=payload, timeout=18)
            if resp.status_code == 200:
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]
            if resp.status_code == 403:
                raise RuntimeError("Ошибка доступа API-ключа (403). Проверьте ключ в настройках Secrets.")
            statuses.append(f"{model_name}:{resp.status_code}")
        except requests.exceptions.Timeout:
            statuses.append(f"{model_name}:timeout")

    raise RuntimeError(f"Серверы Google ИИ сейчас перегружены ({', '.join(statuses)}). Попробуйте через минуту.")

DEFAULT_FOODS = [
    {"Название": "Pro Plan Kitten Курица", "Вид": "Кошка", "Возраст_код": 0, "Гипоаллергенный": 0, "Цена_тг": 11500, "Описание": "Рацион для котят до 1 года с комплексом Optistart для крепкого иммунитета."},
    {"Название": "Royal Canin Kitten", "Вид": "Кошка", "Возраст_код": 0, "Гипоаллергенный": 0, "Цена_тг": 13800, "Описание": "Сбалансированный корм для гармоничного роста и здорового пищеварения котят."},
    {"Название": "Brit Care Kitten Gentle Digestion", "Вид": "Кошка", "Возраст_код": 0, "Гипоаллергенный": 1, "Цена_тг": 14500, "Описание": "Гипоаллергенный беззерновой корм с индейкой и лососем для котят."},
    {"Название": "Monge Kitten Rich in Chicken", "Вид": "Кошка", "Возраст_код": 0, "Гипоаллергенный": 0, "Цена_тг": 12200, "Описание": "Итальянский корм с пребиотиками XOS для чувствительного ЖКТ котят."},
    {"Название": "Grandorf Kitten Lamb & Rice", "Вид": "Кошка", "Возраст_код": 0, "Гипоаллергенный": 1, "Цена_тг": 16800, "Описание": "Холистик-рацион с ягнёнком и рисом для котят с чувствительным пищеварением."},
    {"Название": "Hill's Science Plan Kitten", "Вид": "Кошка", "Возраст_код": 0, "Гипоаллергенный": 0, "Цена_тг": 15200, "Описание": "Поддержка развития мозга и зрения благодаря ДГК из рыбьего жира."},
    {"Название": "Farmina N&D Prime Kitten", "Вид": "Кошка", "Возраст_код": 0, "Гипоаллергенный": 1, "Цена_тг": 19500, "Описание": "Беззерновой холистик с курицей и гранатом для активного роста."},
    {"Название": "Whiskas Подушечки для котят", "Вид": "Кошка", "Возраст_код": 0, "Гипоаллергенный": 0, "Цена_тг": 3600, "Описание": "Доступный базовый рацион для котят от 2 до 12 месяцев."},
    {"Название": "Monge Cat Hypoallergenic", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 16000, "Описание": "Диетический ветеринарный корм при пищевой непереносимости и дерматитах."},
    {"Название": "Royal Canin Sensible 33", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 14900, "Описание": "Для взрослых кошек с чувствительной пищеварительной системой."},
    {"Название": "Pro Plan Delicate Индейка", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 13200, "Описание": "Полнорационный корм для кошек с чувствительным пищеварением и кожей."},
    {"Название": "Brit Care Cat Sensitive Insect", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 15400, "Описание": "Гипоаллергенная формула на основе белка насекомых и сельди."},
    {"Название": "Grandorf Duck & Rice Adult", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 17500, "Описание": "Гипоаллергенный холистик с уткой и бурым рисом для взрослых кошек."},
    {"Название": "Acana Homestead Harvest", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 21000, "Описание": "Высокобелковый беззерновой рацион из мяса птицы свободного выгула."},
    {"Название": "Farmina N&D Quinoa Skin & Coat", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 20500, "Описание": "Специализированный рацион с перепелом и киноа при кожных аллергиях."},
    {"Название": "Purina ONE Sterilized", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 6800, "Описание": "Повседневный рацион для стерилизованных кошек с контролем веса."},
    {"Название": "Royal Canin Sterilised 37", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 13500, "Описание": "Поддержание оптимального веса и здоровья мочевыводящей системы."},
    {"Название": "Sirius Adult Мясной рацион", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 5900, "Описание": "Сбалансированный корм премиум-класса для взрослых домашних кошек."},
    {"Название": "Felix Двойная вкуснятина", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 4300, "Описание": "Популярный доступный корм для взрослого повседневного кормления."},
    {"Название": "Whiskas Вкусные подушечки", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 3800, "Описание": "Бюджетный повседневный корм для взрослых домашних и приютских кошек."},
    {"Название": "Kitekat Мясной пир", "Вид": "Кошка", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 3200, "Описание": "Экономичный базовый рацион для массового содержания в приютах."},
    {"Название": "Grandorf Senior Holistic", "Вид": "Кошка", "Возраст_код": 2, "Гипоаллергенный": 1, "Цена_тг": 19000, "Описание": "Холистик-корм для пожилых кошек (7+) с защитой почек и суставов."},
    {"Название": "Royal Canin Ageing 12+", "Вид": "Кошка", "Возраст_код": 2, "Гипоаллергенный": 0, "Цена_тг": 15600, "Описание": "Рацион со сниженным содержанием фосфора для кошек старше 12 лет."},
    {"Название": "Pro Plan Vital Functions 7+", "Вид": "Кошка", "Возраст_код": 2, "Гипоаллергенный": 0, "Цена_тг": 13900, "Описание": "Поддержка когнитивных функций, почек и иммунитета пожилых кошек."},
    {"Название": "Brit Care Cat Senior Weight Control", "Вид": "Кошка", "Возраст_код": 2, "Гипоаллергенный": 1, "Цена_тг": 14800, "Описание": "Гипоаллергенный беззерновой рацион с индейкой для возрастных кошек."},
    {"Название": "Hill's Science Plan Mature Adult 7+", "Вид": "Кошка", "Возраст_код": 2, "Гипоаллергенный": 0, "Цена_тг": 16200, "Описание": "Поддержка жизненной энергии, сердца и почек у кошек старше 7 лет."},
    {"Название": "Monge Cat Senior", "Вид": "Кошка", "Возраст_код": 2, "Гипоаллергенный": 0, "Цена_тг": 12800, "Описание": "Легкоусвояемый корм с L-карнитином для поддержания активности в зрелом возрасте."},
    {"Название": "Brit Care Puppy Lamb & Rice", "Вид": "Собака", "Возраст_код": 0, "Гипоаллергенный": 1, "Цена_тг": 14000, "Описание": "Гипоаллергенный рацион с ягнёнком и рисом для здорового роста щенков."},
    {"Название": "Royal Canin Medium Puppy", "Вид": "Собака", "Возраст_код": 0, "Гипоаллергенный": 0, "Цена_тг": 15500, "Описание": "Поддержка естественного иммунитета и интенсивного роста щенков."},
    {"Название": "Pro Plan Medium Puppy Sensitive", "Вид": "Собака", "Возраст_код": 0, "Гипоаллергенный": 1, "Цена_тг": 16200, "Описание": "Рацион с лососем для щенков с чувствительной кожей и пищеварением."},
    {"Название": "Grandorf Puppy Lamb & Rice", "Вид": "Собака", "Возраст_код": 0, "Гипоаллергенный": 1, "Цена_тг": 18900, "Описание": "Холистик-корм без курицы и пшеницы для щенков всех пород."},
    {"Название": "Monge All Breeds Puppy Lamb", "Вид": "Собака", "Возраст_код": 0, "Гипоаллергенный": 1, "Цена_тг": 14700, "Описание": "Монобелковый гипоаллергенный рацион с ягнёнком и рисом для щенков."},
    {"Название": "Acana Puppy & Junior", "Вид": "Собака", "Возраст_код": 0, "Гипоаллергенный": 1, "Цена_тг": 21500, "Описание": "Биологически соответствующий корм с высоким содержанием мяса для щенков."},
    {"Название": "Sirius Для щенков с курицей", "Вид": "Собака", "Возраст_код": 0, "Гипоаллергенный": 0, "Цена_тг": 6500, "Описание": "Доступный премиум-рацион с комплексом витаминов для щенков."},
    {"Название": "Pedigree Для щенков всех пород", "Вид": "Собака", "Возраст_код": 0, "Гипоаллергенный": 0, "Цена_тг": 4500, "Описание": "Бюджетный базовый рацион для щенков в приютах."},
    {"Название": "Royal Canin Sensitive Skin", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 18500, "Описание": "Специализированный корм для собак с чувствительной кожей и аллергией."},
    {"Название": "Brit Care Adult Medium Lamb", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 14500, "Описание": "Гипоаллергенная формула с ягнёнком для предотвращения пищевой непереносимости."},
    {"Название": "Monge Hypoallergenic Salmon", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 17800, "Описание": "Диетический корм на основе лосося при кожном зуде и дерматитах."},
    {"Название": "Grandorf White Fish & Rice", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 19800, "Описание": "Гипоаллергенный холистик с белой морской рыбой для собак-аллергиков."},
    {"Название": "Farmina N&D Quinoa Skin & Coat", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 21200, "Описание": "Ветеринарная линейка с олениной и киноа при пищевой аллергии."},
    {"Название": "Pro Plan Sensitive Digestion", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 1, "Цена_тг": 16400, "Описание": "Корм с ягнёнком и пребиотиками для баланса микрофлоры кишечника."},
    {"Название": "Purina ONE Adult", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 7500, "Описание": "Сбалансированный повседневный рацион для поддержания иммунитета и активности."},
    {"Название": "Royal Canin Medium Adult", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 14900, "Описание": "Полнорационный корм для поддержания мышечной массы и энергии."},
    {"Название": "Sirius Adult Говядина и овощи", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 6800, "Описание": "Надёжный повседневный корм премиум-класса для взрослых собак."},
    {"Название": "Award Adult Для средних пород", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 8200, "Описание": "Сбалансированный рацион с пробиотиками для здорового пищеварения."},
    {"Название": "Pedigree Мясное изобилие", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 4900, "Описание": "Доступный повседневный рацион для взрослых собак."},
    {"Название": "Chappi Мясное изобилие", "Вид": "Собака", "Возраст_код": 1, "Гипоаллергенный": 0, "Цена_тг": 4200, "Описание": "Экономичный базовый вариант для крупных приютов и вольерного содержания."},
    {"Название": "Royal Canin Medium Ageing 10+", "Вид": "Собака", "Возраст_код": 2, "Гипоаллергенный": 0, "Цена_тг": 16500, "Описание": "Рацион с антиоксидантами и жирными кислотами для собак старше 10 лет."},
    {"Название": "Brit Care Senior Lamb & Rice", "Вид": "Собака", "Возраст_код": 2, "Гипоаллергенный": 1, "Цена_тг": 15200, "Описание": "Гипоаллергенный корм для пожилых собак с поддержкой суставов и сердца."},
    {"Название": "Pro Plan Medium & Large 7+", "Вид": "Собака", "Возраст_код": 2, "Гипоаллергенный": 0, "Цена_тг": 15800, "Описание": "Поддержка активности мозга и подвижности суставов у собак старше 7 лет."},
    {"Название": "Hill's Science Plan Mature 7+", "Вид": "Собака", "Возраст_код": 2, "Гипоаллергенный": 0, "Цена_тг": 17400, "Описание": "Сбалансированные минералы для здоровья сердца и почек возрастных собак."},
    {"Название": "Grandorf Senior Turkey & Rice", "Вид": "Собака", "Возраст_код": 2, "Гипоаллергенный": 1, "Цена_тг": 19500, "Описание": "Холистик-корм с индейкой и хондропротекторами для пожилых собак."}
]

@st.cache_data(ttl=60)
def load_food_data():
    try:
        df = pd.read_csv("foods.csv")
        if len(df) > 2:
            return df
    except Exception:
        pass
    return pd.DataFrame(DEFAULT_FOODS)

PLACES_DATA = [
    {
        "name": "Центр ветеринарной медицины «ЦВМ»",
        "category": "Ветеринарная клиника",
        "address": "г. Алматы, пр. Сейфуллина, 531 (уг. ул. Жамбыла)",
        "hours": "Круглосуточно (24/7)",
        "phone": "+7 (727) 313-13-18",
        "services": "Экстренная помощь, УЗИ, хирургия, стационар и лабораторная диагностика.",
        "lat": 43.2478,
        "lon": 76.9332
    },
    {
        "name": "Ветеринарная клиника «Айболит»",
        "category": "Ветеринарная клиника",
        "address": "г. Алматы, пр. Абая, 26 (уг. ул. Байтурсынова)",
        "hours": "Круглосуточно (24/7)",
        "phone": "+7 (727) 292-40-52",
        "services": "Терапия, вакцинация, стоматология, рентген и вызов врача на дом.",
        "lat": 43.2385,
        "lon": 76.9255
    },
    {
        "name": "Ветеринарная клиника «Мастино»",
        "category": "Ветеринарная клиника",
        "address": "г. Алматы, ул. Толе би, 160 (уг. ул. Ауэзова)",
        "hours": "Ежедневно: 09:00 – 21:00",
        "phone": "+7 (727) 379-91-44",
        "services": "Дерматология, офтальмология, чипирование и консультации по питанию.",
        "lat": 43.2535,
        "lon": 76.9065
    },
    {
        "name": "Общественный фонд «KARE-Забота»",
        "category": "Приют и фонд помощи",
        "address": "г. Алматы, Бостандыкский район (координационный центр)",
        "hours": "Ежедневно: 10:00 – 19:00",
        "phone": "+7 (701) 787-80-08",
        "services": "Спасение бездомных животных, программы стерилизации, поиск дома и волонтёрство.",
        "lat": 43.2315,
        "lon": 76.9420
    },
    {
        "name": "Приют для животных «Новый Шанс»",
        "category": "Приют и фонд помощи",
        "address": "г. Алматы, Турксибский район",
        "hours": "Посещение по записи: 11:00 – 17:00",
        "phone": "+7 (707) 442-19-30",
        "services": "Содержание кошек и собак, пристройство в добрые руки, приём кормов и лекарств.",
        "lat": 43.2850,
        "lon": 76.9120
    },
    {
        "name": "Фонд помощи животным «Добрый город»",
        "category": "Приют и фонд помощи",
        "address": "г. Алматы, Медеуский район",
        "hours": "Ежедневно: 10:00 – 18:00",
        "phone": "+7 (747) 510-28-90",
        "services": "Кураторство приютских питомцев, выставки-пристройства и уроки доброты для детей.",
        "lat": 43.2280,
        "lon": 76.9560
    }
]

PET_PROFILES = {
    "kitten": {
        "name": "Пушок",
        "title": "🐱 Котёнок Пушок (3 месяца)",
        "bio": "Пушок только вчера приехал из приюта. Всё вокруг кажется ему огромным и незнакомым, поэтому он прижимает ушки и прячется.",
        "mood_labels": {
            "happy": "😺 Пушок мурчит и радуется!",
            "cautious": "🐱 Пушок осторожно присматривается",
            "scared": "😿 Пушок испугался и прижал ушки..."
        },
        "scenes": [
            {
                "situation": "Пушок забился в дальний угол под стулом, прижал ушки и настороженно смотрит на тебя большими глазами.",
                "options": [
                    ("🪑 Тихо сесть на пол неподалёку и спокойно поговорить ласковым голосом", 1, "Мяу... Когда ты сел на пол и не стал нависать сверху, я понял, что ты не охотник! Твой тихий голос очень успокаивает — я даже вытянул лапку."),
                    ("🧸 Положить рядом мягкую игрушку и отойти на пару шагов", 0, "Я понюхал игрушку, когда ты отошёл. Пока немного страшно выходить, но спасибо, что не пугаешь меня!"),
                    ("🤗 Сразу вытащить его из-под стула и крепко обнять", -1, "Мяу-мяу! Мне стало очень страшно, когда меня схватили без спроса! Когда коты прижимают уши, им нужно время привыкнуть.")
                ]
            },
            {
                "situation": "Пришло время обеда. Ты поставил миску с кормом, но Пушок замер и смотрит то на еду, то на тебя.",
                "options": [
                    ("🚶 Отойти в сторону, чтобы малыш спокойно поел без контроля", 1, "Мур-р-р! Какой вкусный обед! Когда никто не стоит над душой, я могу спокойно поесть и не бояться, что еду отберут."),
                    ("👀 Стоять прямо над миской и гладить его по спинке, пока он ест", -1, "Я напрягся и перестал есть... В приюте мне приходилось защищать свою миску, поэтому во время еды мне важно чувствовать себя в безопасности."),
                    ("💧 Поставить рядом ещё и мисочку со свежей водой", 1, "Спасибо за заботу! Чистая водичка рядом с кормом — это именно то, что нужно каждому котику.")
                ]
            },
            {
                "situation": "За окном неожиданно прогремел гром! Пушок вздрогнул и распушил хвост.",
                "options": [
                    ("📦 Сделать уютный домик-укрытие из пледа или коробки, где можно спрятаться", 1, "Ура, безопасная норка! Внутри тёплого домика гром кажется совсем не страшным. Я чувствую, что ты меня защищаешь!"),
                    ("👏 Хлопнуть в ладоши и громко сказать: «Не бойся, это просто дождь!»", -1, "Ой! Громкий хлопок напугал меня ещё сильнее грозы! У котиков очень чуткий слух, резкие звуки для нас как гром."),
                    ("🎵 Включить тихую спокойную музыку и спокойно почитать рядом", 0, "Ровный тихий звук помогает не прислушиваться к грозе. Я потихоньку опускаю шерсть на спине.")
                ]
            },
            {
                "situation": "Пушок сам вышел на середину комнаты и с любопытством пошевелил усами.",
                "options": [
                    ("🪶 Поводить по полу ленточкой-дразнилкой на расстоянии", 1, "Прыг-скок! Как весело охотиться за ленточкой! Я совсем забыл, что боялся, и теперь с радостью играю с тобой!"),
                    ("🖐️ Подразнить его рукой, чтобы он поцарапал пальцы", -1, "Ай, я случайно выпустил коготки! Руки нужны для ласки, а не для охоты — иначе я подумаю, что с пальцами можно драться."),
                    ("🤚 Медленно протянуть тыльную сторону ладони, чтобы он сам её понюхал", 1, "Фыр-фыр... Твоя рука пахнет добротой! Я потёрся об неё щёчкой — теперь мы настоящие друзья!")
                ]
            },
            {
                "situation": "Наступил вечер. Пушок зевнул и начал искать место для сна.",
                "options": [
                    ("🛏️ Постелить мягкую лежанку в тихом тёплом уголке", 1, "Мур-мур-мур... Самая мягкая кроватка на свете! Я свернулся клубочком и засыпаю с полным доверием к тебе."),
                    ("📱 Включить яркий экран телефона прямо перед его мордочкой для фото со вспышкой", -1, "Ой, вспышка ослепила глазки! Перед сном животным нужна тишина и полумрак, чтобы отдохнуть."),
                    ("🤫 Пожелать спокойной ночи шёпотом и выключить яркий свет", 1, "Спасибо, что бережёшь мой сон! Завтра утром я обязательно приду тебя будить весёлым мурчанием.")
                ]
            }
        ]
    },
    "puppy": {
        "name": "Рекс",
        "title": "🐶 Щенок Рекс (4 месяца)",
        "bio": "Рекс жил на улице, прежде чем попал в приют. Он очень хочет дружить, но пока осторожничает и боится резких взмахов руками.",
        "mood_labels": {
            "happy": "🐶 Рекс радостно виляет хвостиком!",
            "cautious": "🐕 Рекс настороженно присматривается",
            "scared": "🐾 Рекс испугался и поджал хвостик..."
        },
        "scenes": [
            {
                "situation": "Рекс сидит у двери, поджал хвостик и внимательно следит за каждым твоим движением.",
                "options": [
                    ("🧎 Присесть боком на корточки и спокойно протянуть лакомство на открытой ладони", 1, "Гав-тяф! Когда ты присел и повернулся боком, я понял, что ты не собираешься меня ругать. Угощение очень вкусное, мой хвостик уже начал вилять!"),
                    ("🏃 Быстро подбежать к нему с криком «Привет, малыш!»", -1, "У-у-у... На улице, когда ко мне бежали и кричали, приходилось убегать. Я прижался к полу от испуга."),
                    ("🗣️ Спокойно назвать его по имени ласковым голосом и подождать", 0, "Мне нравится, как мягко звучит моё имя. Я перестал дрожать и сделал полшага вперёд.")
                ]
            },
            {
                "situation": "Рекс нашёл старый резиновый мячик и прижал его лапами, тихонько порыкивая.",
                "options": [
                    ("🦴 Предложить ему взамен вкусняшку или вторую игрушку, не отбирая мяч силой", 1, "Гав! Оказывается, ты не забираешь мои сокровища, а делишься ещё лучшими! Теперь я с радостью принесу тебе мячик сам."),
                    ("✊ Резко выхватить мяч у него из-под лап", -1, "Р-р-р... Я испугался, что у меня отбирают единственную игрушку. Собакам важно учиться меняться без страха."),
                    ("😊 Похвалить его спокойным голосом и сесть рядом", 0, "Я понял, что ты не претендуешь на мой мячик, и расслабил лапы.")
                ]
            },
            {
                "situation": "Во дворе залаяла большая собака, и Рекс настороженно замер у окна.",
                "options": [
                    ("🐕 Спокойным голосом сказать «Всё хорошо, я рядом» и отвлечь новой командой", 1, "Твой уверенный голос сразу показал мне, что мы в безопасности! Я переключился на тебя и с радостью выполнил команду «Сидеть!»."),
                    ("😠 Начать громко кричать на Рекса, чтобы он не скулил", -1, "Когда человек кричит, я думаю, что он тоже лает от опасности! Мне стало ещё тревожнее."),
                    ("🪟 Закрыть штору и погладить его по грудке, а не по макушке", 1, "Поглаживание по грудке — это так приятно! Когда руку не заносят сверху над головой, я чувствую себя уверенно.")
                ]
            },
            {
                "situation": "Вы собираетесь на первую прогулку. Пора надевать шлейку и поводок.",
                "options": [
                    ("🦮 Дать обнюхать шлейку, похвалить и аккуратно застегнуть без спешки", 1, "Ура, гулять! Я даже не испугался застёжки, потому что ты всё делал спокойно и хвалил меня!"),
                    ("⚡ Быстро накинуть поводок сверху и потянуть за ошейник к двери", -1, "Ой, шее неприятно, когда резко тянут! На прогулку хочется идти с радостью, а не на натянутом поводке."),
                    ("🍖 Дать маленький кусочек корма сразу после того, как застегнул шлейку", 1, "Шлейка = вкусняшка и прогулка! Теперь я сам буду подставлять спинку перед выходом на улицу!")
                ]
            },
            {
                "situation": "После прогулки Рекс устал, но ещё немного возбуждён от новых впечатлений.",
                "options": [
                    ("🥣 Проверить миску с водой и показать ему его тёплый коврик для отдыха", 1, "Гав-мур! После прогулки попить водички и лечь на свой коврик — настоящее счастье. Ты самый лучший друг!"),
                    ("🤸 Продолжать активно тормошить его и бегать по комнате", -1, "Я уже очень устал и перевозбудился... Щенкам, как и малышам, нужен тихий час после прогулки."),
                    ("🤍 Тихо посидеть рядом, пока он укладывается спать", 1, "Я положил голову на лапы и закрываю глазки. Теперь я точно знаю: дома меня любят и понимают!")
                ]
            }
        ]
    }
}

def reset_game(pet_key):
    st.session_state.game_pet = pet_key
    st.session_state.game_hearts = 2
    st.session_state.game_step = 0
    st.session_state.game_last_reply = ""
    st.session_state.game_last_delta = 0
    st.session_state.game_celebrated = False

def generate_pet_reaction(pet_title, situation, action_text, fixed_delta=None, fallback_reply=""):
    if fixed_delta is not None:
        if fixed_delta < 0:
            tone_instruction = (
                "Ребёнок совершил пугающее, громкое или слишком навязчивое действие (-1 сердечко доверия). "
                "Ответь от первого лица глазами питомца (3 коротких предложения, понятных ребёнку 7–11 лет). "
                "ВАЖНО: НЕ хвали ребёнка, НЕ благодари и НЕ звучи дружелюбно или радостно! "
                "Покажи, что ты испугался, напрягся или отстранился (опиши свой язык тела: прижал ушки, зашипел/заскулил, поджал хвост, убежал в укрытие) "
                "и понятно объясни, почему так делать нельзя."
            )
        elif fixed_delta == 0:
            tone_instruction = (
                "Действие ребёнка нейтральное (0 сердечек). "
                "Ответь от первого лица глазами питомца (3 коротких предложения): ты не испугался, но всё ещё осторожничаешь и присматриваешься, "
                "опиши свой сдержанный язык тела."
            )
        else:
            tone_instruction = (
                "Действие ребёнка бережное и спокойное (+1 сердечко доверия). "
                "Ответь от первого лица глазами питомца (3 коротких тёплых предложения): ты обрадовался, расслабился и почувствовал безопасность, "
                "опиши свой довольный язык тела (замурчал, замахал хвостиком, потянулся навстречу)."
            )

        prompt = (
            f"Ты играешь роль питомца ({pet_title}) в детской обучающей игре про эмпатию к животным.\n"
            f"Ситуация: {situation}\n"
            f"Действие ребёнка: {action_text}\n"
            f"{tone_instruction}"
        )
    else:
        prompt = (
            f"Ты играешь роль питомца ({pet_title}) в детской обучающей игре про эмпатию к животным (возраст ребёнка 7–11 лет).\n"
            f"Ситуация: {situation}\n"
            f"Ребёнок предложил свой вариант действия: «{action_text}».\n"
            "Оцени, насколько бережным, спокойным и безопасным для животного было это действие. "
            "В самом начале ответа напиши строго один тег: [+1] если действие доброе и бережное, [0] если нейтральное, или [-1] если оно резкое, громкое, грубое или может напугать питомца. "
            "После тега ответь от первого лица глазами питомца (3 коротких предложения). "
            "Если тег [-1], НЕ хвали и НЕ благодари ребёнка — покажи испуг или настороженность через язык тела животного и объясни, почему это пугает."
        )

    try:
        raw = ask_gemini(prompt)
        if fixed_delta is None:
            match = re.search(r"\[([+-]?[01])\]", raw)
            delta = int(match.group(1)) if match else 0
            clean_text = re.sub(r"\[[+-]?[01]\]", "", raw).strip()
            return delta, clean_text
        return fixed_delta, raw.strip()
    except Exception:
        if fixed_delta is not None and fallback_reply:
            return fixed_delta, fallback_reply
        return 0, "Я настороженно прижал ушки и внимательно смотрю на тебя — мне нужно немного времени, чтобы понять твои намерения."

# --- ЛЕВОЕ ВЫДВИЖНОЕ ОКНО (БОКОВОЕ МЕНЮ ФУНКЦИЙ) ---
with st.sidebar:
    st.markdown(
        f'<div class="sidebar-brand"><div class="sidebar-brand-title">Эмп{LOGO_PAW_IMG}тика</div><p>Инструменты ИИ и заботы</p></div>',
        unsafe_allow_html=True
    )

    st.caption("Выберите раздел или сверните панель стрелкой в углу:")
    selected_page = st.radio(
        "Навигация",
        PAGES,
        index=PAGES.index(st.session_state.active_page),
        label_visibility="collapsed"
    )
    if selected_page != st.session_state.active_page:
        st.session_state.active_page = selected_page
        st.rerun()

    st.divider()
    st.markdown(f"**Журнал сессии:** {len(st.session_state.history)} зап.")
    st.caption("Платформа создана для помощи волонтёрам приютов, владельцам питомцев и обучения детей бережному отношению к животным.")

current = st.session_state.active_page

# =====================================================================
# СТРАНИЦА 0: ГЛАВНАЯ (НАРИСОВАННЫЕ СТИКЕРЫ НА БАННЕРЕ И ТАБЛИЧКАХ)
# =====================================================================
if current == PAGES[0]:
    hero_html = (
        f'<div class="split-hero">'
        f'<div class="split-hero-left">'
        f'<div class="hero-pill">🐾 AI-платформа заботы • Vision + ML</div>'
        f'<h1 class="hero-logo-title">Эмп{LOGO_PAW_IMG}тика</h1>'
        f'<p class="hero-subtitle">Умный и добрый помощник для владельцев питомцев, волонтёров приютов и детей: от первичного осмотра по фото до поиска любящего дома.</p>'
        f'<div class="hero-tags-row">'
        f'<span class="hero-mini-tag">🩺 Осмотр по фото</span>'
        f'<span class="hero-mini-tag">📱 Посты приютам</span>'
        f'<span class="hero-mini-tag">🥣 Подбор корма</span>'
        f'<span class="hero-mini-tag">🎮 Детям 7–11 лет</span>'
        f'</div>'
        f'</div>'
        f'<div class="split-hero-right">'
        f'<span class="sparkle-badge" style="top: 18px; left: 22px;">✦</span>'
        f'<span class="sparkle-badge" style="top: 32px; right: 54px; font-size: 1rem;">✦</span>'
        f'{BANNER_PETS_IMG}'
        f'</div>'
        f'{HANGING_CAT_IMG}'
        f'</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    about_html = (
        '<div class="about-box reveal-card">'
        '<h3>О платформе «Эмпатика»</h3>'
        '<p>Каждый день сотни бездомных кошек и собак ищут дом, а владельцы сталкиваются с вопросами здоровья и правильного питания своих любимцев. '
        '<b>«Эмпатика»</b> объединяет мультимодальный искусственный интеллект и алгоритмы машинного обучения в одном тёплом сервисе: помогает вовремя заметить тревожные симптомы по фотографии, оформлять душевные анкеты для пристройства животных из приютов, подбирать сбалансированный корм под бюджет и воспитывать в детях доброту через интерактивный диалог с питомцем. '
        '<i>Откройте нужное окно инструментов в меню слева или выберите функцию ниже.</i></p>'
        '</div>'
    )
    st.markdown(about_html, unsafe_allow_html=True)

    st.markdown("### ✨ Основные возможности платформы")
    row1_c1, row1_c2 = st.columns(2, gap="large")

    with row1_c1:
        card1_html = (
            f'<div class="feature-table-card reveal-card" style="border-top: 5px solid #9DB391;">'
            f'{PEEK_CAT_IMG}'
            f'<span class="feature-badge" style="background:#EBF2E7; color:#4E6B41;">Компьютерное зрение • Gemini AI</span>'
            f'<h4>🩺 Анализ симптомов по фото</h4>'
            f'<p>Загрузите снимок проблемной зоны или опишите поведение питомца. Нейросеть оценит визуальные признаки, подскажет уровень срочности визита к ветеринару (🟢 / 🟡 / 🔴) и даст безопасные первичные рекомендации.</p>'
            f'<div class="feature-specs"><b>Входные данные:</b> фото (JPG/PNG) + описание симптомов<br><b>Результат:</b> структурированный разбор и индикатор срочности</div>'
            f'</div>'
        )
        st.markdown(card1_html, unsafe_allow_html=True)
        if st.button("Открыть анализ симптомов →", key="btn_f1", use_container_width=True):
            go_to(PAGES[1])

    with row1_c2:
        card2_html = (
            f'<div class="feature-table-card reveal-card" style="border-top: 5px solid #F69D82;">'
            f'{PEEK_PUPPY_IMG}'
            f'<span class="feature-badge" style="background:#FDECE6; color:#BD593D;">Генеративный ИИ • Помощь приютам</span>'
            f'<h4>📱 Генератор постов для пристройства</h4>'
            f'<p>Помогает волонтёрам быстро создавать трогательные анкеты для Instagram и соцсетей. ИИ сам подмечает милые детали внешности на фото, подстраивает стиль текста и добавляет хэштеги для поиска хозяев.</p>'
            f'<div class="feature-specs"><b>Входные данные:</b> фото питомца, кличка, характер и стиль текста<br><b>Результат:</b> готовый пост с возможностью скачать в .txt</div>'
            f'</div>'
        )
        st.markdown(card2_html, unsafe_allow_html=True)
        if st.button("Открыть генератор постов →", key="btn_f2", use_container_width=True):
            go_to(PAGES[2])

    st.write("")
    row2_c1, row2_c2 = st.columns(2, gap="large")

    with row2_c1:
        card3_html = (
            f'<div class="feature-table-card reveal-card" style="border-top: 5px solid #F2C96B;">'
            f'{PEEK_PUPPY_FLIP_IMG}'
            f'<span class="feature-badge" style="background:#FEF5DC; color:#8F6914;">Machine Learning • Алгоритм KNN</span>'
            f'<h4>🥣 Умный ML-подбор рациона</h4>'
            f'<p>Алгоритм ближайших соседей (K-Nearest Neighbors) анализирует базу из 52 реальных кормов с учётом вида животного, возраста, гипоаллергенности и вашего бюджета, рассчитывая процент совпадения.</p>'
            f'<div class="feature-specs"><b>База данных:</b> 52 позиции (масс-маркет, премиум, холистики)<br><b>Результат:</b> топ-3 оптимальных корма с ценой в тенге</div>'
            f'</div>'
        )
        st.markdown(card3_html, unsafe_allow_html=True)
        if st.button("Открыть подбор рациона →", key="btn_f3", use_container_width=True):
            go_to(PAGES[3])

    with row2_c2:
        card4_html = (
            f'<div class="feature-table-card reveal-card" style="border-top: 5px solid #E5987E;">'
            f'{PEEK_CAT_FLIP_IMG}'
            f'<span class="feature-badge" style="background:#F4EFE6; color:#5B784E;">Интерактивный квест • Детям 7–11 лет</span>'
            f'<h4>🎮 «Голос хвостатого» — тренажёр эмпатии</h4>'
            f'<p>Обучающая мини-игра, где ИИ отвечает от лица напуганного котёнка или щенка из приюта. Ребёнок учится понимать язык тела животных, уважать их границы и зарабатывает 5 сердечек доверия.</p>'
            f'<div class="feature-specs"><b>Герои:</b> котёнок Пушок и щенок Рекс (5 жизненных сцен)<br><b>Результат:</b> живой диалог с питомцем и диплом друга животных</div>'
            f'</div>'
        )
        st.markdown(card4_html, unsafe_allow_html=True)
        if st.button("Запустить детскую игру →", key="btn_f4", use_container_width=True):
            go_to(PAGES[4])

    st.divider()

    st.markdown("### 🏥 Ветеринарные клиники и приюты для животных (г. Алматы)")
    st.caption("Полезные точки помощи, куда можно обратиться за очным осмотром врача, приютить питомца или передать помощь.")

    filter_col1, filter_col2 = st.columns([1.2, 2])
    with filter_col1:
        place_filter = st.selectbox(
            "Показать на карте и в списке:",
            ["Все точки (клиники и приюты)", "Ветеринарная клиника", "Приют и фонд помощи"]
        )

    filtered_places = [
        p for p in PLACES_DATA
        if place_filter == "Все точки (клиники и приюты)" or p["category"] == place_filter
    ]

    map_df = pd.DataFrame([{"lat": p["lat"], "lon": p["lon"]} for p in filtered_places])
    st.map(map_df, zoom=11, use_container_width=True)

    p_cols = st.columns(2, gap="medium")
    for idx, place in enumerate(filtered_places):
        badge_cls = "place-type-clinic" if place["category"] == "Ветеринарная клиника" else "place-type-shelter"
        icon = "🏥" if place["category"] == "Ветеринарная клиника" else "🏡"
        with p_cols[idx % 2]:
            place_html = (
                f'<div class="place-card reveal-card">'
                f'<span class="{badge_cls}">{icon} {place["category"]}</span>'
                f'<h4 style="margin: 0.2rem 0 0.5rem 0; color: #2E352B;">{place["name"]}</h4>'
                f'<p style="margin: 0 0 0.35rem 0; color: #3F3D38; font-size: 0.92rem;">📍 <b>Адрес:</b> {place["address"]}</p>'
                f'<p style="margin: 0 0 0.35rem 0; color: #3F3D38; font-size: 0.92rem;">🕒 <b>Режим работы:</b> {place["hours"]}</p>'
                f'<p style="margin: 0 0 0.5rem 0; color: #5B784E; font-size: 0.92rem;">📞 <b>Телефон:</b> {place["phone"]}</p>'
                f'<p style="margin: 0; color: #6B6860; font-size: 0.88rem;">{place["services"]}</p>'
                f'</div>'
            )
            st.markdown(place_html, unsafe_allow_html=True)

    components.html("""
    <script>
    (function() {
        const doc = window.parent.document;
        function setupScrollReveal() {
            const cards = doc.querySelectorAll('.reveal-card');
            if (!cards.length) return;
            const observer = new IntersectionObserver((entries) => {
                entries.forEach((entry, idx) => {
                    if (entry.isIntersecting) {
                        setTimeout(() => {
                            entry.target.classList.remove('scroll-hidden');
                            entry.target.classList.add('scroll-visible');
                        }, (idx % 4) * 90);
                        observer.unobserve(entry.target);
                    }
                });
            }, { threshold: 0.12 });

            cards.forEach((card) => {
                if (!card.classList.contains('scroll-visible')) {
                    const rect = card.getBoundingClientRect();
                    if (rect.top > window.parent.innerHeight * 0.92) {
                        card.classList.add('scroll-hidden');
                    } else {
                        card.classList.add('scroll-visible');
                    }
                    observer.observe(card);
                }
            });
        }
        setupScrollReveal();
        setTimeout(setupScrollReveal, 350);
    })();
    </script>
    """, height=0)

# =====================================================================
# СТРАНИЦА 1: АНАЛИЗ СИМПТОМОВ ПО ФОТО
# =====================================================================
elif current == PAGES[1]:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.subheader("🩺 Анализ симптомов по фото")
    with top_r:
        if st.button("← На главную", use_container_width=True):
            go_to(PAGES[0])

    col1, col2 = st.columns([1, 1.15], gap="large")
    with col1:
        with st.container(border=True):
            st.markdown("#### 1. Исходные данные")
            health_img_file = st.file_uploader("Загрузите фото проблемной зоны или питомца", type=["jpg", "jpeg", "png"], key="health_img")
            if health_img_file:
                st.image(health_img_file, caption="Загруженный снимок", use_container_width=True)
            symptoms_text = st.text_area("Опишите поведение и симптомы", placeholder="Например: кот второй день чешет ухо, появилось покраснение...", height=110)
            analyze_btn = st.button("🔍 Проанализировать состояние", type="primary", use_container_width=True)

    with col2:
        with st.container(border=True):
            st.markdown("#### 2. Заключение ИИ-ассистента")
            if analyze_btn:
                if health_img_file or symptoms_text:
                    with st.spinner("Нейросеть изучает изображение и симптомы..."):
                        try:
                            prompt = (
                                "Ты — ветеринарный ИИ-ассистент для приютов и владельцев животных. "
                                "Проанализируй фото и описание по пунктам:\n"
                                "1) **Визуальные признаки**: что видно на фото.\n"
                                "2) **Уровень срочности**: 🟢 Наблюдение дома, 🟡 Плановый визит к врачу или 🔴 Срочно в клинику.\n"
                                "3) **Первичные рекомендации**: безопасный уход до осмотра.\n"
                                "Добавь короткий дисклеймер, что это не заменяет приём ветеринара.\n"
                                f"Описание: {symptoms_text}"
                            )
                            result = ask_gemini(prompt, health_img_file)
                            st.markdown(result)
                            summary = symptoms_text[:60] + ("..." if len(symptoms_text) > 60 else "") if symptoms_text else "Осмотр по фотографии"
                            add_to_history("🩺 Анализ симптомов", summary, result)
                        except Exception as e:
                            st.warning(str(e))
                else:
                    st.warning("Загрузите фотографию или опишите симптомы слева.")
            else:
                st.markdown('<div class="empty-state"><div class="empty-state-icon">🩺</div><p><b>Здесь появится разбор состояния питомца</b><br>Загрузите фото или опишите симптомы слева.</p></div>', unsafe_allow_html=True)

# =====================================================================
# СТРАНИЦА 2: ГЕНЕРАТОР ПОСТОВ ДЛЯ ПРИСТРОЙСТВА
# =====================================================================
elif current == PAGES[2]:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.subheader("📱 Генератор постов для пристройства")
    with top_r:
        if st.button("← На главную", use_container_width=True):
            go_to(PAGES[0])

    col1, col2 = st.columns([1, 1.15], gap="large")
    with col1:
        with st.container(border=True):
            st.markdown("#### 1. Карточка питомца")
            adopt_img_file = st.file_uploader("Фото питомца для публикации", type=["jpg", "jpeg", "png"], key="adopt_img")
            if adopt_img_file:
                st.image(adopt_img_file, caption="Фото для поста", use_container_width=True)
            pet_name = st.text_input("Кличка и возраст", placeholder="Например: Барсик, 8 месяцев")
            pet_traits = st.text_area("Характер, привычки и история", placeholder="Ласковый, приучен к лотку, привит.", height=110)
            post_tone = st.selectbox("Стиль текста", ["Трогательный и душевный", "Бодрый и позитивный", "Короткий для сторис и объявлений"])
            gen_post_btn = st.button("✨ Сгенерировать пост для соцсетей", type="primary", use_container_width=True)

    with col2:
        with st.container(border=True):
            st.markdown("#### 2. Готовый текст для Instagram")
            if gen_post_btn:
                if pet_traits or adopt_img_file:
                    with st.spinner("Создаём текст для пристройства..."):
                        try:
                            prompt = (
                                f"Напиши продающий пост для Instagram, чтобы найти дом питомцу из приюта. "
                                f"Кличка и возраст: {pet_name}. Характер: {pet_traits}. Тон: {post_tone}. "
                                "Если есть фото, опиши милые детали внешности. Добавь заголовок, плюсы питомца, призыв и 5 хэштегов."
                            )
                            result = ask_gemini(prompt, adopt_img_file)
                            st.markdown(result)
                            add_to_history("📱 Пост для пристройства", pet_name or "Анкета по фото", result)
                            st.divider()
                            st.download_button("📥 Скачать текст поста (.txt)", data=result, file_name=f"post_{pet_name or 'pet'}.txt", mime="text/plain")
                        except Exception as e:
                            st.warning(str(e))
                else:
                    st.warning("Заполните описание характера питомца или загрузите фото слева.")
            else:
                st.markdown('<div class="empty-state"><div class="empty-state-icon">📱</div><p><b>Здесь появится готовый пост для пристройства</b><br>Добавьте фото и пару слов о характере животного.</p></div>', unsafe_allow_html=True)

# =====================================================================
# СТРАНИЦА 3: ML-ПОДБОР РАЦИОНА
# =====================================================================
elif current == PAGES[3]:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.subheader("🥣 ML-подбор рациона")
    with top_r:
        if st.button("← На главную", use_container_width=True):
            go_to(PAGES[0])

    df = load_food_data()
    with st.container(border=True):
        st.markdown(f"#### Параметры питомца и бюджет (в каталоге {len(df)} позиций)")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            species = st.selectbox("Вид животного", ["Кошка", "Собака"])
        with c2:
            age_label = st.selectbox("Возрастная группа", ["Малыш (до 1 года)", "Взрослый (1–7 лет)", "Пожилой (7+ лет)"])
            age_map = {"Малыш (до 1 года)": 0, "Взрослый (1–7 лет)": 1, "Пожилой (7+ лет)": 2}
        with c3:
            budget = st.slider("Бюджет (тг / уп.)", min_value=3000, max_value=22000, value=12000, step=500)
        with c4:
            st.write("")
            hypo = st.checkbox("Гипоаллергенный состав")
        calc_btn = st.button("🥣 Подобрать оптимальный рацион", type="primary")

    if calc_btn:
        subset = df[df["Вид"] == species].reset_index(drop=True)
        features = ["Возраст_код", "Гипоаллергенный", "Цена_тг"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(subset[features])
        user_vector = scaler.transform([[age_map[age_label], int(hypo), budget]])
        knn = NearestNeighbors(n_neighbors=min(3, len(subset)), metric="euclidean")
        knn.fit(X_scaled)
        distances, indices = knn.kneighbors(user_vector)

        st.markdown("### Топ-3 рекомендованных рациона (алгоритм K-Nearest Neighbors):")
        for dist, idx in zip(distances[0], indices[0]):
            row = subset.iloc[idx]
            match_score = max(65, min(99, int(100 - dist * 12)))
            hypo_tag = "Гипоаллергенный" if row["Гипоаллергенный"] == 1 else "Стандартный состав"
            food_html = (
                f'<div class="food-card">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 6px;">'
                f'<span style="font-size: 1.15rem; font-weight: 700; color: #2E352B;">{row["Название"]}</span>'
                f'<span style="font-size: 1.1rem; font-weight: 700; color: #BD593D;">{row["Цена_тг"]:,} ₸</span>'
                f'</div>'
                f'<div style="margin-bottom: 8px;">'
                f'<span class="food-tag">Точность совпадения: {match_score}%</span>'
                f'<span class="food-tag">{hypo_tag}</span>'
                f'</div>'
                f'<p style="margin: 0; color: #4D4B45; font-size: 0.95rem;">{row["Описание"]}</p>'
                f'</div>'
            )
            st.markdown(food_html, unsafe_allow_html=True)

# =====================================================================
# СТРАНИЦА 4: ДЕТСКИЙ КВЕСТ ЭМПАТИИ "ГОЛОС ХВОСТАТОГО"
# =====================================================================
elif current == PAGES[4]:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.subheader("🎮 «Голос хвостатого» — тренажёр эмпатии для детей")
    with top_r:
        if st.button("← На главную", use_container_width=True):
            go_to(PAGES[0])

    pet_key = st.session_state.game_pet
    pet = PET_PROFILES[pet_key]
    hearts = st.session_state.game_hearts
    hearts_visual = "❤️" * hearts + "🤍" * (5 - hearts)

    top_g1, top_g2 = st.columns([1.4, 1], gap="medium")
    with top_g1:
        trust_html = (
            f'<div class="trust-banner">'
            f'<div style="font-size: 0.85rem; color: #5B784E; font-weight: 700;">ШКАЛА ДОВЕРИЯ ПИТОМЦА</div>'
            f'<div style="font-size: 1.7rem; letter-spacing: 3px; margin: 4px 0;">{hearts_visual} <span style="font-size: 1rem; color: #2E352B; font-weight: 700;">({hearts} из 5)</span></div>'
            f'<div style="font-size: 0.88rem; color: #4D4B45;">Помоги питомцу из приюта почувствовать себя в безопасности, чтобы набрать 5 сердечек!</div>'
            f'</div>'
        )
        st.markdown(trust_html, unsafe_allow_html=True)
    with top_g2:
        with st.container(border=True):
            st.markdown("**Выбери подопечного:**")
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                if st.button("🐱 Котёнок Пушок", use_container_width=True, type="primary" if pet_key == "kitten" else "secondary"):
                    reset_game("kitten")
                    st.rerun()
            with p_col2:
                if st.button("🐶 Щенок Рекс", use_container_width=True, type="primary" if pet_key == "puppy" else "secondary"):
                    reset_game("puppy")
                    st.rerun()

    game_col1, game_col2 = st.columns([1.15, 1], gap="large")

    with game_col1:
        with st.container(border=True):
            st.markdown(f"#### {pet['title']}")
            st.caption(pet["bio"])
            st.divider()

            is_victory = hearts >= 5
            is_finished = st.session_state.game_step >= len(pet["scenes"])

            if is_victory or is_finished:
                if not st.session_state.game_celebrated:
                    if is_victory:
                        st.balloons()
                    st.session_state.game_celebrated = True
                    status_label = "Победа в квесте" if hearts >= 4 else "Завершение квеста"
                    add_to_history("🎮 Голос хвостатого", f"{status_label}: {pet['title']}", f"Итоговый результат: {hearts} из 5 сердечек доверия.")

                if hearts >= 4:
                    final_emotion = "happy"
                    card_cls = "diploma-card"
                    title_color = "#4E6B41"
                    badge_title = "🏆 Диплом: Юный друг животных!"
                    badge_desc = (
                        f"Ты набрал {hearts} из 5 сердечек! {pet['title']} теперь полностью доверяет тебе, "
                        "потому что ты умеешь уважать его границы, не пугаешь резкими движениями и заботишься с терпением."
                    )
                elif hearts >= 2:
                    final_emotion = "cautious"
                    card_cls = "diploma-card cautious"
                    title_color = "#8F6914"
                    badge_title = "🌱 Первый шаг к дружбе"
                    badge_desc = (
                        f"Ты набрал {hearts} из 5 сердечек. {pet['title']} видит, что ты стараешься, но некоторые резкие действия "
                        "его насторожили, поэтому он пока держится на расстоянии. Попробуй сыграть ещё раз и выбрать более спокойные поступки!"
                    )
                else:
                    final_emotion = "scared"
                    card_cls = "diploma-card scared"
                    title_color = "#BD593D"
                    badge_title = "🐾 Питомец пока прячется и боится"
                    badge_desc = (
                        f"У тебя осталось {hearts} из 5 сердечек. {pet['title']} пока не готов подружиться: резкие движения, "
                        "громкие звуки и нарушение личных границ сильно пугают малышей из приюта. "
                        "Нажми «Сыграть ещё раз» и попробуй действовать тихо, мягко и без спешки!"
                    )

                final_sticker = PET_EMOTION_STICKERS[(pet_key, final_emotion)]
                diploma_html = (
                    f'<div class="{card_cls}">'
                    f'<div style="margin-bottom: 0.4rem;">{final_sticker}</div>'
                    f'<h3 style="color: {title_color}; margin-top: 0;">{badge_title}</h3>'
                    f'<div style="font-size: 1.6rem; margin: 0.5rem 0;">{hearts_visual}</div>'
                    f'<p style="color: #3F3D38; font-size: 0.98rem;">{badge_desc}</p>'
                    f'</div>'
                )
                st.markdown(diploma_html, unsafe_allow_html=True)
                st.write("")
                if st.button("🔄 Сыграть ещё раз", type="primary", use_container_width=True):
                    reset_game(pet_key)
                    st.rerun()
            else:
                scene = pet["scenes"][st.session_state.game_step]
                st.markdown(f"**Ситуация {st.session_state.game_step + 1} из {len(pet['scenes'])}:**")
                st.info(scene["situation"])

                st.markdown("**Как ты поступишь?**")
                for idx, (opt_text, opt_delta, fallback) in enumerate(scene["options"]):
                    if st.button(opt_text, key=f"opt_{pet_key}_{st.session_state.game_step}_{idx}", use_container_width=True):
                        with st.spinner(f"{pet['title']} прислушивается к тебе..."):
                            delta, reply = generate_pet_reaction(pet["title"], scene["situation"], opt_text, opt_delta, fallback)
                            st.session_state.game_hearts = max(0, min(5, st.session_state.game_hearts + delta))
                            st.session_state.game_last_delta = delta
                            st.session_state.game_last_reply = reply
                            st.session_state.game_step += 1
                            st.rerun()

                st.write("")
                with st.form(key=f"custom_form_{st.session_state.game_step}", clear_on_submit=True):
                    custom_action = st.text_input("Или напиши свой добрый поступок:", placeholder="Например: тихонько поглажу за ушком...")
                    custom_submit = st.form_submit_button("💬 Сделать по-своему", use_container_width=True)
                    if custom_submit and custom_action.strip():
                        with st.spinner(f"{pet['title']} реагирует на твой поступок..."):
                            delta, reply = generate_pet_reaction(pet["title"], scene["situation"], custom_action.strip())
                            st.session_state.game_hearts = max(0, min(5, st.session_state.game_hearts + delta))
                            st.session_state.game_last_delta = delta
                            st.session_state.game_last_reply = reply
                            st.session_state.game_step += 1
                            st.rerun()

    with game_col2:
        with st.container(border=True):
            st.markdown("#### 💬 Настроение и голос питомца")

            if st.session_state.game_last_reply:
                if st.session_state.game_last_delta > 0:
                    current_emotion = "happy"
                elif st.session_state.game_last_delta < 0:
                    current_emotion = "scared"
                else:
                    current_emotion = "cautious"
            else:
                current_emotion = "cautious"

            emotion_img_html = PET_EMOTION_STICKERS[(pet_key, current_emotion)]
            emotion_label = pet["mood_labels"][current_emotion]
            stage_html = (
                f'<div class="emotion-stage stage-{current_emotion}">'
                f'<div>{emotion_img_html}</div>'
                f'<span class="emotion-pill pill-{current_emotion}">{emotion_label}</span>'
                f'</div>'
            )
            st.markdown(stage_html, unsafe_allow_html=True)

            if st.session_state.game_last_reply:
                if st.session_state.game_last_delta > 0:
                    st.success("❤️ +1 сердечко доверия! Питомец почувствовал твою заботу.")
                elif st.session_state.game_last_delta < 0:
                    st.warning("💔 -1 сердечко доверия. Питомец испугался — попробуй действовать мягче!")
                else:
                    st.info("🤍 Доверие сохранилось. Питомец осторожно присматривается к тебе.")

                speech_html = (
                    f'<div class="pet-speech"><b>{pet["title"]}:</b><br><br>«{st.session_state.game_last_reply}»</div>'
                )
                st.markdown(speech_html, unsafe_allow_html=True)
            else:
                st.caption(f"Выбери действие слева — {pet['name']} покажет свою реакцию и расскажет, что он почувствовал.")

# =====================================================================
# СТРАНИЦА 5: ИСТОРИЯ ОБРАЩЕНИЙ
# =====================================================================
elif current == PAGES[5]:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.subheader(f"🕒 История обращений ({len(st.session_state.history)})")
    with top_r:
        if st.button("← На главную", use_container_width=True):
            go_to(PAGES[0])

    if not st.session_state.history:
        with st.container(border=True):
            st.markdown('<div class="empty-state"><div class="empty-state-icon">🕒</div><p><b>История обращений пока пуста</b><br>Все проведённые осмотры по фото, сгенерированные анкеты и игровые достижения сохраняются здесь в течение сессии.</p></div>', unsafe_allow_html=True)
    else:
        top_col1, top_col2 = st.columns([3, 1])
        with top_col1:
            export_lines = [
                f"[{item['time']}] {item['module']} — {item['query']}\n{item['result']}\n{'-'*50}"
                for item in reversed(st.session_state.history)
            ]
            st.download_button(
                "📥 Скачать всю историю (.txt)",
                data="\n\n".join(export_lines),
                file_name="empatika_history.txt",
                mime="text/plain"
            )
        with top_col2:
            if st.button("🗑️ Очистить историю", use_container_width=True):
                st.session_state.history = []
                st.rerun()

        for item in reversed(st.session_state.history):
            with st.expander(f"[{item['time']}] {item['module']} — {item['query']}", expanded=True):
                st.markdown(item["result"])
