import streamlit as st
import streamlit.components.v1 as components
import requests
import base64
import io
import re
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

# Список страниц для левого меню
PAGES = [
    "🏠 Главная страница",
    "🩺 Анализ симптомов по фото",
    "📱 Посты для пристройства",
    "🥣 ML-подбор рациона",
    "🎮 Голос хвостатого (Детям)",
    "🕒 История обращений"
]

# Инициализация состояния сессии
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

# --- ВЕКТОРНАЯ ЛАПКА ДЛЯ ЛОГОТИПА "Эмп[лапка]тика" ---
LOGO_PAW_SVG = """<svg class="logo-paw" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-label="а"><ellipse cx="32" cy="43" rx="14" ry="11" fill="#FCE29C"/><ellipse cx="15" cy="27" rx="5.5" ry="7.5" transform="rotate(-22 15 27)" fill="#FCE29C"/><ellipse cx="26" cy="19" rx="5.5" ry="8" transform="rotate(-8 26 19)" fill="#FCE29C"/><ellipse cx="38" cy="19" rx="5.5" ry="8" transform="rotate(8 38 19)" fill="#FCE29C"/><ellipse cx="49" cy="27" rx="5.5" ry="7.5" transform="rotate(22 49 27)" fill="#FCE29C"/></svg>"""

# --- ПАСТЕЛЬНЫЕ СТИКЕРЫ КОШЕК И СОБАК С БЕЛОЙ КОНТУРНОЙ ОБВОДКОЙ ---
STICKER_FRIENDS_SVG = """
<svg viewBox="0 0 280 225" width="245" height="196" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="diecut1" x="-15%" y="-15%" width="130%" height="130%">
      <feMorphology in="SourceAlpha" result="DILATED" operator="dilate" radius="6"/>
      <feFlood flood-color="#FFFFFF" flood-opacity="1" result="WHITE"/>
      <feComposite in="WHITE" in2="DILATED" operator="in" result="OUTLINE"/>
      <feDropShadow dx="0" dy="5" stdDeviation="5" flood-color="#6B5B45" flood-opacity="0.22"/>
      <feMerge>
        <feMergeNode in="OUTLINE"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>
  <g filter="url(#diecut1)">
    <!-- Голубая бабочка сверху -->
    <g transform="translate(178, 22) rotate(12)">
      <ellipse cx="12" cy="14" rx="10" ry="7" transform="rotate(-28 12 14)" fill="#8AD0E8"/>
      <ellipse cx="11" cy="24" rx="7" ry="5" transform="rotate(20 11 24)" fill="#A8DDF0"/>
      <ellipse cx="26" cy="14" rx="10" ry="7" transform="rotate(28 26 14)" fill="#8AD0E8"/>
      <ellipse cx="27" cy="24" rx="7" ry="5" transform="rotate(-20 27 24)" fill="#A8DDF0"/>
      <rect x="17.5" y="10" width="3" height="18" rx="1.5" fill="#4A5D6E"/>
    </g>

    <!-- Кремовый щенок слева -->
    <g transform="translate(18, 28)">
      <!-- Хвостик -->
      <path d="M24 148 Q4 142 12 126 Q22 132 34 140 Z" fill="#EBD0AE"/>
      <!-- Туловище щенка -->
      <path d="M36 96 C26 125 26 158 46 168 L108 168 C122 156 120 122 108 94 Z" fill="#F4DEC0"/>
      <!-- Лапки -->
      <ellipse cx="64" cy="166" rx="13" ry="8" fill="#EBD0AE"/>
      <ellipse cx="96" cy="166" rx="13" ry="8" fill="#EBD0AE"/>
      <!-- Красный ошейник -->
      <path d="M54 90 Q82 102 108 88 L111 98 Q82 112 51 100 Z" fill="#DF6B53"/>
      <circle cx="88" cy="103" r="4.5" fill="#FCE29C"/>
      <!-- Голова щенка -->
      <path d="M44 54 C42 22 72 10 100 18 C124 25 132 48 134 62 C138 74 128 88 110 92 C86 98 50 92 44 54 Z" fill="#F4DEC0"/>
      <!-- Висячее коричневое ухо -->
      <path d="M52 28 C34 36 30 74 44 86 C56 94 68 78 66 52 C65 36 58 26 52 28 Z" fill="#7D4E38"/>
      <!-- Носик, глазик и улыбка -->
      <ellipse cx="131" cy="66" rx="7.5" ry="5.5" fill="#3B2B23"/>
      <circle cx="106" cy="52" r="4" fill="#3B2B23"/>
      <circle cx="107.2" cy="50.8" r="1.3" fill="#FFFFFF"/>
      <path d="M106 76 Q116 83 125 74" stroke="#6E4E3D" stroke-width="2.5" fill="none" stroke-linecap="round"/>
      <ellipse cx="98" cy="64" rx="6" ry="3.5" fill="#F69D82" fill-opacity="0.55"/>
    </g>

    <!-- Серо-голубой котик справа -->
    <g transform="translate(148, 72)">
      <!-- Изогнутый хвостик -->
      <path d="M78 112 C104 96 102 52 92 32 C89 26 96 23 99 29 C112 54 114 104 82 122 Z" fill="#6E7F94"/>
      <!-- Туловище котика -->
      <path d="M24 64 C16 88 18 118 32 124 L76 124 C88 116 86 86 76 62 Z" fill="#76889E"/>
      <!-- Грудка -->
      <ellipse cx="42" cy="84" rx="12" ry="18" fill="#8C9EB3"/>
      <!-- Лапки -->
      <ellipse cx="36" cy="123" rx="10" ry="6.5" fill="#67788D"/>
      <ellipse cx="62" cy="123" rx="10" ry="6.5" fill="#67788D"/>
      <!-- Голова котика -->
      <ellipse cx="48" cy="42" rx="31" ry="26" fill="#76889E"/>
      <!-- Ушки -->
      <polygon points="22,28 24,4 42,20" fill="#76889E"/>
      <polygon points="25,25 26,10 38,20" fill="#F4A39B"/>
      <polygon points="54,20 72,4 74,28" fill="#76889E"/>
      <polygon points="58,20 70,10 71,25" fill="#F4A39B"/>
      <!-- Счастливые глазки-дуги -->
      <path d="M28 39 Q34 33 40 39" stroke="#2D3748" stroke-width="2.6" fill="none" stroke-linecap="round"/>
      <path d="M52 39 Q58 33 64 39" stroke="#2D3748" stroke-width="2.6" fill="none" stroke-linecap="round"/>
      <!-- Носик, ротик и щёчки -->
      <polygon points="42,45 48,45 45,49" fill="#F4A39B"/>
      <path d="M39 52 Q45 56 51 52" stroke="#2D3748" stroke-width="2.2" fill="none" stroke-linecap="round"/>
      <ellipse cx="28" cy="47" rx="5.5" ry="3.2" fill="#F69D82" fill-opacity="0.6"/>
      <ellipse cx="64" cy="47" rx="5.5" ry="3.2" fill="#F69D82" fill-opacity="0.6"/>
    </g>
  </g>
</svg>
"""

STICKER_CHIBI_CAT_SVG = """
<svg viewBox="0 0 130 120" width="102" height="94" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="diecut2" x="-18%" y="-18%" width="136%" height="136%">
      <feMorphology in="SourceAlpha" result="DILATED" operator="dilate" radius="5"/>
      <feFlood flood-color="#FFFFFF" flood-opacity="1" result="WHITE"/>
      <feComposite in="WHITE" in2="DILATED" operator="in" result="OUTLINE"/>
      <feDropShadow dx="0" dy="4" stdDeviation="4" flood-color="#6B5B45" flood-opacity="0.2"/>
      <feMerge>
        <feMergeNode in="OUTLINE"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>
  <g filter="url(#diecut2)">
    <!-- Ушки -->
    <polygon points="26,48 24,14 54,32" fill="#E6B87E"/>
    <polygon points="29,43 28,22 48,33" fill="#F7A79B"/>
    <polygon points="76,32 106,14 104,48" fill="#8D867E"/>
    <polygon points="82,33 102,22 101,43" fill="#F7A79B"/>
    <!-- Мордочка -->
    <ellipse cx="65" cy="64" rx="44" ry="36" fill="#FFFDF8"/>
    <path d="M23 56 C26 34 48 28 62 32 C56 48 40 58 23 56 Z" fill="#E6B87E"/>
    <path d="M107 56 C104 34 82 28 68 32 C74 48 90 58 107 56 Z" fill="#8D867E"/>
    <!-- Большие глазки -->
    <circle cx="47" cy="63" r="10.5" fill="#3B332B"/>
    <circle cx="44" cy="59" r="3.5" fill="#FFFFFF"/>
    <circle cx="50" cy="66" r="1.6" fill="#FFFFFF"/>
    <circle cx="83" cy="63" r="10.5" fill="#3B332B"/>
    <circle cx="80" cy="59" r="3.5" fill="#FFFFFF"/>
    <circle cx="86" cy="66" r="1.6" fill="#FFFFFF"/>
    <!-- Носик и милый ротик -->
    <ellipse cx="65" cy="71" rx="3.5" ry="2.5" fill="#F28D70"/>
    <path d="M57 76 Q61 81 65 76 Q69 81 73 76" stroke="#4A3F35" stroke-width="2.3" fill="none" stroke-linecap="round"/>
    <ellipse cx="36" cy="75" rx="6" ry="3.5" fill="#F69D82" fill-opacity="0.55"/>
    <ellipse cx="94" cy="75" rx="6" ry="3.5" fill="#F69D82" fill-opacity="0.55"/>
  </g>
</svg>
"""

STICKER_GOLDEN_PUP_SVG = """
<svg viewBox="0 0 140 120" width="108" height="92" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="diecut3" x="-18%" y="-18%" width="136%" height="136%">
      <feMorphology in="SourceAlpha" result="DILATED" operator="dilate" radius="5"/>
      <feFlood flood-color="#FFFFFF" flood-opacity="1" result="WHITE"/>
      <feComposite in="WHITE" in2="DILATED" operator="in" result="OUTLINE"/>
      <feDropShadow dx="0" dy="4" stdDeviation="4" flood-color="#6B5B45" flood-opacity="0.2"/>
      <feMerge>
        <feMergeNode in="OUTLINE"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>
  <g filter="url(#diecut3)">
    <!-- Пушистое тело золотистого щенка -->
    <path d="M24 72 C14 52 28 24 58 24 C86 24 102 42 100 66 C116 68 122 86 112 96 C98 106 42 104 26 92 C18 86 18 78 24 72 Z" fill="#ECC688"/>
    <!-- Лапки -->
    <ellipse cx="42" cy="98" rx="10" ry="7" fill="#DFB26E"/>
    <ellipse cx="70" cy="100" rx="10" ry="7" fill="#DFB26E"/>
    <!-- Голова справа -->
    <ellipse cx="96" cy="54" rx="25" ry="22" fill="#F3D39B"/>
    <!-- Ушки -->
    <ellipse cx="74" cy="46" rx="7" ry="13" transform="rotate(18 74 46)" fill="#D9A65E"/>
    <ellipse cx="118" cy="48" rx="7" ry="13" transform="rotate(-18 118 48)" fill="#D9A65E"/>
    <!-- Счастливые глазки и носик -->
    <path d="M84 50 Q88 44 92 50" stroke="#3B2B23" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    <path d="M102 50 Q106 44 110 50" stroke="#3B2B23" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    <ellipse cx="97" cy="59" rx="5.5" ry="4" fill="#3B2B23"/>
    <ellipse cx="83" cy="58" rx="4.5" ry="2.8" fill="#F69D82" fill-opacity="0.6"/>
    <ellipse cx="111" cy="58" rx="4.5" ry="2.8" fill="#F69D82" fill-opacity="0.6"/>
  </g>
</svg>
"""

# --- СТИЛИ, ПАЛИТРА, ДОРОЖКА ИЗ ЛАПОК И АНИМАЦИЯ ПРОКРУТКИ ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Comfortaa:wght@600;700&family=Nunito:wght@400;600;700;800&display=swap');

    footer {visibility: hidden !important;}
    [data-testid="stDeployButton"] {display: none !important;}

    html, body, [class*="css"] {
        font-family: 'Nunito', sans-serif;
    }

    /* Фон с пастельным градиентом (нежно-зелёный, коралловый, жёлтый) и дорожкой из лапок при прокрутке */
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
        max-width: 1140px;
    }

    /* Оформление левой выдвижной панели в палитре проекта */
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

    /* === РАЗДЕЛЬНЫЙ HERO-БАННЕР СО СТИКЕРАМИ === */
    @keyframes floatSlow {
        0%, 100% { transform: translateY(0px) rotate(-2deg); }
        50% { transform: translateY(-7px) rotate(1.5deg); }
    }
    @keyframes floatAlt {
        0%, 100% { transform: translateY(0px) rotate(6deg); }
        50% { transform: translateY(-5px) rotate(2deg); }
    }

    .split-hero {
        display: flex;
        flex-wrap: wrap;
        border-radius: 28px;
        overflow: hidden;
        margin-bottom: 1.7rem;
        box-shadow: 0 18px 40px rgba(133, 145, 114, 0.24);
        border: 2.5px solid rgba(255, 255, 255, 0.8);
        background: #FFFDF8;
    }
    .split-hero-left {
        flex: 1.25 1 420px;
        background: linear-gradient(135deg, #8DA680 0%, #B4C19B 45%, #F29B7E 100%);
        padding: 2.8rem 2.5rem;
        color: #FFFFFF;
        display: flex;
        flex-direction: column;
        justify-content: center;
        position: relative;
    }
    .split-hero-right {
        flex: 1 1 340px;
        background: linear-gradient(145deg, #FFF8E3 0%, #FCE29C 55%, #FDE5D9 100%);
        padding: 1.8rem 1.5rem;
        display: flex;
        align-items: center;
        justify-content: center;
        position: relative;
        min-height: 290px;
        border-left: 2px dashed rgba(217, 166, 94, 0.45);
    }
    .hero-pill {
        display: inline-block;
        width: fit-content;
        background: rgba(255, 255, 255, 0.25);
        backdrop-filter: blur(6px);
        border: 1px solid rgba(255, 255, 255, 0.45);
        padding: 6px 15px;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 700;
        margin-bottom: 0.95rem;
    }
    .hero-logo-title {
        font-family: 'Comfortaa', cursive, sans-serif !important;
        color: #FFFFFF !important;
        font-size: 3.4rem !important;
        font-weight: 700 !important;
        margin: 0 0 0.65rem 0 !important;
        text-shadow: 0 4px 14px rgba(68, 52, 38, 0.22);
        letter-spacing: 0.5px;
        display: flex;
        align-items: baseline;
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
        font-size: 1.08rem;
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
        background: rgba(255, 253, 248, 0.92);
        color: #4E6B41;
        font-size: 0.82rem;
        font-weight: 700;
        padding: 5px 12px;
        border-radius: 12px;
        box-shadow: 0 3px 8px rgba(0, 0, 0, 0.08);
    }

    /* Композиция стикеров в правой части баннера */
    .sticker-stage {
        position: relative;
        width: 100%;
        max-width: 380px;
        height: 255px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .sticker-main {
        z-index: 2;
        animation: floatSlow 5.5s ease-in-out infinite;
        transition: transform 0.3s ease;
    }
    .sticker-main:hover {
        transform: scale(1.06) rotate(2deg);
    }
    .sticker-top-right {
        position: absolute;
        top: -8px;
        right: -4px;
        z-index: 3;
        animation: floatAlt 4.8s ease-in-out infinite;
        transition: transform 0.3s ease;
    }
    .sticker-top-right:hover {
        transform: scale(1.12) rotate(-6deg);
    }
    .sticker-bottom-left {
        position: absolute;
        bottom: -10px;
        left: -6px;
        z-index: 3;
        animation: floatAlt 5.2s ease-in-out infinite reverse;
        transition: transform 0.3s ease;
    }
    .sticker-bottom-left:hover {
        transform: scale(1.12) rotate(5deg);
    }
    .sparkle-dot {
        position: absolute;
        color: #E89B3C;
        font-size: 1.25rem;
        font-weight: 800;
        user-select: none;
        opacity: 0.85;
    }

    /* === АНИМАЦИЯ ПОЯВЛЕНИЯ КАРТОЧЕК ПРИ ПРОКРУТКЕ === */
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

    /* Блок краткого описания под баннером */
    .about-box {
        background: rgba(255, 255, 255, 0.94);
        backdrop-filter: blur(6px);
        border-radius: 20px;
        padding: 1.6rem 2rem;
        border: 1.5px solid #DCE6D5;
        border-left: 6px solid #9DB391;
        box-shadow: 0 6px 20px rgba(114, 143, 100, 0.08);
        margin-bottom: 1.8rem;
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

    /* Карточки-таблички с описанием функций */
    .feature-table-card {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 1.5rem 1.6rem;
        border: 1px solid #EAE4D7;
        box-shadow: 0 8px 22px rgba(120, 105, 85, 0.06);
        height: 100%;
        margin-bottom: 0.6rem;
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

    /* Карточки ветклиник и приютов */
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

    /* Кнопки и внутренние элементы модулей */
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
    }
    .trust-banner {
        background: linear-gradient(135deg, #F2F7EF 0%, #FFF7E2 100%);
        border: 1.5px solid #D3E0CB;
        border-radius: 16px;
        padding: 1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .pet-speech {
        background: #FFF9E6;
        border: 1px solid #F7DF9B;
        border-left: 5px solid #F69D82;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-top: 0.8rem;
        color: #2E2D29;
        line-height: 1.55;
    }
    .diploma-card {
        background: linear-gradient(135deg, #FCE29C 0%, #FDECE6 52%, #EBF2E7 100%);
        border: 2px solid #9DB391;
        border-radius: 18px;
        padding: 1.8rem;
        text-align: center;
        margin-top: 0.5rem;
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

# База клиник и приютов Алматы для нижней секции главной страницы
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

# Сценарии для детской игры "Голос хвостатого"
PET_PROFILES = {
    "kitten": {
        "title": "🐱 Котёнок Пушок (3 месяца)",
        "bio": "Пушок только вчера приехал из приюта. Всё вокруг кажется ему огромным и незнакомым, поэтому он прижимает ушки и прячется.",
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
        "title": "🐶 Щенок Рекс (4 месяца)",
        "bio": "Рекс жил на улице, прежде чем попал в приют. Он очень хочет дружить, но пока осторожничает и боится резких взмахов руками.",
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
        prompt = (
            f"Ты играешь роль питомца ({pet_title}) в детской обучающей игре про эмпатию к животным (возраст ребёнка 7–11 лет). "
            f"Ситуация: {situation}. Действие ребёнка: {action_text}. "
            f"Изменение доверия: {fixed_delta:+d}. "
            "Ответь от первого лица глазами питомца (3–4 коротких, добрых и понятных ребёнку предложения). "
            "Объясни, что ты почувствовал (почему обрадовался или почему испугался) и как язык тела животных это показывает. Без нравоучений."
        )
    else:
        prompt = (
            f"Ты играешь роль питомца ({pet_title}) в детской обучающей игре про эмпатию к животным (возраст ребёнка 7–11 лет). "
            f"Ситуация: {situation}. Ребёнок предложил свой вариант действия: «{action_text}». "
            "Оцени, насколько бережным, спокойным и безопасным для животного было это действие. "
            "В самом начале ответа напиши строго один тег: [+1] если действие доброе и бережное, [0] если нейтральное, или [-1] если оно может напугать или навредить питомцу. "
            "После тега ответь от первого лица глазами питомца (3–4 коротких, тёплых предложения), объяснив свои чувства."
        )

    try:
        raw = ask_gemini(prompt)
        if fixed_delta is None:
            match = re.search(r"\[([+-]?[01])\]", raw)
            delta = int(match.group(1)) if match else 1
            clean_text = re.sub(r"\[[+-]?[01]\]", "", raw).strip()
            return delta, clean_text
        return fixed_delta, raw.strip()
    except Exception:
        if fixed_delta is not None and fallback_reply:
            return fixed_delta, fallback_reply
        return 1, "Спасибо, что стараешься понять меня и заботишься обо мне! Когда рядом добрый человек, мне становится намного спокойнее."

# --- ЛЕВОЕ ВЫДВИЖНОЕ ОКНО (БОКОВОЕ МЕНЮ ФУНКЦИЙ) ---
with st.sidebar:
    st.markdown(f"""
    <div class="sidebar-brand">
        <div class="sidebar-brand-title">Эмп{LOGO_PAW_SVG}тика</div>
        <p>Инструменты ИИ и заботы</p>
    </div>
    """, unsafe_allow_html=True)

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
# СТРАНИЦА 0: ГЛАВНАЯ (РАЗДЕЛЬНЫЙ БАННЕР СО СТИКЕРАМИ + АНИМАЦИЯ КАРТОЧЕК)
# =====================================================================
if current == PAGES[0]:
    # 1. Раздельный Hero-баннер: слева логотип и описание, справа стикеры кошек и собак
    st.markdown(f"""
    <div class="split-hero">
        <div class="split-hero-left">
            <div class="hero-pill">🐾 AI-платформа заботы • Vision + Machine Learning</div>
            <h1 class="hero-logo-title">Эмп{LOGO_PAW_SVG}тика</h1>
            <p class="hero-subtitle">
                Умный и добрый помощник для владельцев питомцев, волонтёров приютов и детей: от первичного осмотра по фото до поиска любящего дома.
            </p>
            <div class="hero-tags-row">
                <span class="hero-mini-tag">🩺 Осмотр по фото</span>
                <span class="hero-mini-tag">📱 Посты приютам</span>
                <span class="hero-mini-tag">🥣 Подбор корма</span>
                <span class="hero-mini-tag">🎮 Детям 7–11 лет</span>
            </div>
        </div>
        <div class="split-hero-right">
            <div class="sticker-stage">
                <span class="sparkle-dot" style="top: 12px; left: 18px;">✦</span>
                <span class="sparkle-dot" style="bottom: 24px; right: 20px;">✦</span>
                <span class="sparkle-dot" style="top: 44%; left: 6px; font-size: 0.9rem;">•</span>
                <div class="sticker-top-right" title="Котёнок-стикер">{STICKER_CHIBI_CAT_SVG}</div>
                <div class="sticker-main" title="Друзья навсегда">{STICKER_FRIENDS_SVG}</div>
                <div class="sticker-bottom-left" title="Счастливый щенок">{STICKER_GOLDEN_PUP_SVG}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 2. Краткое описание сайта (с анимацией появления при прокрутке)
    st.markdown("""
    <div class="about-box reveal-card">
        <h3>О платформе «Эмпатика»</h3>
        <p>
            Каждый день сотни бездомных кошек и собак ищут дом, а владельцы сталкиваются с вопросами здоровья и правильного питания своих любимцев.
            <b>«Эмпатика»</b> объединяет мультимодальный искусственный интеллект и алгоритмы машинного обучения в одном тёплом сервисе: помогает вовремя заметить тревожные симптомы по фотографии, оформлять душевные анкеты для пристройства животных из приютов, подбирать сбалансированный корм под бюджет и воспитывать в детях доброту через интерактивный диалог с питомцем.
            <i>Откройте нужное окно инструментов в меню слева или выберите функцию ниже.</i>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # 3. Описания функций в табличках (карточках) с анимацией при прокрутке
    st.markdown("### ✨ Основные возможности платформы")
    row1_c1, row1_c2 = st.columns(2, gap="large")

    with row1_c1:
        st.markdown("""
        <div class="feature-table-card reveal-card" style="border-top: 5px solid #9DB391;">
            <span class="feature-badge" style="background:#EBF2E7; color:#4E6B41;">Компьютерное зрение • Gemini AI</span>
            <h4>🩺 Анализ симптомов по фото</h4>
            <p>Загрузите снимок проблемной зоны или опишите поведение питомца. Нейросеть оценит визуальные признаки, подскажет уровень срочности визита к ветеринару (🟢 / 🟡 / 🔴) и даст безопасные первичные рекомендации.</p>
            <div class="feature-specs">
                <b>Входные данные:</b> фото (JPG/PNG) + описание симптомов<br>
                <b>Результат:</b> структурированный разбор и индикатор срочности
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Открыть анализ симптомов →", key="btn_f1", use_container_width=True):
            go_to(PAGES[1])

    with row1_c2:
        st.markdown("""
        <div class="feature-table-card reveal-card" style="border-top: 5px solid #F69D82;">
            <span class="feature-badge" style="background:#FDECE6; color:#BD593D;">Генеративный ИИ • Помощь приютам</span>
            <h4>📱 Генератор постов для пристройства</h4>
            <p>Помогает волонтёрам быстро создавать трогательные анкеты для Instagram и соцсетей. ИИ сам подмечает милые детали внешности на фото, подстраивает стиль текста и добавляет хэштеги для поиска хозяев.</p>
            <div class="feature-specs">
                <b>Входные данные:</b> фото питомца, кличка, характер и стиль текста<br>
                <b>Результат:</b> готовый пост с возможностью скачать в .txt
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Открыть генератор постов →", key="btn_f2", use_container_width=True):
            go_to(PAGES[2])

    st.write("")
    row2_c1, row2_c2 = st.columns(2, gap="large")

    with row2_c1:
        st.markdown("""
        <div class="feature-table-card reveal-card" style="border-top: 5px solid #F2C96B;">
            <span class="feature-badge" style="background:#FEF5DC; color:#8F6914;">Machine Learning • Алгоритм KNN</span>
            <h4>🥣 Умный ML-подбор рациона</h4>
            <p>Алгоритм ближайших соседей (K-Nearest Neighbors) анализирует базу из 52 реальных кормов с учётом вида животного, возраста, гипоаллергенности и вашего бюджета, рассчитывая процент совпадения.</p>
            <div class="feature-specs">
                <b>База данных:</b> 52 позиции (масс-маркет, премиум, холистики)<br>
                <b>Результат:</b> топ-3 оптимальных корма с ценой в тенге
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Открыть подбор рациона →", key="btn_f3", use_container_width=True):
            go_to(PAGES[3])

    with row2_c2:
        st.markdown("""
        <div class="feature-table-card reveal-card" style="border-top: 5px solid #E5987E;">
            <span class="feature-badge" style="background:#F4EFE6; color:#5B784E;">Интерактивный квест • Детям 7–11 лет</span>
            <h4>🎮 «Голос хвостатого» — тренажёр эмпатии</h4>
            <p>Обучающая мини-игра, где ИИ отвечает от лица напуганного котёнка или щенка из приюта. Ребёнок учится понимать язык тела животных, уважать их границы и зарабатывает 5 сердечек доверия.</p>
            <div class="feature-specs">
                <b>Герои:</b> котёнок Пушок и щенок Рекс (5 жизненных сцен)<br>
                <b>Результат:</b> живой диалог с питомцем и диплом друга животных
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Запустить детскую игру →", key="btn_f4", use_container_width=True):
            go_to(PAGES[4])

    st.divider()

    # 4. Нижняя секция при прокрутке: ветеринарные клиники и приюты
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
            st.markdown(f"""
            <div class="place-card reveal-card">
                <span class="{badge_cls}">{icon} {place['category']}</span>
                <h4 style="margin: 0.2rem 0 0.5rem 0; color: #2E352B;">{place['name']}</h4>
                <p style="margin: 0 0 0.35rem 0; color: #3F3D38; font-size: 0.92rem;">📍 <b>Адрес:</b> {place['address']}</p>
                <p style="margin: 0 0 0.35rem 0; color: #3F3D38; font-size: 0.92rem;">🕒 <b>Режим работы:</b> {place['hours']}</p>
                <p style="margin: 0 0 0.5rem 0; color: #5B784E; font-size: 0.92rem;">📞 <b>Телефон:</b> {place['phone']}</p>
                <p style="margin: 0; color: #6B6860; font-size: 0.88rem;">{place['services']}</p>
            </div>
            """, unsafe_allow_html=True)

    # Скрипт плавной анимации карточек при прокрутке страницы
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
                st.markdown("""
                <div class="empty-state">
                    <div class="empty-state-icon">🩺</div>
                    <p><b>Здесь появится разбор состояния питомца</b><br>Загрузите фото или опишите симптомы слева.</p>
                </div>
                """, unsafe_allow_html=True)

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
                st.markdown("""
                <div class="empty-state">
                    <div class="empty-state-icon">📱</div>
                    <p><b>Здесь появится готовый пост для пристройства</b><br>Добавьте фото и пару слов о характере животного.</p>
                </div>
                """, unsafe_allow_html=True)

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
            st.markdown(f"""
            <div class="food-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-size: 1.15rem; font-weight: 700; color: #2E352B;">{row['Название']}</span>
                    <span style="font-size: 1.1rem; font-weight: 700; color: #BD593D;">{row['Цена_тг']:,} ₸</span>
                </div>
                <div style="margin-bottom: 8px;">
                    <span class="food-tag">Точность совпадения: {match_score}%</span>
                    <span class="food-tag">{hypo_tag}</span>
                </div>
                <p style="margin: 0; color: #4D4B45; font-size: 0.95rem;">{row['Описание']}</p>
            </div>
            """, unsafe_allow_html=True)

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

    pet = PET_PROFILES[st.session_state.game_pet]
    hearts = st.session_state.game_hearts
    hearts_visual = "❤️" * hearts + "🤍" * (5 - hearts)

    top_g1, top_g2 = st.columns([1.4, 1], gap="medium")
    with top_g1:
        st.markdown(f"""
        <div class="trust-banner">
            <div style="font-size: 0.85rem; color: #5B784E; font-weight: 700;">ШКАЛА ДОВЕРИЯ ПИТОМЦА</div>
            <div style="font-size: 1.7rem; letter-spacing: 3px; margin: 4px 0;">{hearts_visual} <span style="font-size: 1rem; color: #2E352B; font-weight: 700;">({hearts} из 5)</span></div>
            <div style="font-size: 0.88rem; color: #4D4B45;">Помоги питомцу из приюта почувствовать себя в безопасности, чтобы набрать 5 сердечек!</div>
        </div>
        """, unsafe_allow_html=True)
    with top_g2:
        with st.container(border=True):
            st.markdown("**Выбери подопечного:**")
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                if st.button("🐱 Котёнок Пушок", use_container_width=True, type="primary" if st.session_state.game_pet == "kitten" else "secondary"):
                    reset_game("kitten")
                    st.rerun()
            with p_col2:
                if st.button("🐶 Щенок Рекс", use_container_width=True, type="primary" if st.session_state.game_pet == "puppy" else "secondary"):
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
                if is_victory and not st.session_state.game_celebrated:
                    st.balloons()
                    st.session_state.game_celebrated = True
                    add_to_history("🎮 Голос хвостатого", f"Победа в квесте: {pet['title']}", f"Набрано {hearts} из 5 сердечек доверия!")

                badge_title = "🏆 Диплом: Юный друг животных!" if hearts >= 4 else "🌱 Отличное начало дружбы!"
                badge_desc = (
                    f"Ты набрал {hearts} из 5 сердечек! {pet['title']} теперь полностью доверяет тебе, "
                    "потому что ты умеешь уважать его границы, не пугаешь резкими движениями и заботишься с терпением."
                )
                st.markdown(f"""
                <div class="diploma-card">
                    <h3 style="color: #4E6B41; margin-top: 0;">{badge_title}</h3>
                    <div style="font-size: 1.6rem; margin: 0.5rem 0;">{hearts_visual}</div>
                    <p style="color: #3F3D38; font-size: 0.98rem;">{badge_desc}</p>
                </div>
                """, unsafe_allow_html=True)
                st.write("")
                if st.button("🔄 Сыграть ещё раз", type="primary", use_container_width=True):
                    reset_game(st.session_state.game_pet)
                    st.rerun()
            else:
                scene = pet["scenes"][st.session_state.game_step]
                st.markdown(f"**Ситуация {st.session_state.game_step + 1} из {len(pet['scenes'])}:**")
                st.info(scene["situation"])

                st.markdown("**Как ты поступишь?**")
                for idx, (opt_text, opt_delta, fallback) in enumerate(scene["options"]):
                    if st.button(opt_text, key=f"opt_{st.session_state.game_pet}_{st.session_state.game_step}_{idx}", use_container_width=True):
                        with st.spinner(f"{pet['title']} прислушивается к тебе..."):
                            delta, reply = generate_pet_reaction(pet["title"], scene["situation"], opt_text, opt_delta, fallback)
                            st.session_state.game_hearts = max(1, min(5, st.session_state.game_hearts + delta))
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
                            st.session_state.game_hearts = max(1, min(5, st.session_state.game_hearts + delta))
                            st.session_state.game_last_delta = delta
                            st.session_state.game_last_reply = reply
                            st.session_state.game_step += 1
                            st.rerun()

    with game_col2:
        with st.container(border=True):
            st.markdown("#### 💬 Что говорит и чувствует питомец")
            if st.session_state.game_last_reply:
                if st.session_state.game_last_delta > 0:
                    st.success("❤️ +1 сердечко доверия! Питомец почувствовал твою заботу.")
                elif st.session_state.game_last_delta < 0:
                    st.warning("💔 -1 сердечко доверия. Питомец немного испугался — попробуй действовать мягче!")
                else:
                    st.info("🤍 Доверие сохранилось. Питомец присматривается к тебе.")

                st.markdown(f"""
                <div class="pet-speech">
                    <b>{pet['title']}:</b><br><br>
                    «{st.session_state.game_last_reply}»
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="empty-state">
                    <div class="empty-state-icon">🐾</div>
                    <p><b>Выбери действие слева</b><br>
                    ИИ озвучит мысли и чувства питомца, чтобы помочь тебе понять, что ему нравится, а чего он боится.</p>
                </div>
                """, unsafe_allow_html=True)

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
            st.markdown("""
            <div class="empty-state">
                <div class="empty-state-icon">🕒</div>
                <p><b>История обращений пока пуста</b><br>
                Все проведённые осмотры по фото, сгенерированные анкеты и игровые достижения сохраняются здесь в течение сессии.</p>
            </div>
            """, unsafe_allow_html=True)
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
