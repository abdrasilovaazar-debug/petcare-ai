import streamlit as st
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
    initial_sidebar_state="collapsed"
)

# Инициализация состояния сессии (история + мини-игра)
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

def add_to_history(module_name, query_summary, result_text):
    kz_time = datetime.now(timezone(timedelta(hours=5))).strftime("%H:%M")
    st.session_state.history.append({
        "time": kz_time,
        "module": module_name,
        "query": query_summary,
        "result": result_text
    })

st.markdown("""
<style>
    [data-testid="stToolbar"] {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    .block-container {
        padding-top: 5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1150px;
    }
    .hero-card {
        background: linear-gradient(135deg, #2A7B6F 0%, #1B4D46 100%);
        padding: 2rem 2.2rem;
        border-radius: 18px;
        color: white;
        margin-top: 1rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(42, 123, 111, 0.15);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.82rem;
        margin-bottom: 0.7rem;
    }
    .hero-card h1 {
        color: white !important;
        margin: 0 0 0.5rem 0;
        font-size: 2.1rem;
    }
    .hero-card p {
        color: rgba(255, 255, 255, 0.92);
        margin: 0;
        font-size: 1rem;
        line-height: 1.5;
    }
    .stButton > button[kind="primary"] {
        border-radius: 10px;
        padding: 0.6rem 1.4rem;
        font-weight: 600;
        border: none;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 8px;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        margin-bottom: 1.2rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 14px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #EBF5F3 !important;
        color: #2A7B6F !important;
    }
    .empty-state {
        text-align: center;
        padding: 2.5rem 1rem;
        color: #64748B;
    }
    .empty-state-icon {
        font-size: 2.5rem;
        margin-bottom: 0.6rem;
    }
    .food-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #2A7B6F;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .food-tag {
        display: inline-block;
        background: #EBF5F3;
        color: #2A7B6F;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 12px;
        margin-right: 6px;
    }
    .trust-banner {
        background: #F0FDF9;
        border: 1px solid #CCFBF1;
        border-radius: 14px;
        padding: 1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .pet-speech {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 5px solid #F59E0B;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin-top: 0.8rem;
        color: #1E293B;
        line-height: 1.55;
    }
    .diploma-card {
        background: linear-gradient(135deg, #FEF3C7 0%, #ECFDF5 100%);
        border: 2px solid #2A7B6F;
        border-radius: 16px;
        padding: 1.8rem;
        text-align: center;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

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

st.markdown("""
<div class="hero-card">
    <div class="hero-badge">AI-платформа • Компьютерное зрение + Machine Learning</div>
    <h1>🐾 Эмпатика</h1>
    <p>Интеллектуальный помощник для волонтёров приютов и владельцев питомцев: первичный осмотр по фото, создание анкет для пристройства, ML-подбор рациона и тренажёр эмпатии для детей.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🩺 Анализ симптомов",
    "📱 Посты для пристройства",
    "🥣 ML-подбор рациона",
    "🎮 Голос хвостатого (Детям)",
    f"🕒 История ({len(st.session_state.history)})"
])

# --- МОДУЛЬ 1: АНАЛИЗ СИМПТОМОВ ---
with tab1:
    col1, col2 = st.columns([1, 1.15], gap="large")
    with col1:
        with st.container(border=True):
            st.subheader("1. Исходные данные")
            health_img_file = st.file_uploader("Загрузите фото проблемной зоны или питомца", type=["jpg", "jpeg", "png"], key="health_img")
            if health_img_file:
                st.image(health_img_file, caption="Загруженный снимок", use_container_width=True)
            symptoms_text = st.text_area("Опишите поведение и симптомы", placeholder="Например: кот второй день чешет ухо, появилось покраснение...", height=110)
            analyze_btn = st.button("🔍 Проанализировать состояние", type="primary", use_container_width=True)

    with col2:
        with st.container(border=True):
            st.subheader("2. Заключение ИИ-ассистента")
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

# --- МОДУЛЬ 2: ГЕНЕРАТОР ПОСТОВ ---
with tab2:
    col1, col2 = st.columns([1, 1.15], gap="large")
    with col1:
        with st.container(border=True):
            st.subheader("1. Карточка питомца")
            adopt_img_file = st.file_uploader("Фото питомца для публикации", type=["jpg", "jpeg", "png"], key="adopt_img")
            if adopt_img_file:
                st.image(adopt_img_file, caption="Фото для поста", use_container_width=True)
            pet_name = st.text_input("Кличка и возраст", placeholder="Например: Барсик, 8 месяцев")
            pet_traits = st.text_area("Характер, привычки и история", placeholder="Ласковый, приучен к лотку, привит.", height=110)
            post_tone = st.selectbox("Стиль текста", ["Трогательный и душевный", "Бодрый и позитивный", "Короткий для сторис и объявлений"])
            gen_post_btn = st.button("✨ Сгенерировать пост для соцсетей", type="primary", use_container_width=True)

    with col2:
        with st.container(border=True):
            st.subheader("2. Готовый текст для Instagram")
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

# --- МОДУЛЬ 3: ML-ПОДБОР РАЦИОНА ---
with tab3:
    df = load_food_data()
    with st.container(border=True):
        st.subheader(f"Параметры питомца и бюджет (в каталоге {len(df)} позиций)")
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
                    <span style="font-size: 1.15rem; font-weight: 700; color: #1E293B;">{row['Название']}</span>
                    <span style="font-size: 1.1rem; font-weight: 700; color: #2A7B6F;">{row['Цена_тг']:,} ₸</span>
                </div>
                <div style="margin-bottom: 8px;">
                    <span class="food-tag">Точность совпадения: {match_score}%</span>
                    <span class="food-tag">{hypo_tag}</span>
                </div>
                <p style="margin: 0; color: #475569; font-size: 0.95rem;">{row['Описание']}</p>
            </div>
            """, unsafe_allow_html=True)

# --- МОДУЛЬ 4: ДЕТСКИЙ КВЕСТ ЭМПАТИИ "ГОЛОС ХВОСТАТОГО" ---
with tab4:
    pet = PET_PROFILES[st.session_state.game_pet]
    hearts = st.session_state.game_hearts
    hearts_visual = "❤️" * hearts + "🤍" * (5 - hearts)

    top_g1, top_g2 = st.columns([1.4, 1], gap="medium")
    with top_g1:
        st.markdown(f"""
        <div class="trust-banner">
            <div style="font-size: 0.85rem; color: #2A7B6F; font-weight: 600;">ШКАЛА ДОВЕРИЯ ПИТОМЦА</div>
            <div style="font-size: 1.7rem; letter-spacing: 3px; margin: 4px 0;">{hearts_visual} <span style="font-size: 1rem; color: #1E293B; font-weight: 700;">({hearts} из 5)</span></div>
            <div style="font-size: 0.88rem; color: #475569;">Помоги питомцу из приюта почувствовать себя в безопасности, чтобы набрать 5 сердечек!</div>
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
            st.subheader(pet["title"])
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
                    <h3 style="color: #1B4D46; margin-top: 0;">{badge_title}</h3>
                    <div style="font-size: 1.6rem; margin: 0.5rem 0;">{hearts_visual}</div>
                    <p style="color: #334155; font-size: 0.98rem;">{badge_desc}</p>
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
            st.subheader("💬 Что говорит и чувствует питомец")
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

# --- МОДУЛЬ 5: ИСТОРИЯ ОБРАЩЕНИЙ ---
with tab5:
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
