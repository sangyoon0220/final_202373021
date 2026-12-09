"""app.py — '따릉이가져가!' 대여소 하루 조건을 넣으면 대여가 많음/적음인지 보여 주는 Streamlit 화면.

명세 네 칸 (12장)
- 입력: 화면에서 고른 요일, 대여소 유형, 거치대 수, 기온, 강수량, 풍속 / results/model.joblib
- 출력: 예측 결과(많음/적음)와 많음일 확률, 범위 경고, 한계 안내문
- 하면 안 되는 일: 있을 수 없는 값(거치대 0개 이하, 음수 강수량·풍속 등)으로 예측 결과를 보여 주는 것,
  모델을 앱 안에서 다시 학습하는 것, raw/ 원본을 읽는 것
- 실패 시 동작: 모델 파일이 없으면 오류 안내를 보여 주고 멈춘다
디자인: 색은 .streamlit/config.toml, 카드·글꼴 모양은 아래 STYLE, 캐릭터 그림은 assets/penguins.png
(13장 실습에서 했던 따릉이 대여소 과제 앱의 디자인을 이어서 썼다)
"""
import base64
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL = ROOT / "results" / "model.joblib"
MASCOT = ROOT / "assets" / "penguins.png"

APP_TITLE = "따릉이가져가!"
# README 6절과 같은 내용
LIMITS = [
    "이 앱은 서울시 실제 기록이 아니라 수업용 가상 데이터(560줄)로 배웠습니다. 실제 대여소 운영 판단에 쓰면 안 됩니다.",
    "배운 범위(기온 -6.0도부터 36.4도까지, 거치대 8개부터 29개까지, 강수량 0mm부터 50.3mm까지, 풍속 0.1m/s부터 13.2m/s까지) 밖의 조건은 예측을 믿기 어렵습니다.",
    "날짜·계절·공휴일·행사·주변 대여소 상황은 입력에 없어서 모델이 반영하지 못합니다.",
    "테스트 정확도는 약 0.90이라 10번 중 1번 정도는 틀리며, 특히 '적음'인 날을 '많음'으로 잘못 말하는 경우가 더 많습니다.",
]
DAYS = ["월", "화", "수", "목", "금", "토", "일"]

NAVY = "#1B2F5F"     # 안경 쓴 펭귄 색
MINT = "#5FCFA4"     # 책 읽는 펭귄 색
YELLOW = "#F7B52C"   # 부리·발 색


def image_tag(path: Path, css_class: str) -> str:
    """그림 파일을 HTML 안에 넣을 수 있게 바꾼다. 파일이 없으면 빈 문자열."""
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img class="{css_class}" src="data:image/png;base64,{data}">'


STYLE = f"""
<style>
@import url('https://cdn.jsdelivr.net/gh/innks/NanumSquareRound@master/nanumsquareround.min.css');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp div[data-testid="stMarkdownContainer"] {{
    font-family: 'NanumSquareRound', '나눔스퀘어라운드', sans-serif;
}}
.block-container {{ padding-top: 1.6rem; max-width: 900px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

.hero {{
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, #E9FAF2 0%, #DDF3FB 100%);
    border: 3px solid {NAVY}; border-radius: 28px;
    padding: 28px 32px; margin-bottom: 22px; min-height: 200px;
    box-shadow: 6px 6px 0 {NAVY};
}}
.hero .text {{ position: relative; z-index: 2; max-width: 60%; }}
.hero .tag {{
    display: inline-block; background: {NAVY}; color: white; font-weight: 800;
    font-size: 0.85rem; padding: 4px 12px; border-radius: 999px; margin-bottom: 10px;
}}
.hero h1 {{ font-weight: 800; color: {NAVY}; font-size: 2.7rem; line-height: 1.2; margin: 0 0 8px 0; padding: 0; }}
.hero h1 .mint {{ color: {MINT}; }}
.hero p {{ color: #3E4C6B; margin: 0; font-size: 0.97rem; }}
.hero .chip {{
    display: inline-block; margin-top: 14px; padding: 6px 14px; border-radius: 999px;
    background: {YELLOW}; color: {NAVY}; font-weight: 700; font-size: 0.85rem; border: 2px solid {NAVY};
}}
.hero .mascot {{ position: absolute; right: 14px; bottom: -6px; width: 270px; z-index: 1; animation: bob 3s ease-in-out infinite; }}
.hero .bubble {{
    position: absolute; right: 225px; top: 20px; z-index: 3; background: white; border: 2px solid {NAVY};
    border-radius: 16px; padding: 6px 12px; font-weight: 800; color: {NAVY}; font-size: 0.95rem;
}}
@keyframes bob {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-6px); }} }}

.box-title {{ font-weight: 800; color: {NAVY}; font-size: 1.15rem; margin: 6px 0 8px 0; }}
div[data-testid="stNumberInput"] input, div[data-baseweb="select"] > div {{
    border-radius: 14px !important; border: 2.5px solid {NAVY} !important; background: white !important;
}}
div[data-testid="stNumberInput"] label p, div[data-testid="stSelectbox"] label p {{
    font-weight: 800; color: {NAVY}; font-size: 1rem;
}}

.result {{
    display: flex; align-items: center; gap: 18px; border: 2.5px solid {NAVY}; border-radius: 22px;
    padding: 18px 22px; box-shadow: 4px 4px 0 {NAVY}; margin: 8px 0 14px 0;
}}
.result .emoji {{ font-size: 3rem; line-height: 1; }}
.result .big {{ font-weight: 800; font-size: 1.6rem; color: {NAVY}; }}
.result .big b {{ font-size: 2rem; }}
.result .sub {{ color: #5A6785; font-size: 0.92rem; margin-top: 4px; }}
.result.many {{ background: #E9FAF2; }} .result.many .big b {{ color: #1E9E6A; }}
.result.few  {{ background: #FFF0F2; }} .result.few  .big b {{ color: #E0566B; }}

.limits {{
    background: white; border: 2.5px solid {NAVY}; border-radius: 20px; padding: 14px 22px;
    box-shadow: 4px 4px 0 {NAVY}; margin-top: 10px;
}}
.limits .t {{ font-weight: 800; color: {NAVY}; font-size: 1.1rem; margin-bottom: 6px; }}
.limits ul {{ margin: 0; padding-left: 1.2rem; color: #3E4C6B; font-size: 0.93rem; }}
.limits li {{ margin: 4px 0; }}
.foot {{ color: #7A86A0; font-size: 0.8rem; margin-top: 12px; text-align: center; }}

@media (max-width: 700px) {{
    .hero .text {{ max-width: 100%; }}
    .hero .mascot {{ position: static; width: 190px; display: block; margin: 10px auto -10px; }}
    .hero .bubble {{ display: none; }}
}}
</style>
"""

st.set_page_config(page_title=APP_TITLE, page_icon="🚲", layout="centered")
st.markdown(STYLE, unsafe_allow_html=True)

# ---------- 맨 위 제목 카드 ----------
st.markdown(
    f"""
    <div class="hero">
      <div class="text">
        <span class="tag">🚲 따릉이 대여 예측</span>
        <h1>따릉이<span class="mint">가져가!</span> 🔔</h1>
        <p>대여소의 하루 조건을 넣으면 그날 대여가 「많음」인지 「적음」인지 알려 줍니다.</p>
        <span class="chip">🐧 기말 프로젝트 · B 그룹 데이터</span>
      </div>
      <div class="bubble">오늘은 많이 탈까? 🐧</div>
      {image_tag(MASCOT, "mascot")}
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL.exists():
    st.error("results/model.joblib이 없습니다. 먼저 python clean.py, python train.py를 실행하세요.")
    st.stop()

saved = joblib.load(MODEL)
model, ranges = saved["model"], saved["ranges"]

# ---------- 입력 ----------
st.markdown('<div class="box-title">📝 오늘 조건을 넣어 주세요</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    day = st.selectbox("📅 요일", DAYS)
    kind = st.selectbox("📍 대여소 유형", saved["types"])
    racks = st.number_input("🚲 거치대 수(개)", value=17, step=1)
with col2:
    temp = st.number_input("🌡️ 기온(도)", value=20.0, step=0.5)
    rain = st.number_input("☔ 강수량(mm)", value=0.0, step=0.5)
    wind = st.number_input("🌬️ 풍속(m/s)", value=2.5, step=0.5)

# 1) 있을 수 없는 값은 거절한다
errors = []
if racks <= 0:
    errors.append("거치대 수는 1개 이상이어야 합니다.")
if rain < 0:
    errors.append("강수량은 0보다 작을 수 없습니다.")
if wind < 0:
    errors.append("풍속은 0보다 작을 수 없습니다.")
if not -40 <= temp <= 50:
    errors.append("서울 기온으로 있을 수 없는 값입니다 (-40도에서 50도 사이만 받습니다).")

# 2) 배운 범위 밖이면 경고만 하고 예측은 보여 준다
values = {"거치대수": racks, "기온": temp, "강수량": rain, "풍속": wind}
warns = [f"{k} {v}은(는) 배운 범위({lo}에서 {hi} 사이) 밖입니다. 예측을 믿기 어렵습니다."
         for k, v in values.items()
         for lo, hi in [ranges[k]] if not lo <= v <= hi]

# ---------- 결과 ----------
st.markdown('<div class="box-title">🔮 예측 결과</div>', unsafe_allow_html=True)
if errors:
    for e in errors:
        st.error("입력 오류: " + e)
    st.info("값을 고치면 예측 결과가 나옵니다.")
else:
    for w in warns:
        st.warning(w)
    X = pd.DataFrame([{**values, "요일": day, "대여소유형": kind}])
    pred = model.predict(X)[0]
    p = model.predict_proba(X)[0][list(model.classes_).index("많음")]
    cls, emoji, say = ("many", "😆", "얼른 가져가세요!") if pred == "많음" else ("few", "😌", "여유롭게 탈 수 있어요")
    st.markdown(
        f"""
        <div class="result {cls}">
          <div class="emoji">{emoji}</div>
          <div>
            <div class="big">예측 결과: 대여 <b>{pred}</b></div>
            <div class="sub">{say} · 많음일 확률 {p:.0%} · 사용 모델: {saved['name']} (테스트 정확도 {saved['test_acc']:.3f})</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------- 한계 안내문 ----------
items = "".join(f"<li>{t}</li>" for t in LIMITS)
st.markdown(
    f'<div class="limits"><div class="t">⚠️ 이 앱의 한계</div><ul>{items}</ul></div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="foot">수업용 가상 데이터로 만든 기말 프로젝트 앱입니다.</div>', unsafe_allow_html=True)
