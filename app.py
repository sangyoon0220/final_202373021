"""app.py — 대여소 하루 조건을 넣으면 대여가 많음/적음인지 보여 주는 Streamlit 화면.

명세 네 칸 (12장)
- 입력: 화면에서 고른 요일, 대여소 유형, 거치대 수, 기온, 강수량, 풍속 / results/model.joblib
- 출력: 예측 결과(많음/적음)와 많음일 확률, 범위 경고, 한계 안내문
- 하면 안 되는 일: 있을 수 없는 값(거치대 0개 이하, 음수 강수량·풍속 등)으로 예측 결과를 보여 주는 것,
  모델을 앱 안에서 다시 학습하는 것
- 실패 시 동작: 모델 파일이 없으면 오류 안내를 보여 주고 멈춘다
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL = Path(__file__).parent / "results" / "model.joblib"

# README 6절과 같은 내용
LIMITS = [
    "이 앱은 서울시 실제 기록이 아니라 수업용 가상 데이터(560줄)로 배웠습니다. 실제 대여소 운영 판단에 쓰면 안 됩니다.",
    "배운 범위(기온 -6.0도부터 36.4도까지, 거치대 8개부터 29개까지, 강수량 0mm부터 50.3mm까지, 풍속 0.1m/s부터 13.2m/s까지) 밖의 조건은 예측을 믿기 어렵습니다.",
    "날짜·계절·공휴일·행사·주변 대여소 상황은 입력에 없어서 모델이 반영하지 못합니다.",
    "테스트 정확도는 약 0.90이라 10번 중 1번 정도는 틀리며, 특히 '적음'인 날을 '많음'으로 잘못 말하는 경우가 더 많습니다.",
]

DAYS = ["월", "화", "수", "목", "금", "토", "일"]

st.set_page_config(page_title="따릉이 대여 예측", page_icon="🚲")
st.title("🚲 따릉이 대여 예측")
st.caption("대여소의 하루 조건을 넣으면 그날 대여가 「많음」인지 「적음」인지 분류합니다.")

if not MODEL.exists():
    st.error("results/model.joblib이 없습니다. 먼저 python clean.py, python train.py를 실행하세요.")
    st.stop()

saved = joblib.load(MODEL)
model, ranges = saved["model"], saved["ranges"]

col1, col2 = st.columns(2)
with col1:
    day = st.selectbox("요일", DAYS)
    kind = st.selectbox("대여소 유형", saved["types"])
    racks = st.number_input("거치대 수(개)", value=17, step=1)
with col2:
    temp = st.number_input("기온(도)", value=20.0, step=0.5)
    rain = st.number_input("강수량(mm)", value=0.0, step=0.5)
    wind = st.number_input("풍속(m/s)", value=2.5, step=0.5)

# 1) 있을 수 없는 값은 거절한다
errors = []
if racks <= 0:
    errors.append("거치대 수는 1개 이상이어야 합니다.")
if rain < 0:
    errors.append("강수량은 0보다 작을 수 없습니다.")
if wind < 0:
    errors.append("풍속은 0보다 작을 수 없습니다.")
if not -40 <= temp <= 50:
    errors.append("서울 기온으로 있을 수 없는 값입니다 (-40~50도만 받습니다).")

# 2) 배운 범위 밖이면 경고만 하고 예측은 보여 준다
values = {"거치대수": racks, "기온": temp, "강수량": rain, "풍속": wind}
warns = [f"{k} {v}은(는) 배운 범위({lo}~{hi}) 밖입니다. 예측을 믿기 어렵습니다."
         for k, v in values.items()
         for lo, hi in [ranges[k]] if not lo <= v <= hi]

st.divider()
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
    st.subheader(f"예측 결과: 대여 **{pred}**")
    st.write(f"많음일 확률: {p:.0%}  ·  사용 모델: {saved['name']} (테스트 정확도 {saved['test_acc']:.3f})")

st.divider()
st.markdown("#### ⚠️ 이 앱의 한계")
for t in LIMITS:
    st.markdown(f"- {t}")
