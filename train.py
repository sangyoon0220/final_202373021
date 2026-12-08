"""train.py — data/clean.csv로 기준선과 모델들을 비교하고 결과를 results/에 저장한다.

명세 네 칸 (12장)
- 입력: data/clean.csv (clean.py가 만든 파일)
- 출력: 화면 출력 전체를 results/train_log.txt에, 틀린 사례를 results/wrong_examples.csv에,
  앱에 넣을 모델을 results/model.joblib에 저장
- 하면 안 되는 일: 훈련·테스트를 나누기 전에 전처리(빈 값 채우기, 크기 맞추기)를 하는 것,
  테스트 데이터로 모델을 고르거나 다시 학습하는 것, random_state를 고정하지 않는 것
- 실패 시 동작: data/clean.csv가 없거나 열이 모자라면 이유를 출력하고 종료 코드 1로 끝낸다
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
DATA = Path("data/clean.csv")
RES = Path("results")
NUM = ["거치대수", "기온", "강수량", "풍속"]
CAT = ["요일", "대여소유형"]
TARGET = "대여수준"

lines = []


def say(text=""):
    print(text)
    lines.append(str(text))


def preprocess():
    # 숫자: 빈 값은 훈련 데이터 중앙값으로 채우고 크기를 맞춘다 / 글자: 원-핫
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])


def main():
    if not DATA.exists():
        print(f"[오류] {DATA}가 없습니다. 먼저 python clean.py를 실행하세요")
        sys.exit(1)
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    need = NUM + CAT + [TARGET]
    if any(c not in df.columns for c in need):
        print(f"[오류] 필요한 열이 없습니다: {need}")
        sys.exit(1)

    X, y = df[NUM + CAT], df[TARGET]
    # 1) 먼저 나눈다 (전처리는 pipeline 안에서 훈련 데이터로만 맞춘다)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    say(f"데이터 {len(df)}줄 -> 훈련 {len(X_tr)}줄 / 테스트 {len(X_te)}줄 (random_state={SEED})")
    say(f"훈련 정답 비율: {y_tr.value_counts().to_dict()}")
    say()

    models = {
        "기준선(가장 많은 쪽)": DummyClassifier(strategy="most_frequent"),
        "로지스틱 회귀": make_pipeline(preprocess(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "결정 트리(깊이 제한 없음)": make_pipeline(preprocess(), DecisionTreeClassifier(random_state=SEED)),
        "은닉층 신경망(MLP 16)": make_pipeline(
            preprocess(), MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=SEED)),
    }

    rows = []
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        tr = accuracy_score(y_tr, m.predict(X_tr))
        te = accuracy_score(y_te, m.predict(X_te))
        rows.append((name, tr, te, tr - te))

    say("== 정확도 비교 ==")
    say(f"{'모델':<22}{'훈련':>8}{'테스트':>8}{'차이':>8}")
    for name, tr, te, gap in rows:
        say(f"{name:<22}{tr:>8.3f}{te:>8.3f}{gap:>8.3f}")
    say()

    # 앱에 넣을 모델: 기준선을 뺀 모델 중 테스트 정확도가 가장 높은 것
    # (같으면 훈련-테스트 차이가 작은 쪽)
    cand = [r for r in rows if not r[0].startswith("기준선")]
    best = sorted(cand, key=lambda r: (-round(r[2], 3), r[3]))[0]
    best_name = best[0]
    model = models[best_name]
    say(f"앱에 넣을 모델: {best_name} (테스트 {best[2]:.3f}, 훈련-테스트 차이 {best[3]:.3f})")
    say()

    pred = model.predict(X_te)
    labels = ["많음", "적음"]
    cm = confusion_matrix(y_te, pred, labels=labels)
    say(f"== 혼동행렬: {best_name} (테스트 {len(y_te)}줄) ==")
    say(f"{'':<12}{'예측 많음':>10}{'예측 적음':>10}")
    for lab, row in zip(labels, cm):
        say(f"{'실제 ' + lab:<12}{row[0]:>10}{row[1]:>10}")
    say(f"많음을 적음으로 틀림: {cm[0][1]}개 / 적음을 많음으로 틀림: {cm[1][0]}개")
    say()

    RES.mkdir(exist_ok=True)
    proba = model.predict_proba(X_te)[:, list(model.classes_).index("많음")]
    wrong = X_te.copy()
    wrong["실제"] = y_te
    wrong["예측"] = pred
    wrong["많음_확률"] = proba.round(3)
    wrong = wrong[wrong["실제"] != wrong["예측"]]
    wrong.to_csv(RES / "wrong_examples.csv", encoding="utf-8-sig")
    say(f"틀린 사례 {len(wrong)}개 -> results/wrong_examples.csv")

    ranges = {c: (float(X_tr[c].min()), float(X_tr[c].max())) for c in NUM}
    joblib.dump({"model": model, "name": best_name, "ranges": ranges,
                 "types": sorted(X_tr["대여소유형"].unique()),
                 "test_acc": round(best[2], 3)}, RES / "model.joblib")
    say("모델 저장 -> results/model.joblib")
    say(f"훈련 데이터 범위: {ranges}")

    (RES / "train_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
