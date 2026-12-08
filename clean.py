"""clean.py — raw/따릉이_B.csv를 읽어 고친 데이터를 data/clean.csv로 저장한다.

명세 네 칸 (12장)
- 입력: raw/따릉이_B.csv (원본, 이 파일은 고치지 않는다)
- 출력: data/clean.csv, 그리고 화면에 결함별로 몇 줄을 고쳤는지 출력
- 하면 안 되는 일: 원본 파일 수정, 결측값을 여기서 평균/중앙값으로 채우기
  (채우기는 train.py에서 훈련 데이터만 보고 한다), 개인정보 열 남기기
- 실패 시 동작: 원본 파일이 없거나 필요한 열이 없으면 이유를 출력하고 종료 코드 1로 끝낸다
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("raw/따릉이_B.csv")
OUT = Path("data/clean.csv")

NEED = ["날짜", "요일", "대여소번호", "대여소유형", "거치대수",
        "기온", "강수량", "풍속", "담당자연락처", "대여건수", "대여수준"]

# 대여수준 '많음'은 대여건수 36건 이상이라는 규칙을 따른다 (원본 618줄 중 599줄이 이 규칙과 일치)
LABEL_CUT = 36

DAY_MAP = {
    "월": "월", "화": "화", "수": "수", "목": "목", "금": "금", "토": "토", "일": "일",
    "월요일": "월", "화요일": "화", "수요일": "수", "목요일": "목",
    "금요일": "금", "토요일": "토", "일요일": "일",
    "Mon": "월", "Tue": "화", "Wed": "수", "Thu": "목",
    "Fri": "금", "Sat": "토", "Sun": "일",
}


def main():
    if not RAW.exists():
        print(f"[오류] 원본 파일이 없습니다: {RAW}  (raw/ 폴더에 따릉이_B.csv를 넣으세요)")
        sys.exit(1)

    df = pd.read_csv(RAW, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = [c for c in NEED if c not in df.columns]
    if missing:
        print(f"[오류] 필요한 열이 없습니다: {missing}")
        sys.exit(1)

    print(f"원본: {len(df)}줄, {df.shape[1]}열")

    # 1) 요일 표기 통일 (월/월요일/Mon 이 섞여 있음)
    before = (~df["요일"].isin(list("월화수목금토일"))).sum()
    df["요일"] = df["요일"].str.strip().map(DAY_MAP)
    if df["요일"].isna().any():
        print("[오류] 알 수 없는 요일 표기가 있습니다")
        sys.exit(1)
    print(f"[1] 요일: 표기가 다른 {before}줄을 월~일 한 글자로 통일")

    # 2) 기온 뒤에 붙은 '도' 글자 제거
    n_do = df["기온"].str.contains("도").sum()
    df["기온"] = df["기온"].str.replace("도", "", regex=False).str.strip()
    print(f"[2] 기온: '도'가 붙은 {n_do}줄에서 글자를 지우고 숫자로 바꿈")

    # 숫자 열 변환 (빈칸은 NaN)
    for c in ["거치대수", "기온", "강수량", "풍속", "대여건수"]:
        df[c] = pd.to_numeric(df[c].replace("", np.nan))

    # 3) 기온 -99 = 결측 코드
    n99 = (df["기온"] == -99).sum()
    df.loc[df["기온"] == -99, "기온"] = np.nan
    print(f"[3] 기온: -99(결측 표시) {n99}줄을 빈 값으로 바꿈 (채우기는 train.py에서 훈련 데이터 중앙값으로)")

    # 4) 강수량 빈칸
    print(f"[4] 강수량: 빈칸 {df['강수량'].isna().sum()}줄은 빈 값으로 둠 (채우기는 train.py에서)")

    # 5) 거치대수 음수 -> 부호 오류. 같은 대여소 다른 날의 값과 절댓값이 같은지 확인한 뒤 고친다
    neg = df["거치대수"] < 0
    same = df.assign(k=df["거치대수"].abs()).groupby("대여소번호")["k"].nunique().max() == 1
    df.loc[neg, "거치대수"] = df.loc[neg, "거치대수"].abs()
    print(f"[5] 거치대수: 음수 {neg.sum()}줄을 양수로 바꿈 (같은 대여소의 다른 날 값과 같음: {same})")

    # 6) 완전히 같은 줄 (표기를 통일한 뒤에 비교해야 숨은 중복도 잡힌다)
    n_dup = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[6] 중복: 완전히 같은 줄 {n_dup}줄 삭제")

    # 7) 같은 날 같은 대여소인데 날씨·대여건수가 다른 줄 -> 어느 쪽이 맞는지 알 수 없어 모두 삭제
    conflict = df.duplicated(["날짜", "대여소번호"], keep=False)
    print(f"[7] 충돌: 같은 날·같은 대여소인데 값이 다른 {conflict.sum()}줄 삭제")
    df = df[~conflict].reset_index(drop=True)

    # 8) 정답(대여수준)과 대여건수가 규칙(36건 이상=많음)과 어긋나는 줄 -> 정답 오류로 보고 삭제
    rule = np.where(df["대여건수"] >= LABEL_CUT, "많음", "적음")
    wrong = df["대여수준"] != rule
    print(f"[8] 정답 오류: 대여건수와 대여수준이 맞지 않는 {wrong.sum()}줄 삭제")
    df = df[~wrong].reset_index(drop=True)

    # 9) 개인정보 열 삭제
    df = df.drop(columns=["담당자연락처"])
    print("[9] 담당자연락처: 휴대폰 번호(개인정보) 열 삭제")

    # 10) 정답 누설 열 삭제 (대여건수로 정답을 만들었으므로 입력에 넣으면 안 된다)
    df = df.drop(columns=["대여건수"])
    print("[10] 대여건수: 정답을 그대로 알려 주는 열(누설)이라 삭제")

    # 입력 6개 + 정답만 남긴다 (날짜, 대여소번호는 앱 입력에 없는 식별 정보)
    df = df[["요일", "대여소유형", "거치대수", "기온", "강수량", "풍속", "대여수준"]]

    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"저장: {OUT}  {len(df)}줄, {df.shape[1]}열")
    print("정답 비율:", df["대여수준"].value_counts().to_dict())
    print("남은 빈 값:", df.isna().sum()[df.isna().sum() > 0].to_dict())


if __name__ == "__main__":
    main()
