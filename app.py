"""
INBAEJO — 날씨로 선풍기 인기 예측하기 (Streamlit 웹앱)
삼일공업고등학교 2학년 2반 | 모준후 · 김건형 · 손우빈 · 김하율
연결 단원: PART III 3. 냉장고가 아이스크림을 자동으로 주문해 준다면 (선형회귀)

실행:  streamlit run app.py
"""
import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

# ─────────────────────────────────────────────
# STEP 0 기본 설정 (노트북의 설정 영역)
# ─────────────────────────────────────────────
TEAM_NAME = "INBAEJO"
TEAM_MEMBERS = "데이터: 모준후 · 김건형  \n코드: 손우빈 · 김하율  \n해석: 김건형 · 손우빈  \n발표: 김하율 · 모준후"
DEFAULT_ITEM = "선풍기"
DEFAULT_X = "평균기온"
DEFAULT_Y = "검색량"
DEFAULT_PREDICT_X = 33.0
DATA_NOTE = "기상자료개방포털 일별 기온(서울, 지점 108) · 네이버 데이터랩 검색어트렌드 '선풍기'(일간 상대값 0～100)"

st.set_page_config(page_title=f"{TEAM_NAME} | 날씨로 {DEFAULT_ITEM} 인기 예측", page_icon="🌀", layout="wide")

BASE_DIR = Path(__file__).parent
DEFAULT_FILE = BASE_DIR / "my_data.csv"
SEASON_OF_MONTH = {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
                   6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}
SEASON_COLORS = {"봄": "#2ca02c", "여름": "#d62728", "가을": "#ff7f0e", "겨울": "#1f77b4"}
UNIT = {"평균기온": "℃", "최저기온": "℃", "최고기온": "℃", "일교차": "℃", "기온변화량": "℃"}


# ─────────────────────────────────────────────
# 데이터 불러오기 — 위쪽 설명 줄이 있어도 '날짜' 줄을 찾아 읽는다
# ─────────────────────────────────────────────
def _read_raw(name: str, data: bytes) -> pd.DataFrame:
    if name.lower().endswith(".csv"):
        for enc in ["utf-8-sig", "cp949", "utf-8"]:
            try:
                rows = list(csv.reader(io.StringIO(data.decode(enc))))
                width = max(len(r) for r in rows)
                return pd.DataFrame([r + [""] * (width - len(r)) for r in rows])
            except UnicodeDecodeError:
                continue
        raise ValueError("csv 인코딩을 읽을 수 없습니다.")
    return pd.read_excel(io.BytesIO(data), header=None, dtype=str)


def _read_table(name: str, data: bytes) -> pd.DataFrame:
    raw = _read_raw(name, data)
    for i in range(min(len(raw), 30)):
        cells = [str(c).strip() for c in raw.iloc[i]]
        if any(c in ("날짜", "일시", "일자") for c in cells):
            df = raw.iloc[i + 1:].copy()
            df.columns = cells
            return df.reset_index(drop=True)
    raise ValueError("'날짜' 제목 줄을 찾지 못했습니다.")


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, [c for c in df.columns if str(c).strip() != ""]].copy()
    date_c = next(c for c in df.columns if c in ("날짜", "일시", "일자"))
    df = df.rename(columns={date_c: "날짜"})
    df["날짜"] = pd.to_datetime(df["날짜"].astype(str).str.strip(), errors="coerce")
    for c in df.columns:
        if c != "날짜":
            df[c] = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce")
    return df.dropna(subset=["날짜"]).sort_values("날짜").reset_index(drop=True)


@st.cache_data
def load_default() -> pd.DataFrame:
    return _clean(_read_table(DEFAULT_FILE.name, DEFAULT_FILE.read_bytes()))


@st.cache_data
def load_upload(name: str, data: bytes) -> pd.DataFrame:
    return _clean(_read_table(name, data))


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["월"] = df["날짜"].dt.month
    df["계절"] = df["월"].map(SEASON_OF_MONTH)
    df["상반기"] = (df["월"] <= 6).astype(int)
    if "기온변화량" not in df.columns and "평균기온" in df.columns:
        df["기온변화량"] = df["평균기온"].diff().fillna(0)  # 전날 대비 평균기온 변화
    return df


def judge_r(r: float) -> str:
    if r >= 0.7:
        return "강한 양의 상관관계"
    if r >= 0.3:
        return "약한 양의 상관관계"
    if r > -0.3:
        return "상관관계가 거의 없음"
    if r > -0.7:
        return "약한 음의 상관관계"
    return "강한 음의 상관관계"


def least_squares(x: np.ndarray, y: np.ndarray):
    """교과서 공식: b1 = Σ(x-x̄)(y-ȳ) / Σ(x-x̄)²,  b0 = ȳ - b1·x̄"""
    xm, ym = x.mean(), y.mean()
    b1 = np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2)
    return b1, ym - b1 * xm


def metrics(y_true, y_pred) -> dict:
    return {"RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R²": r2_score(y_true, y_pred)}


def label(col: str) -> str:
    return f"{col}({UNIT[col]})" if col in UNIT else col


# ─────────────────────────────────────────────
# 사이드바 — STEP 0 설정
# ─────────────────────────────────────────────
st.sidebar.title("🌀 STEP 0 설정")
source = st.sidebar.radio("데이터", ["우리 팀 데이터 (2025년 서울)", "다른 파일 올리기"])
try:
    if source.startswith("우리"):
        df = load_default()
    else:
        up = st.sidebar.file_uploader("csv 또는 xlsx (첫 열 '날짜')", type=["csv", "xlsx"])
        st.sidebar.caption("기상청·데이터랩 원본처럼 위쪽에 설명 줄이 있어도 '날짜' 줄을 찾아 읽습니다.")
        if up is None:
            st.info("왼쪽에서 파일을 올리면 분석이 시작됩니다. 지금은 우리 팀 데이터를 보여 줍니다.")
            df = load_default()
        else:
            df = load_upload(up.name, up.getvalue())
except Exception as e:  # noqa: BLE001
    st.error(f"파일을 읽지 못했습니다: {e}")
    st.stop()

num_cols = [c for c in df.columns if c != "날짜" and df[c].notna().sum() > 0]
if len(num_cols) < 2:
    st.error("숫자 열이 2개 이상 필요합니다. (예: 날짜, 평균기온, 검색량)")
    st.stop()

y_default = num_cols.index(DEFAULT_Y) if DEFAULT_Y in num_cols else len(num_cols) - 1
Y_COL = st.sidebar.selectbox("출력 변수 Y (예측할 값)", num_cols, index=y_default)
x_options = [c for c in num_cols if c != Y_COL]
X_COL = st.sidebar.selectbox("입력 변수 X (원인 후보)", x_options,
                             index=x_options.index(DEFAULT_X) if DEFAULT_X in x_options else 0)
ITEM_NAME = st.sidebar.text_input("품목 이름", DEFAULT_ITEM)
X_NAME, Y_NAME = label(X_COL), Y_COL
st.sidebar.divider()
st.sidebar.markdown(f"**{TEAM_NAME}**  \n{TEAM_MEMBERS}\n\n데이터: {DATA_NOTE}")

df = add_calendar(df.dropna(subset=[X_COL, Y_COL]))
x = df[X_COL].to_numpy(float)
y = df[Y_COL].to_numpy(float)

b1, b0 = least_squares(x, y)
r = np.corrcoef(x, y)[0, 1]
y_hat = b1 * x + b0
rmse = np.sqrt(np.mean((y - y_hat) ** 2))

# ─────────────────────────────────────────────
# 머리말
# ─────────────────────────────────────────────
st.title(f"🌀 날씨로 {ITEM_NAME} 인기 예측하기")
st.caption(f"{TEAM_NAME} · PART III 3. 냉장고가 아이스크림을 자동으로 주문해 준다면 (선형회귀)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("데이터", f"{len(df)}일", f"{df['날짜'].min():%Y-%m-%d} ～ {df['날짜'].max():%Y-%m-%d}", delta_color="off")
k2.metric("상관계수 r", f"{r:.3f}", judge_r(r), delta_color="off")
k3.metric("회귀직선", f"y={b1:.2f}x{b0:+.1f}")
k4.metric("RMSE", f"{rmse:.2f}", "작을수록 좋음", delta_color="off")

tabs = st.tabs(["① 데이터", "② 통계·산점도·상관", "③ 회귀직선·예측", "④ 특이한 날",
                "⑤ 모델 비교", "⑥ 도전 과제", "⑦ 결론"])

# ① 데이터 ────────────────────────────────────
with tabs[0]:
    st.subheader("STEP 1. 데이터 불러오기")
    st.write(f"기온 파일과 데이터랩 파일을 **날짜 기준으로 합친** 데이터 {len(df)}일치입니다. "
             "(제목 줄 1줄은 데이터가 아니므로 '건너뛴 줄'에 세지 않습니다.)")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df["날짜"], y=df[X_COL], name=X_NAME, line=dict(color="#d62728", width=1.5)),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=df["날짜"], y=df[Y_COL], name=Y_NAME, line=dict(color="#1f77b4", width=1.5)),
                  secondary_y=True)
    fig.update_layout(title=f"날짜별 {X_NAME}와 {ITEM_NAME} {Y_NAME}", height=420, hovermode="x unified",
                      legend=dict(orientation="h", y=1.1))
    fig.update_yaxes(title_text=X_NAME, secondary_y=False)
    fig.update_yaxes(title_text=Y_NAME, secondary_y=True)
    st.plotly_chart(fig, width="stretch")
    st.caption("검색량은 가장 더운 7～8월이 아니라, 더워지기 시작하는 5월 말～6월에 가장 높다.")
    with st.expander("⚠️ 원본 my_data.csv에서 고친 점 — 검색량이 하루씩 밀려 있었다"):
        st.markdown(
            "원본 파일은 데이터랩의 제목 줄('선풍기')이 2025-01-01 줄에 붙어 있고, 맨 아래에는 날짜 없는 값(1.44595)이 남아 있었다. "
            "즉 **검색량이 한 줄씩 아래로 밀려** 모든 날짜가 전날 검색량과 짝지어져 있었다. "
            "여기서는 검색량을 한 줄 위로 올려 날짜와 다시 맞췄다. (365일 모두 사용, 원본 분석은 364일)\n\n"
            "| 구분 | 원본(밀린 데이터) | 고친 데이터 |\n|---|---|---|\n"
            "| 데이터 개수 | 364 | 365 |\n| 상관계수 r | 0.6339 | 0.6431 |\n"
            "| 회귀직선 | y = 0.9109x − 0.1151 | y = 0.9234x − 0.2935 |\n| RMSE | 12.142 | 12.014 |\n"
            "| 검색량 100인 날 | 2025-05-22 (23.9℃) | **2025-05-21 (25.5℃)** |"
        )
    with st.expander("표로 보기 / 내려받기"):
        show = df[["날짜"] + num_cols].copy()
        show["날짜"] = show["날짜"].dt.strftime("%Y-%m-%d")
        st.dataframe(show, width="stretch", height=300)
        st.download_button("my_data.csv 내려받기", show.to_csv(index=False).encode("utf-8-sig"),
                           "my_data.csv", "text/csv")

# ② 통계·산점도·상관 ──────────────────────────
with tabs[1]:
    st.subheader("STEP 2. 기본 통계")
    stats = pd.DataFrame({
        X_NAME: [x.min(), x.max(), x.mean(), np.median(x)],
        Y_NAME: [y.min(), y.max(), y.mean(), np.median(y)],
    }, index=["최솟값", "최댓값", "평균", "중앙값"]).round(2)
    st.dataframe(stats, width="stretch")
    st.caption(f"{Y_NAME} 평균({y.mean():.2f})이 중앙값({np.median(y):.2f})보다 크다 → "
               "대부분의 날은 낮고, 초여름 며칠이 크게 튀어 평균을 끌어올린다.")

    st.subheader("STEP 3. 산점도")
    color_by_season = st.toggle("계절별로 색 나누기", value=True)
    fig = px.scatter(df, x=X_COL, y=Y_COL, color="계절" if color_by_season else None,
                     color_discrete_map=SEASON_COLORS, hover_data={"날짜": "|%Y-%m-%d"},
                     labels={X_COL: X_NAME, Y_COL: Y_NAME},
                     title=f"[{ITEM_NAME}] {X_NAME}과 {Y_NAME} 산점도", opacity=0.7)
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch")
    st.info("점들은 전체적으로 **↗ (오른쪽 위)** 방향이다. 10℃ 아래는 바닥에 모여 있고, "
            "22～28℃ 무렵의 **초여름 점**(5～6월)이 가장 높이 솟아 있다. "
            "같은 기온이라도 가을 점(주황)은 봄·초여름보다 낮다.")

    st.subheader("STEP 4. 상관계수")
    c1, c2 = st.columns([1, 2])
    c1.metric("상관계수 r", f"{r:.3f}")
    c1.write(f"→ **{judge_r(r)}**")
    c1.caption("+1: 같이 커짐 / -1: 한쪽이 커지면 다른 쪽은 작아짐 / 0: 직선 관계 거의 없음")
    heat = pd.DataFrame({X_NAME: x, Y_NAME: y}).corr().round(3)
    hfig = px.imshow(heat, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     title="상관관계 히트맵")
    hfig.update_layout(height=340)
    c2.plotly_chart(hfig, width="stretch")

# ③ 회귀직선·예측 ─────────────────────────────
with tabs[2]:
    st.subheader("STEP 5. 최소제곱법으로 회귀직선 구하기")
    st.latex(r"b_1=\frac{\sum (x-\bar x)(y-\bar y)}{\sum (x-\bar x)^2},\qquad b_0=\bar y-b_1\bar x")
    st.success(f"**y = {b1:.4f}x {'+' if b0 >= 0 else '−'} {abs(b0):.4f}**  \n"
               f"→ {X_NAME}이(가) 1 오르면 {Y_NAME}이(가) 평균적으로 약 **{abs(b1):.2f} "
               f"{'줄어든다' if b1 < 0 else '늘어난다'}**.")
    line_x = np.linspace(x.min(), x.max(), 100)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="실제 데이터",
                             marker=dict(size=6, opacity=0.55, color="dodgerblue")))
    fig.add_trace(go.Scatter(x=line_x, y=b1 * line_x + b0, mode="lines", name="회귀직선",
                             line=dict(color="crimson", width=3)))
    fig.update_layout(title=f"[{ITEM_NAME}] {X_NAME}에 따른 {Y_NAME} 회귀직선",
                      xaxis_title=X_NAME, yaxis_title=Y_NAME, height=440)
    st.plotly_chart(fig, width="stretch")

    st.subheader("STEP 6. RMSE — 예측이 평균적으로 얼마나 틀리는가?")
    st.latex(r"\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum (y-\hat y)^2}")
    st.write(f"RMSE = **{rmse:.4f}** → 예측이 평균적으로 약 **{rmse:.1f}** 정도 틀린다. "
             f"{Y_NAME} 평균({y.mean():.1f})과 비슷할 만큼 커서 **날짜별 정확한 숫자 예측은 어렵고, "
             "추세(방향)만 참고**할 수 있다.")

    st.subheader("STEP 7. 예측하기")
    px_val = st.slider(f"예측해 볼 {X_NAME}", float(np.floor(x.min()) - 10), float(np.ceil(x.max()) + 10),
                       float(DEFAULT_PREDICT_X) if X_COL == DEFAULT_X else float(round(x.mean())), 0.5)
    pred = b1 * px_val + b0
    st.metric(f"{X_NAME} = {px_val:g} 일 때 예상 {Y_NAME}", f"{pred:.2f}")
    if px_val < x.min() or px_val > x.max():
        st.warning(f"이 값은 우리 데이터의 범위({x.min():.1f} ～ {x.max():.1f}) 밖이라 예측을 믿기 어렵습니다.")
    if pred < 0 or pred > 100:
        st.warning("검색량(상대값)은 0～100 사이인데 범위를 벗어났습니다. "
                   "직선은 끝없이 이어지기 때문에 생기는 **직선 모델의 한계**입니다.")
    if b1 != 0:
        zero_x = -b0 / b1
        st.caption(f"이 직선은 {X_NAME}가 약 {zero_x:.1f}보다 {'높으면' if b1 < 0 else '낮으면'} 음수를 예측한다.")

# ④ 특이한 날 ─────────────────────────────────
with tabs[3]:
    st.subheader("회귀직선에서 멀리 떨어진 날 (잔차 = 실제 − 예측)")
    tmp = df[["날짜", X_COL, Y_COL]].copy()
    tmp["예측"] = y_hat
    tmp["잔차"] = y - y_hat
    n_top = st.slider("몇 개를 볼까?", 3, 15, 8)
    top = tmp.reindex(tmp["잔차"].abs().sort_values(ascending=False).index).head(n_top)
    top_show = top.copy()
    top_show["날짜"] = top_show["날짜"].dt.strftime("%Y-%m-%d")
    st.dataframe(top_show.round(2), width="stretch", hide_index=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="실제 데이터",
                             marker=dict(size=6, opacity=0.35, color="gray")))
    fig.add_trace(go.Scatter(x=line_x, y=b1 * line_x + b0, mode="lines", name="회귀직선",
                             line=dict(color="crimson", width=2)))
    fig.add_trace(go.Scatter(x=top[X_COL], y=top[Y_COL], mode="markers+text", name="특이한 날",
                             text=top["날짜"].dt.strftime("%m-%d"), textposition="top center",
                             marker=dict(size=12, color="orange", line=dict(color="black", width=1))))
    fig.update_layout(xaxis_title=X_NAME, yaxis_title=Y_NAME, height=440)
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "- 직선에서 가장 멀리 떨어진 날은 대부분 **5월 말～6월**, 평균기온 **23～28℃** 무렵이다. "
        "검색량 최고점(100)은 **2025-05-21**(25.5℃)이다. (원본은 하루가 밀려 5월 22일로 보였다)\n"
        "- 가장 더운 7월 말(32.8℃, 7-27)에는 오히려 검색량이 27 정도로 직선보다 낮다. "
        "**처음 더워지는 시기**에 미리 사고, 한여름에는 이미 사 둔 사람이 많기 때문으로 볼 수 있다."
    )

# ⑤ 모델 비교 ─────────────────────────────────
with tabs[4]:
    st.subheader("3가지 모델 비교 — 공정하게 시험 보기")
    st.markdown(
        "데이터를 **학습용 75% / 시험용 25%**로 나누고, 모델이 처음 보는 시험용 데이터로 비교한다. "
        "학습한 데이터로 채점하면 점수가 부풀려지기 때문이다(**과적합**)."
    )
    seed = st.number_input("무작위 나누기 번호(random_state)", 0, 999, 42)
    X = x.reshape(-1, 1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=int(seed))

    poly = PolynomialFeatures(degree=2, include_bias=False)
    lin_m = LinearRegression().fit(Xtr, ytr)
    poly_m = LinearRegression().fit(poly.fit_transform(Xtr), ytr)
    rf_m = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(Xtr, ytr)
    models = {
        "단순 선형 회귀": (lin_m.predict(Xtr), lin_m.predict(Xte), lambda v: lin_m.predict(v)),
        "2차 다항 회귀": (poly_m.predict(poly.transform(Xtr)), poly_m.predict(poly.transform(Xte)),
                     lambda v: poly_m.predict(poly.transform(v))),
        "랜덤 포레스트": (rf_m.predict(Xtr), rf_m.predict(Xte), lambda v: rf_m.predict(v)),
    }
    rows = []
    for name, (ptr, pte, _) in models.items():
        mtr, mte = metrics(ytr, ptr), metrics(yte, pte)
        rows.append({"모델": name, "학습용 RMSE": mtr["RMSE"], "시험용 RMSE": mte["RMSE"],
                     "시험용 MAE": mte["MAE"], "시험용 R²": mte["R²"],
                     "차이(시험−학습)": mte["RMSE"] - mtr["RMSE"]})
    cmp_df = pd.DataFrame(rows).set_index("모델")
    st.dataframe(cmp_df.style.format("{:.3f}").highlight_min(subset=["시험용 RMSE"], color="#c6efce"),
                 width="stretch")
    best = cmp_df["시험용 RMSE"].idxmin()
    st.info(f"시험용 RMSE 기준 가장 좋은 모델: **{best}**. 곡선(2차 다항)이 직선보다 조금 낫지만 차이는 작다. "
            "랜덤 포레스트도 기온 하나만 넣으면 직선과 비슷하다. "
            "원본 노트북처럼 평균·최저·최고기온 3개를 함께 넣어도 셋이 거의 같은 정보(r≈0.99)라 좋아지지 않는다. "
            "→ **기온 하나만으로는 어떤 모델을 써도 한계**가 있다.")

    st.caption("학습용보다 시험용 RMSE가 작게 나오기도 한다. 검색량 100처럼 튀는 날이 학습용에 들어가면 그렇다. "
               "나누기 번호를 바꿔 보면 점수가 달라지는 것을 확인할 수 있다 — 데이터가 1년치뿐이라는 한계다.")
    line_x2 = np.linspace(x.min(), x.max(), 200).reshape(-1, 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=Xtr[:, 0], y=ytr, mode="markers", name="학습용",
                             marker=dict(size=5, color="lightgray")))
    fig.add_trace(go.Scatter(x=Xte[:, 0], y=yte, mode="markers", name="시험용",
                             marker=dict(size=7, color="black", symbol="x")))
    for (name, (_, _, f)), col in zip(models.items(), ["crimson", "blue", "green"]):
        fig.add_trace(go.Scatter(x=line_x2[:, 0], y=f(line_x2), mode="lines", name=name,
                                 line=dict(color=col, width=2.5)))
    fig.update_layout(title=f"{ITEM_NAME} 예측 모델별 비교", xaxis_title=X_NAME, yaxis_title=Y_NAME, height=460)
    st.plotly_chart(fig, width="stretch")

    st.subheader("🔮 3대 모델 예측기")
    t = st.slider(f"{X_NAME}", float(np.floor(x.min()) - 5), float(np.ceil(x.max()) + 5),
                  float(round(np.median(x))), 0.5, key="cmp_slider")
    cols = st.columns(3)
    for c, (name, (_, _, f)) in zip(cols, models.items()):
        val = float(np.clip(f(np.array([[t]]))[0], 0, 100))
        c.metric(name, f"{val:.2f}")
    st.caption("예측값은 0～100 범위로 잘라서 보여 준다.")

# ⑥ 도전 과제 ─────────────────────────────────
with tabs[5]:
    st.subheader("도전 1. 다른 입력 변수와 비교하기")
    cand = [c for c in num_cols if c != Y_COL]
    var_rows = []
    for c in cand:
        sub_c = df[[c, Y_COL]].dropna()
        if sub_c[c].std() > 0:
            cb1, cb0 = least_squares(sub_c[c].to_numpy(float), sub_c[Y_COL].to_numpy(float))
            cr = np.corrcoef(sub_c[c], sub_c[Y_COL])[0, 1]
            var_rows.append({"입력 변수": label(c), "상관계수 r": cr, "판정": judge_r(cr), "기울기 b1": cb1,
                             "R² (= r²)": cr ** 2})
    var_df = pd.DataFrame(var_rows).sort_values("상관계수 r", key=lambda s: -s.abs())
    st.dataframe(var_df.style.format({"상관계수 r": "{:.3f}", "기울기 b1": "{:.3f}", "R² (= r²)": "{:.3f}"}),
                 width="stretch", hide_index=True)
    st.markdown(
        "최고기온(r ≈ 0.64)·평균기온(0.64)·최저기온(0.63)은 거의 같다. 세 기온끼리의 상관이 0.99에 가까워 "
        "사실상 같은 정보이므로, 기온 종류를 바꾸거나 셋을 함께 넣어도 예측이 좋아지지 않는다."
    )

    st.subheader("도전 2. 기간 나눠 보기")
    period = st.multiselect("분석할 달", list(range(1, 13)), default=[6, 7, 8],
                            format_func=lambda m: f"{m}월")
    sub = df[df["월"].isin(period)]
    if len(sub) >= 3 and sub[X_COL].std() > 0:
        sb1, sb0 = least_squares(sub[X_COL].to_numpy(float), sub[Y_COL].to_numpy(float))
        sr = np.corrcoef(sub[X_COL], sub[Y_COL])[0, 1]
        comp = pd.DataFrame({
            "구분": ["전체 기간", "선택한 달"],
            "데이터 수": [len(df), len(sub)],
            "상관계수 r": [r, sr],
            "판정": [judge_r(r), judge_r(sr)],
            "기울기 b1": [b1, sb1],
            "절편 b0": [b0, sb0],
        })
        st.dataframe(comp.round(3), width="stretch", hide_index=True)
        fig = px.scatter(sub, x=X_COL, y=Y_COL, color="계절", color_discrete_map=SEASON_COLORS,
                         hover_data={"날짜": "|%Y-%m-%d"}, labels={X_COL: X_NAME, Y_COL: Y_NAME})
        sx = np.linspace(sub[X_COL].min(), sub[X_COL].max(), 50)
        fig.add_trace(go.Scatter(x=sx, y=sb1 * sx + sb0, mode="lines", name="선택한 달 회귀직선",
                                 line=dict(color="black", width=2, dash="dash")))
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")
        st.caption("여름(6～8월)만 보면 상관계수가 약 -0.16으로 오히려 음수가 된다. 6월보다 더운 7～8월에 검색량이 줄기 때문이다. "
                   "1년 전체의 양의 상관은 '겨울은 낮고 여름은 높다'는 계절 차이에서 나온다.")
    else:
        st.warning("달을 더 골라 주세요.")

    st.subheader("도전 3. 같은 기온, 다른 검색량 — 시기 정보 더하기")
    monthly = df.groupby("월")[[X_COL, Y_COL]].mean().round(2).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=monthly["월"], y=monthly[Y_COL], name=f"월평균 {Y_NAME}",
                         marker_color="#1f77b4"), secondary_y=False)
    fig.add_trace(go.Scatter(x=monthly["월"], y=monthly[X_COL], name=f"월평균 {X_NAME}",
                             line=dict(color="#d62728", width=3)), secondary_y=True)
    fig.update_layout(height=380, xaxis=dict(tickmode="linear", dtick=1, title="월"),
                      legend=dict(orientation="h", y=1.12))
    fig.update_yaxes(title_text=Y_NAME, secondary_y=False)
    fig.update_yaxes(title_text=X_NAME, secondary_y=True)
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "5월(약 17.8℃)과 10월(약 16.5℃)은 기온이 비슷한데 검색량은 **약 25 vs 5.5로 4배 이상** 차이 난다. "
        "검색량 봉우리는 가장 더운 7～8월이 아니라 **6월**이다. "
        "그래서 입력 변수에 **상반기 여부**(1～6월=1)와 **전날 대비 평균기온 변화**를 더해 본다."
    )
    can_multi = "기온변화량" in df.columns and X_COL != "기온변화량"
    if can_multi:
        F = df[[X_COL, "기온변화량", "상반기"]].fillna(0).to_numpy(float)
        Ftr, Fte, ftr_y, fte_y = train_test_split(F, y, test_size=0.25, random_state=int(seed))
        m1 = LinearRegression().fit(Ftr[:, :1], ftr_y)
        m3 = LinearRegression().fit(Ftr, ftr_y)
        rf3 = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42).fit(Ftr, ftr_y)
        res = pd.DataFrame([
            {"모델": f"선형 회귀 ({X_COL}만)", **metrics(fte_y, m1.predict(Fte[:, :1]))},
            {"모델": f"다중 선형 회귀 ({X_COL} + 기온변화량 + 상반기)", **metrics(fte_y, m3.predict(Fte))},
            {"모델": f"랜덤 포레스트 ({X_COL} + 기온변화량 + 상반기)", **metrics(fte_y, rf3.predict(Fte))},
        ]).set_index("모델")
        st.dataframe(res.style.format("{:.3f}").highlight_max(subset=["R²"], color="#c6efce"), width="stretch")
        st.success(
            f"다중 선형 회귀 식: {Y_NAME} = {m3.coef_[0]:.2f}×{X_COL} {m3.coef_[1]:+.2f}×기온변화량 "
            f"{m3.coef_[2]:+.2f}×상반기 {m3.intercept_:+.2f}  \n"
            f"→ 같은 기온이라도 상반기에는 검색량이 약 **{m3.coef_[2]:.1f}** 더 높다. "
            f"시험용 R²: {X_COL}만 {res.iloc[0]['R²']:.2f} / 다중 선형 {res.iloc[1]['R²']:.2f} / "
            f"랜덤 포레스트 {res.iloc[2]['R²']:.2f}"
        )
        st.caption("직선 모델은 '상반기에는 기온이 오를수록 늘고, 하반기에는 줄어드는' 산 모양을 표현하지 못해 거의 좋아지지 않는다. "
                   "랜덤 포레스트는 기온과 시기를 함께 나눠 보므로 '처음 더워지는 순간'을 잘 잡아낸다. "
                   "다만 학습용 오차가 시험용보다 훨씬 작아 과적합 경향도 있으니, 데이터가 1년치뿐이라는 점을 함께 말해야 한다.")
    else:
        st.info("기온변화량 열이 있는 데이터에서 볼 수 있습니다.")

# ⑦ 결론 ──────────────────────────────────────
with tabs[6]:
    st.subheader("결과 해석 (활동지 4단계)")
    p_default = b1 * DEFAULT_PREDICT_X + b0
    zero_x = -b0 / b1 if b1 != 0 else float("nan")
    st.markdown(f"""
| 질문 | 우리 팀의 답 |
|---|---|
| 가설은 맞았나? | **맞았다.** r = {r:.4f}({judge_r(r)})이고 기울기도 양수라, 기온이 오를수록 검색량이 늘어난다. (0.7 미만이므로 '강한'이 아니라 '약한(중간)' 양의 상관) |
| 기울기 b1의 뜻 | {X_NAME}가 1 오르면 검색량이 평균적으로 약 **{abs(b1):.2f}** {'줄어든다' if b1 < 0 else '늘어난다'}. |
| RMSE로 본 믿음도 | RMSE {rmse:.2f}가 평균 검색량 {y.mean():.2f}과 비슷할 만큼 크다. 방향은 맞히지만 날짜별 숫자 예측은 어렵다. |
| {DEFAULT_PREDICT_X:g}℃일 때 예측 | 약 **{p_default:.2f}** |
| 예측값이 0보다 작아지는 이유 | 약 {zero_x:.1f}℃보다 추우면 음수가 나온다(-9.7℃ → 약 {b1*-9.7+b0:.2f}). 직선은 0～100 범위를 모르고 끝없이 이어지기 때문이다. |
| 특이한 날 | 2025-05-21(25.5℃, 검색량 100)처럼 **5월 말～6월, 처음 더워지는 날** 검색이 몰렸다. |
""")
    st.subheader("더 해 본 것에서 알게 된 점")
    st.markdown("""
1. **데이터 날짜를 꼭 확인해야 한다.** 원본은 검색량이 하루씩 밀려 있었다. 고치자 r이 0.634 → 0.643으로 바뀌고, 최고 검색일도 5-22 → 5-21로 바뀌었다.
2. **기온 종류를 바꿔도 비슷하다.** 평균·최저·최고기온은 서로 r ≈ 0.99라 사실상 같은 정보다.
3. **검색량의 봉우리는 한여름이 아니라 초여름이다.** 6월 평균 43.5 → 8월 15.1. 5월과 10월은 기온이 비슷해도 검색량이 4배 넘게 차이 난다.
4. **시기 정보는 나무 모델에서 크게 효과가 있다.** '상반기 여부'를 더한 랜덤 포레스트는 처음 보는 데이터에서 설명력(R²)이 크게 올랐지만, 직선 모델은 산 모양을 표현하지 못해 거의 그대로였다.
5. **상관관계 ≠ 인과관계.** 초여름 할인 행사, 신제품 출시, 고장 교체 수요도 검색량에 영향을 준다. 또 검색량과 실제 판매량은 다를 수 있다.
""")
