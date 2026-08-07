"""
[실습 4] 시각화 4종 · 통계 검정 · sklearn Pipeline

------------
sales_100k.csv(10만 건 규모의 판매 데이터, 실습 3과 동일 파일)를 대상으로
  1) 2x2 서브플롯(fig, axes = plt.subplots(2, 2))에 히스토그램+KDE / 박스플롯 /
     월별 라인 / 상관 히트맵 총 4종의 EDA 시각화를 한 Figure로 그려 PNG로 저장하고,
  2) 서울 vs 부산 평균 매출 차이를 scipy.stats.ttest_ind로, region x category
     독립성을 scipy.stats.chi2_contingency(카이제곱)으로 검정한 뒤 p-value < 0.05
     기준으로 유의미 여부를 해석해 출력하고,
  3) 전처리(ColumnTransformer: 수치형 StandardScaler + 범주형 OneHotEncoder)와
     회귀 모델을 하나의 sklearn Pipeline으로 구성해 학습(fit) -> 예측(predict) ->
     평가(score) -> joblib.dump 저장 -> joblib.load 재로딩까지 순서대로 수행하고,
  4) 지역·카테고리별 총매출을 Plotly Express 막대 차트로 만들어 fig.write_html()로
     인터랙티브 HTML 파일로 저장한다.

target(예측 대상)은 amount(매출액)로 하되, amount = quantity * unit_price로 결정되는
값이라 quantity/unit_price를 그대로 피처에 넣으면 모델이 사실상 그 곱셈 공식을 외워
R^2가 자명하게 1에 가까워진다. 이런 데이터 누수를 피하기 위해 quantity/unit_price는
피처에서 제외하고, region/category/payment_method/customer_gender/customer_age만으로
매출액을 예측하도록 구성했다.

변경 내역
--------
- v1.0 (2026-08-07): 최초 작성. 시각화 4종, t-test/카이제곱 검정, sklearn Pipeline
  학습·저장·재로딩, Plotly 인터랙티브 차트 저장 구현.
- v1.1 (2026-08-07): 함수별 입력 데이터 검증(필수 컬럼/표본 크기/분할표 크기 등)과
  예외 처리를 보강.
"""

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # 화면 표시 없이 파일로 저장하기 위한 비대화형 백엔드
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV_PATH = "/Users/ssunju/sales_100k.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
ALPHA = 0.05  # 유의수준

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = "AppleGothic"  # macOS 한글 폰트 (그래프 한글 깨짐 방지)


def load_data(path: str) -> pd.DataFrame:
    """CSV를 로딩하고 order_date를 datetime으로 변환한다."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {path}") from exc

    required_cols = {
        "order_date", "region", "category", "quantity", "unit_price",
        "payment_method", "customer_age", "customer_gender", "amount",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise KeyError(f"CSV에 필요한 컬럼이 없습니다: {sorted(missing_cols)}")

    df["order_date"] = pd.to_datetime(df["order_date"])
    return df


def plot_eda_4charts(df: pd.DataFrame, save_path: Path) -> None:
    """2x2 서브플롯 하나에 히스토그램+KDE / 박스플롯 / 월별 라인 / 상관 히트맵을 그려 저장한다."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (0,0) 매출액 분포 - 히스토그램 + KDE
    sns.histplot(df["amount"], kde=True, ax=axes[0, 0], color="steelblue", bins=50)
    axes[0, 0].set_title("매출액(amount) 분포 - 히스토그램 + KDE")
    axes[0, 0].set_xlabel("amount")

    # (0,1) 지역별 매출액 박스플롯
    order = df["region"].dropna().value_counts().index
    sns.boxplot(data=df, x="region", y="amount", order=order, ax=axes[0, 1], showfliers=False)
    axes[0, 1].set_title("지역별 매출액 박스플롯 (이상치 제외 표시)")
    axes[0, 1].tick_params(axis="x", rotation=45)

    # (1,0) 월별 총매출 추이 라인
    monthly = df.set_index("order_date").resample("MS")["amount"].sum()
    axes[1, 0].plot(monthly.index, monthly.values, marker="o", color="darkorange")
    axes[1, 0].set_title("월별 총매출 추이")
    axes[1, 0].tick_params(axis="x", rotation=45)

    # (1,1) 수치형 변수 상관관계 히트맵
    numeric_cols = ["quantity", "unit_price", "customer_age", "amount"]
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 1])
    axes[1, 1].set_title("수치형 변수 상관관계 히트맵")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[1] EDA 시각화 4종(2x2 서브플롯) 저장 완료 -> {save_path}")


def run_ttest_seoul_busan(df: pd.DataFrame) -> tuple[float, float]:
    """서울 vs 부산 평균 매출 차이를 독립표본 t-test로 검정한다."""
    seoul = df.loc[df["region"] == "서울", "amount"].dropna()
    busan = df.loc[df["region"] == "부산", "amount"].dropna()
    if len(seoul) < 2 or len(busan) < 2:
        raise ValueError(
            f"t-test를 수행하기에 표본이 부족합니다 (서울={len(seoul)}건, 부산={len(busan)}건, 각 2건 이상 필요)"
        )

    t_stat, p_value = stats.ttest_ind(seoul, busan, equal_var=False)
    is_significant = p_value < ALPHA
    verdict = "통계적으로 유의미한 차이가 있다" if is_significant else "통계적으로 유의미한 차이가 없다"

    print("\n[2-1] t-test: 서울 vs 부산 평균 매출 차이")
    print("-" * 60)
    print(f" - 서울 평균 매출: {seoul.mean():,.0f}원 (n={len(seoul):,})")
    print(f" - 부산 평균 매출: {busan.mean():,.0f}원 (n={len(busan):,})")
    print(f" - t-통계량 = {t_stat:.4f}, p-value = {p_value:.4g}")
    print(f" -> p-value {'<' if is_significant else '>='} {ALPHA} 이므로 서울/부산 평균 매출 차이는 {verdict}.")
    return t_stat, p_value


def run_chi2_region_category(df: pd.DataFrame) -> tuple[float, float]:
    """region x category 분할표를 만들어 카이제곱 독립성 검정을 수행한다."""
    sub = df.dropna(subset=["region", "category"])
    contingency = pd.crosstab(sub["region"], sub["category"])
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        raise ValueError(
            f"카이제곱 검정을 수행하기에 분할표 크기가 부족합니다 (shape={contingency.shape}, 최소 2x2 필요)"
        )

    chi2, p_value, dof, _expected = stats.chi2_contingency(contingency)
    is_significant = p_value < ALPHA
    verdict = "서로 독립적이지 않다 (연관성이 있다)" if is_significant else "서로 독립적이다 (연관성이 없다)"

    print("\n[2-2] 카이제곱 검정: region x category 독립성")
    print("-" * 60)
    print(contingency)
    print(f" - chi2 = {chi2:.4f}, dof = {dof}, p-value = {p_value:.4g}")
    print(f" -> p-value {'<' if is_significant else '>='} {ALPHA} 이므로 지역과 카테고리는 {verdict}.")
    return chi2, p_value


def build_and_run_pipeline(df: pd.DataFrame, model_path: Path) -> Pipeline:
    """전처리 + 회귀 모델을 하나의 Pipeline으로 구성해 학습·평가·저장·재로딩한다."""
    feature_cols_num = ["customer_age"]
    feature_cols_cat = ["region", "category", "payment_method", "customer_gender"]
    target_col = "amount"

    data = df.dropna(subset=feature_cols_num + feature_cols_cat + [target_col]).copy()
    if len(data) < 10:
        raise ValueError(f"Pipeline 학습에 사용할 데이터가 부족합니다 (결측치 제거 후 {len(data)}건, 최소 10건 필요)")

    X = data[feature_cols_num + feature_cols_cat]
    y = data[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), feature_cols_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ]
    )

    print("\n[3] sklearn Pipeline 구성 + 학습/평가/저장/재로딩")
    print("-" * 60)
    print(f" - 피처: {feature_cols_num + feature_cols_cat} -> 타깃: {target_col}")

    # 학습
    pipeline.fit(X_train, y_train)

    # 예측
    y_pred = pipeline.predict(X_test)
    print(f" - 예측 샘플(앞 5개): {[round(v) for v in y_pred[:5]]}")

    # 평가
    r2 = pipeline.score(X_test, y_test)
    print(f" - 테스트셋 R^2 score = {r2:.4f}")

    # 저장
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f" - 모델 파이프라인 저장 완료 -> {model_path}")

    # 재로딩 후 재확인
    reloaded_pipeline = joblib.load(model_path)
    reload_r2 = reloaded_pipeline.score(X_test, y_test)
    print(f" - 재로딩한 모델의 R^2 score = {reload_r2:.4f} (저장 전과 동일한지 확인)")

    return reloaded_pipeline


def plot_region_category_sales(df: pd.DataFrame, save_path: Path) -> None:
    """지역·카테고리별 총매출을 Plotly Express 막대 차트로 그려 HTML로 저장한다."""
    sub = df.dropna(subset=["region", "category"])
    if sub.empty:
        raise ValueError("region/category 결측치를 제외하고 나니 차트로 그릴 데이터가 없습니다")

    agg = sub.groupby(["region", "category"], as_index=False)["amount"].sum()

    fig = px.bar(
        agg,
        x="region",
        y="amount",
        color="category",
        barmode="group",
        title="지역·카테고리별 총매출",
        labels={"amount": "총매출", "region": "지역", "category": "카테고리"},
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(save_path)
    print(f"\n[4] Plotly 인터랙티브 차트 저장 완료 -> {save_path}")


def main() -> None:
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df = load_data(CSV_PATH)

        print("=" * 70)
        print("[1] EDA 시각화 4종 (2x2 서브플롯)")
        print("=" * 70)
        plot_eda_4charts(df, OUTPUT_DIR / "eda_4charts.png")

        print("\n" + "=" * 70)
        print("[2] 통계 검정 - t-test + 카이제곱")
        print("=" * 70)
        run_ttest_seoul_busan(df)
        run_chi2_region_category(df)

        print("\n" + "=" * 70)
        print("[3] sklearn Pipeline 구성 + 저장")
        print("=" * 70)
        build_and_run_pipeline(df, OUTPUT_DIR / "sales_amount_pipeline.joblib")

        print("\n" + "=" * 70)
        print("[4] Plotly 인터랙티브 차트 저장")
        print("=" * 70)
        plot_region_category_sales(df, OUTPUT_DIR / "region_category_sales.html")

        print("\n모든 단계가 정상적으로 완료되었습니다.")

    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        print(f"\n[오류] 실습 실행 중 문제가 발생했습니다: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # 예상하지 못한 오류에 대한 최종 방어
        print(f"\n[예상치 못한 오류] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
