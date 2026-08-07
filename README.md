# sales-eda-practice4

[실습 4] 시각화 4종 · 통계 검정 · sklearn Pipeline

`sales_100k.csv` (실습 3과 동일 파일)을 대상으로:

1. 2x2 서브플롯(`fig, axes = plt.subplots(2, 2)`)에 히스토그램+KDE / 박스플롯 / 월별 라인 / 상관 히트맵 4종을 그려 PNG로 저장
2. 서울 vs 부산 평균 매출 차이를 `scipy.stats.ttest_ind`로, region x category 독립성을 `chi2_contingency`(카이제곱)로 검정하고 p < 0.05 기준으로 유의미 여부 해석
3. `ColumnTransformer` + 회귀 모델을 하나의 `sklearn.Pipeline`으로 구성해 학습(fit) → 예측(predict) → 평가(score) → `joblib.dump` 저장 → `joblib.load` 재로딩까지 수행
4. 지역·카테고리별 총매출을 Plotly Express 막대 차트로 만들어 `.html`로 저장

## 실행 방법

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python 판교_6반_김선주.py
```

기본 입력 파일 경로는 `판교_6반_김선주.py` 상단의 `CSV_PATH` 상수(`/Users/ssunju/sales_100k.csv`)로 지정되어 있습니다.

## 산출물 (`outputs/`)

- `eda_4charts.png` — EDA 시각화 4종 (2x2 서브플롯)
- `sales_amount_pipeline.joblib` — 학습된 sklearn Pipeline 모델
- `region_category_sales.html` — 지역·카테고리별 총매출 Plotly 인터랙티브 차트
