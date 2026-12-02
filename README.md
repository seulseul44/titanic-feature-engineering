# Titanic 생존 예측 – 특성 공학(Feature Engineering) 파이프라인 비교

결측치 처리, 범주형 인코딩, 스케일링, 파생 변수, 변수 선택 전략에 따라 머신러닝 성능이 어떻게 달라지는지 비교한 프로젝트입니다.

## 폴더 구조

```
├── titanic_fe_pipeline.py   # 전체 코드 (EDA → 특성 공학 → 변수 선택 → 모델 학습/평가)
├── data/titanic.csv         # Kaggle Titanic train 데이터 (891행)
├── figures/                 # 생성된 그래프 (EDA, 실험 비교, Feature Importance)
├── results/                 # 실험 결과 표 (csv)
└── requirements.txt
```

## 실행 방법

```bash
pip install -r requirements.txt
python titanic_fe_pipeline.py
```

- 실행 시간: 약 5분 (GridSearchCV 포함)
- `random_state = 42`로 고정해 같은 결과가 재현됩니다.
- `xgboost`, `lightgbm`, `shap`이 설치돼 있으면 XGBoost·LightGBM 모델과 SHAP 그래프(`figures/11_shap_summary.png`)가 자동으로 추가됩니다.

## 실험 구성

| 실험 | 결측치 처리 | 인코딩 | 스케일링 | Feature Selection |
|---|---|---|---|---|
| Base | 없음 | 없음 | 없음 | 없음 |
| Exp-1 | Mean | One-Hot | Standard | X |
| Exp-2 | Median | Label | MinMax | O (RF 중요도 상위 10개) |
| Exp-3 | Most Frequent | One-Hot | Robust | O (RF 중요도 상위 10개) |

- 파생 변수: FamilySize, IsAlone, Title, FarePerPerson, HasCabin, AgeGroup
- 모델: Logistic Regression, Random Forest, Gradient Boosting (HistGradientBoosting)
- 평가: Accuracy, Precision, Recall, F1, ROC-AUC, 5-fold CV Accuracy
- 가산점: sklearn `Pipeline`, `GridSearchCV`, Feature Importance 3종 비교(RF 불순도 / Permutation / LR 계수)

## 주요 결과 (Test Accuracy)

| 모델 | Base | 최고 실험 | GridSearchCV |
|---|---|---|---|
| Logistic Regression | 0.648 | 0.827 (Exp-1) | 0.838 |
| Random Forest | 0.592 | 0.816 (Exp-3) | 0.821 |
| Gradient Boosting | 0.665 | 0.838 (Exp-2) | 0.821 |
