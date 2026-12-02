"""
Titanic 생존 예측 - 특성 공학(Feature Engineering) 파이프라인 비교 실험
=====================================================================
STEP 01 데이터 준비 → STEP 02 EDA → STEP 03 특성 공학 비교 → STEP 04 변수 선택
→ STEP 05 모델 학습/평가 → 실험 비교표(Base, Exp-1~3) → 가산점(Pipeline, GridSearchCV,
Feature Importance 시각화 고도화, (설치 시) XGBoost/LightGBM/SHAP)

실행:  python titanic_fe_pipeline.py
입력:  data/titanic.csv
출력:  figures/*.png, results/*.csv
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler)

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# 한글 폰트 (Windows: 맑은 고딕, Mac: AppleGothic, Linux: Noto Sans CJK)
plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font=plt.rcParams["font.family"][0])
plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "DejaVu Sans"]

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name), dpi=130, bbox_inches="tight")
    plt.close()


# =====================================================================
# STEP 01. 데이터 준비
# =====================================================================
print("=" * 70, "\nSTEP 01. 데이터 준비\n", "=" * 70)
df = pd.read_csv(os.path.join(BASE, "data", "titanic.csv"))
TARGET = "Survived"
print("shape:", df.shape)
print(df.head())
print(df.dtypes)
assert len(df) >= 500, "샘플 수 500개 이상 필요"

# =====================================================================
# STEP 02. EDA
# =====================================================================
print("=" * 70, "\nSTEP 02. EDA\n", "=" * 70)
# (1) 결측치 비율
missing = (df.isna().mean() * 100).sort_values(ascending=False)
missing = missing[missing > 0]
print("결측치 비율(%):\n", missing.round(2))
missing.round(2).to_csv(os.path.join(RES, "missing_ratio.csv"))
plt.figure(figsize=(6, 3.2))
sns.barplot(x=missing.values, y=missing.index, color="#4C72B0")
for i, v in enumerate(missing.values):
    plt.text(v + 1, i, f"{v:.1f}%", va="center")
plt.xlabel("결측치 비율 (%)"); plt.ylabel(""); plt.title("컬럼별 결측치 비율"); plt.xlim(0, 90)
savefig("01_missing_ratio.png")

# (2) 타겟 분포
tcount = df[TARGET].value_counts().sort_index()
print("타겟 분포:\n", tcount, "\n비율:\n", (tcount / len(df)).round(3))
plt.figure(figsize=(4.5, 3.5))
ax = sns.countplot(x=TARGET, data=df, hue=TARGET, palette=["#C44E52", "#4C72B0"], legend=False)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())} ({p.get_height()/len(df)*100:.1f}%)",
                (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
ax.set_xticks([0, 1]); ax.set_xticklabels(["사망(0)", "생존(1)"])
plt.title("타겟 변수(Survived) 분포"); plt.xlabel("")
savefig("02_target_distribution.png")

# (3) 수치형 분포 - Histogram
num_cols = ["Age", "Fare", "SibSp", "Parch"]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
for ax, c in zip(axes, num_cols):
    sns.histplot(data=df, x=c, hue=TARGET, kde=c in ["Age", "Fare"], bins=30,
                 ax=ax, palette=["#C44E52", "#4C72B0"], alpha=0.6)
    ax.set_title(f"{c} 분포 (skew={df[c].skew():.2f})")
savefig("03_histograms.png")

# (4) 이상치 - Boxplot + IQR
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
outlier_rows = []
for ax, c in zip(axes, num_cols):
    sns.boxplot(data=df, x=TARGET, y=c, ax=ax, hue=TARGET, palette=["#C44E52", "#4C72B0"], legend=False)
    ax.set_title(f"{c} Boxplot"); ax.set_xticks([0, 1]); ax.set_xticklabels(["사망", "생존"])
    q1, q3 = df[c].quantile([0.25, 0.75]); iqr = q3 - q1
    n_out = ((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum()
    outlier_rows.append({"변수": c, "Q1": q1, "Q3": q3, "IQR": iqr,
                         "이상치 수": int(n_out), "이상치 비율(%)": round(n_out / df[c].notna().sum() * 100, 1),
                         "최댓값": df[c].max()})
savefig("04_boxplots.png")
outliers = pd.DataFrame(outlier_rows)
print("IQR 이상치:\n", outliers)
outliers.to_csv(os.path.join(RES, "outliers_iqr.csv"), index=False)

# (5) 범주형 - Countplot / 생존율 Barplot
cat_cols = ["Sex", "Pclass", "Embarked"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, c in zip(axes, cat_cols):
    sns.countplot(data=df, x=c, hue=TARGET, ax=ax, palette=["#C44E52", "#4C72B0"])
    rate = df.groupby(c)[TARGET].mean()
    ax.set_title(f"{c}별 생존 (생존율: " + ", ".join(f"{k}={v:.0%}" for k, v in rate.items()) + ")", fontsize=9)
    ax.legend(["사망", "생존"], fontsize=8)
savefig("05_countplots.png")
surv_rates = {c: df.groupby(c)[TARGET].agg(["count", "mean"]).round(3) for c in cat_cols}
for c, t in surv_rates.items():
    print(f"[{c}] 생존율\n", t)

# (6) 상관관계 - Heatmap
corr_df = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].copy()
corr_df["Sex_male"] = (df["Sex"] == "male").astype(int)
corr = corr_df.corr()
plt.figure(figsize=(6.5, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1)
plt.title("상관관계 Heatmap")
savefig("06_corr_heatmap.png")
print("Survived와의 상관계수:\n", corr["Survived"].sort_values())
corr.round(3).to_csv(os.path.join(RES, "correlation.csv"))


# =====================================================================
# STEP 03-4. 파생 변수 생성 (모든 실험에서 공통으로 사용 가능하도록 함수화)
# =====================================================================
class FeatureCreator(BaseEstimator, TransformerMixin):
    """원본 컬럼으로 파생 변수 6개 생성 (fit 시 학습 데이터 정보만 사용 → 누수 없음)"""

    def __init__(self, add_derived=True):
        self.add_derived = add_derived

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.add_derived:
            # 1) FamilySize = 형제/배우자 + 부모/자녀 + 본인
            X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
            # 2) IsAlone
            X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
            # 3) Title (이름의 호칭) - 희귀 호칭은 Rare 로 묶음
            title = X["Name"].str.extract(r",\s*([^\.]+)\.")[0].str.strip()
            title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
            X["Title"] = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
            # 4) FarePerPerson = 같은 티켓을 공유한 인원으로 운임 분할
            X["TicketCount"] = X.groupby("Ticket")["Ticket"].transform("count")
            X["FarePerPerson"] = X["Fare"] / X["TicketCount"]
            # 5) HasCabin (Cabin 결측 자체가 정보 → 객실 정보 유무)
            X["HasCabin"] = X["Cabin"].notna().astype(int)
            # 6) AgeGroup (Age 결측은 'Unknown' 범주로 유지)
            X["AgeGroup"] = pd.cut(X["Age"], bins=[0, 12, 18, 35, 60, 100],
                                   labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"]).astype(object)
            X["AgeGroup"] = X["AgeGroup"].where(X["Age"].notna(), np.nan)
            X = X.drop(columns=["TicketCount"])
        return X.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")


# 파생 변수는 Pipeline 안(FeatureCreator)에서 생성 → CV fold/테스트셋마다 따로 계산되어 정보 누수 없음
X_all = df.drop(columns=[TARGET])
y_all = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED)
print("Train:", X_train.shape, "Test:", X_test.shape)

NUM_BASE = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CAT_BASE = ["Sex", "Embarked"]
NUM_DER = ["FamilySize", "IsAlone", "FarePerPerson", "HasCabin"]
CAT_DER = ["Title", "AgeGroup"]


def make_preprocessor(impute="mean", encode="onehot", scale="standard", derived=True):
    num = NUM_BASE + (NUM_DER if derived else [])
    cat = CAT_BASE + (CAT_DER if derived else [])
    num_steps, cat_steps = [], []
    if impute in ("mean", "median", "most_frequent"):
        num_steps.append(("imputer", SimpleImputer(strategy=impute)))
    cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
    scaler = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "robust": RobustScaler(), "none": None}[scale]
    if scaler is not None:
        num_steps.append(("scaler", scaler))
    if encode == "onehot":
        cat_steps.append(("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
    else:  # label(ordinal) encoding
        cat_steps.append(("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
        if scaler is not None:  # 라벨 인코딩 결과에도 동일 스케일러 적용
            cat_steps.append(("scaler", clone(scaler)))
    num_pipe = Pipeline(num_steps) if num_steps else "passthrough"
    return ColumnTransformer([("num", num_pipe, num), ("cat", Pipeline(cat_steps), cat)],
                             verbose_feature_names_out=False)


def make_models():
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "GradientBoosting(HistGB)": HistGradientBoostingClassifier(random_state=SEED),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                          eval_metric="logloss", random_state=SEED)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED, verbose=-1)
    except ImportError:
        pass
    return models


def build_pipeline(model, impute="mean", encode="onehot", scale="standard", derived=True, fs_k=None):
    steps = [("features", FeatureCreator(add_derived=derived)),
             ("prep", make_preprocessor(impute, encode, scale, derived))]
    if fs_k:
        steps.append(("select", SelectFromModel(
            RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
            max_features=fs_k, threshold=-np.inf)))
    steps.append(("model", model))
    return Pipeline(steps)


CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def evaluate(pipe, Xtr, ytr, Xte, yte):
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    proba = pipe.predict_proba(Xte)[:, 1]
    cv = cross_val_score(clone(pipe), Xtr, ytr, cv=CV, scoring="accuracy")
    return {"Train Acc": accuracy_score(ytr, pipe.predict(Xtr)),
            "CV Acc": cv.mean(), "CV Std": cv.std(),
            "Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred),
            "Recall": recall_score(yte, pred), "F1": f1_score(yte, pred),
            "ROC-AUC": roc_auc_score(yte, proba)}


def drop_na_split(impute):
    """Drop NA 전략: Age/Embarked 결측 행 제거 (학습·평가 모두)"""
    if impute != "drop":
        return X_train, y_train, X_test, y_test
    mtr = X_train[["Age", "Embarked"]].notna().all(axis=1)
    mte = X_test[["Age", "Embarked"]].notna().all(axis=1)
    return X_train[mtr], y_train[mtr], X_test[mte], y_test[mte]


# =====================================================================
# STEP 03. 특성 공학 요소별 비교 실험 (한 요소만 바꾸고 나머지 고정)
# 고정 기본값: Median / One-Hot / Standard / 파생변수 O / FS X
# =====================================================================
print("=" * 70, "\nSTEP 03. 특성 공학 비교 실험\n", "=" * 70)
ABL_MODELS = {k: v for k, v in make_models().items() if k in ["LogisticRegression", "RandomForest"]}
default = dict(impute="median", encode="onehot", scale="standard", derived=True)
ablation_plan = {
    "3-1 결측치 처리": ("impute", ["mean", "median", "most_frequent", "drop"]),
    "3-2 범주형 인코딩": ("encode", ["onehot", "label"]),
    "3-3 스케일링": ("scale", ["none", "standard", "minmax", "robust"]),
    "3-4 파생 변수": ("derived", [False, True]),
}
abl_rows = []
for section, (key, options) in ablation_plan.items():
    for opt in options:
        cfg = {**default, key: opt}
        imp = cfg["impute"]
        Xtr, ytr, Xte, yte = drop_na_split(imp)
        cfg_pipe = {**cfg, "impute": "median" if imp == "drop" else imp}
        for mname, model in ABL_MODELS.items():
            r = evaluate(build_pipeline(clone(model), **cfg_pipe), Xtr, ytr, Xte, yte)
            abl_rows.append({"비교": section, "설정": str(opt), "모델": mname,
                             "n_train": len(Xtr), "n_test": len(Xte), **r})
abl = pd.DataFrame(abl_rows)
abl.round(4).to_csv(os.path.join(RES, "ablation_results.csv"), index=False)
print(abl[["비교", "설정", "모델", "CV Acc", "Accuracy", "F1", "ROC-AUC"]].round(4).to_string())

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
for ax, (section, _) in zip(axes, ablation_plan.items()):
    sub = abl[abl["비교"] == section]
    sns.barplot(data=sub, x="설정", y="CV Acc", hue="모델", ax=ax, palette=["#4C72B0", "#55A868"])
    ax.set_ylim(0.6, 0.9); ax.set_title(section); ax.set_xlabel("")
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=7)
    ax.get_legend().remove()
axes[0].set_ylabel("5-fold CV Accuracy (train)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
savefig("07_ablation.png")

# =====================================================================
# STEP 04. 변수 선택 (Random Forest Feature Importance 상위 N개)
# =====================================================================
print("=" * 70, "\nSTEP 04. 변수 선택\n", "=" * 70)
prep_full = Pipeline([("features", FeatureCreator(True)), ("prep", make_preprocessor(**default))])
Xtr_t = prep_full.fit_transform(X_train, y_train)
feat_names = prep_full.named_steps["prep"].get_feature_names_out()
rf_fs = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xtr_t, y_train)
imp = pd.Series(rf_fs.feature_importances_, index=feat_names).sort_values(ascending=False)
imp.round(4).to_csv(os.path.join(RES, "rf_feature_importance.csv"))
print("전체 변수 수:", len(imp)); print(imp.round(4).head(15))

# 상위 N 결정: N별 CV 정확도 곡선
k_rows = []
for k in [3, 5, 8, 10, 12, 15, len(imp)]:
    for mname, model in ABL_MODELS.items():
        pipe = build_pipeline(clone(model), **default, fs_k=k if k < len(imp) else None)
        cv = cross_val_score(pipe, X_train, y_train, cv=CV, scoring="accuracy")
        k_rows.append({"N": k, "모델": mname, "CV Acc": cv.mean()})
kdf = pd.DataFrame(k_rows)
kdf.round(4).to_csv(os.path.join(RES, "fs_topn_curve.csv"), index=False)
print(kdf.pivot(index="N", columns="모델", values="CV Acc").round(4))
TOP_N = 10
print("선정한 TOP_N =", TOP_N, "→", list(imp.index[:TOP_N]))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
colors = ["#4C72B0" if i < TOP_N else "#BBBBBB" for i in range(len(imp))]
axes[0].barh(imp.index[::-1], imp.values[::-1], color=colors[::-1])
axes[0].set_title(f"Random Forest Feature Importance (파란색 = 상위 {TOP_N}개 선정)")
axes[0].tick_params(axis="y", labelsize=8)
sns.lineplot(data=kdf, x="N", y="CV Acc", hue="모델", marker="o", ax=axes[1])
axes[1].axvline(TOP_N, ls="--", c="gray"); axes[1].set_title("선택 변수 개수(N)별 5-fold CV 정확도")
savefig("08_feature_selection.png")

# FS 전/후 성능 비교 (과적합 지표: Train Acc - CV Acc)
fs_rows = []
for mname, model in make_models().items():
    for fs in [None, TOP_N]:
        r = evaluate(build_pipeline(clone(model), **default, fs_k=fs), X_train, y_train, X_test, y_test)
        fs_rows.append({"모델": mname, "Feature Selection": f"O (상위 {TOP_N}개)" if fs else f"X (전체 {len(imp)}개)",
                        **r, "과적합 갭(Train-CV)": r["Train Acc"] - r["CV Acc"]})
fsdf = pd.DataFrame(fs_rows)
fsdf.round(4).to_csv(os.path.join(RES, "fs_before_after.csv"), index=False)
print(fsdf[["모델", "Feature Selection", "Train Acc", "CV Acc", "Accuracy", "F1", "ROC-AUC", "과적합 갭(Train-CV)"]].round(4).to_string())

# =====================================================================
# STEP 05 + 5. 실험 비교표 (Base, Exp-1, Exp-2, Exp-3) × 모델
# =====================================================================
print("=" * 70, "\nSTEP 05. 실험 조합별 모델 학습/평가\n", "=" * 70)


def build_base(model):
    """Base: 결측치 처리·인코딩·스케일링·파생변수·FS 모두 없음.
    결측치가 없고 인코딩이 필요 없는 원본 수치형 컬럼만 그대로 사용."""
    base_cols = ["Pclass", "SibSp", "Parch", "Fare"]
    return Pipeline([("select_cols", ColumnTransformer([("raw", "passthrough", base_cols)])),
                     ("model", model)])


EXPS = {
    "Base": None,
    "Exp-1": dict(impute="mean", encode="onehot", scale="standard", derived=True, fs_k=None),
    "Exp-2": dict(impute="median", encode="label", scale="minmax", derived=True, fs_k=TOP_N),
    "Exp-3": dict(impute="most_frequent", encode="onehot", scale="robust", derived=True, fs_k=TOP_N),
}
EXP_DESC = {"Base": ("없음", "없음", "없음", "X"), "Exp-1": ("Mean", "One-Hot", "Standard", "X"),
            "Exp-2": ("Median", "Label", "MinMax", "O"), "Exp-3": ("Most Frequent", "One-Hot", "Robust", "O")}
rows = []
for ename, cfg in EXPS.items():
    for mname, model in make_models().items():
        pipe = build_base(clone(model)) if cfg is None else build_pipeline(clone(model), **cfg)
        r = evaluate(pipe, X_train, y_train, X_test, y_test)
        d = EXP_DESC[ename]
        rows.append({"실험": ename, "결측치": d[0], "인코딩": d[1], "스케일링": d[2], "FS": d[3],
                     "모델": mname, **r})
res = pd.DataFrame(rows)
res.round(4).to_csv(os.path.join(RES, "experiment_results.csv"), index=False)
print(res[["실험", "모델", "CV Acc", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].round(4).to_string())

plt.figure(figsize=(10, 4))
ax = sns.barplot(data=res, x="실험", y="Accuracy", hue="모델", palette="Set2")
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=8)
ax.set_ylim(0.5, 0.95); plt.title("실험 조합별 Test Accuracy"); plt.legend(loc="upper left", fontsize=8)
savefig("09_experiment_accuracy.png")

# =====================================================================
# 가산점 1) Pipeline 객체: 위 모든 실험이 FeatureCreator→ColumnTransformer→SelectFromModel→Model
#           을 하나로 묶은 sklearn Pipeline 으로 구현됨 (데이터 누수 방지)
# 가산점 2) GridSearchCV
# =====================================================================
print("=" * 70, "\n가산점: GridSearchCV\n", "=" * 70)
grid_specs = {
    "RandomForest": (build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=-1), **default),
                     {"prep__num__imputer__strategy": ["mean", "median"],
                      "prep__num__scaler": [StandardScaler(), RobustScaler()],
                      "model__n_estimators": [200, 400],
                      "model__max_depth": [4, 6, 8, None],
                      "model__min_samples_leaf": [1, 3, 5]}),
    "LogisticRegression": (build_pipeline(LogisticRegression(max_iter=2000, random_state=SEED), **default),
                           {"prep__num__imputer__strategy": ["mean", "median"],
                            "prep__num__scaler": [StandardScaler(), MinMaxScaler(), RobustScaler()],
                            "model__C": [0.01, 0.1, 0.3, 1, 3, 10]}),
    "GradientBoosting(HistGB)": (build_pipeline(HistGradientBoostingClassifier(random_state=SEED), **default),
                                 {"model__learning_rate": [0.03, 0.1],
                                  "model__max_depth": [3, 5, None],
                                  "model__max_iter": [100, 300],
                                  "model__l2_regularization": [0.0, 1.0]}),
}
grid_rows, best_models = [], {}
for mname, (pipe, grid) in grid_specs.items():
    gs = GridSearchCV(pipe, grid, cv=CV, scoring="accuracy", n_jobs=-1)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    best_models[mname] = best
    pred = best.predict(X_test); proba = best.predict_proba(X_test)[:, 1]
    bp = {k.replace("prep__num__", "").replace("model__", ""): (type(v).__name__ if hasattr(v, "fit") else v)
          for k, v in gs.best_params_.items()}
    grid_rows.append({"모델": mname, "탐색 조합 수": len(gs.cv_results_["params"]),
                      "최적 파라미터": bp, "Best CV Acc": gs.best_score_,
                      "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
                      "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
                      "ROC-AUC": roc_auc_score(y_test, proba)})
    print(mname, bp, round(gs.best_score_, 4))
gdf = pd.DataFrame(grid_rows)
gdf.round(4).to_csv(os.path.join(RES, "gridsearch_results.csv"), index=False)
print(gdf.round(4).to_string())

# =====================================================================
# 가산점 3) Feature Importance 시각화 고도화
#   (a) RF 불순도 기반 중요도  (b) Permutation Importance (테스트셋, 10회 반복, 오차막대)
#   (c) Logistic Regression 계수 (방향성: +생존 / -사망)
# =====================================================================
print("=" * 70, "\n가산점: Feature Importance 시각화\n", "=" * 70)
rf_best = best_models["RandomForest"]
perm = permutation_importance(rf_best, X_test, y_test, n_repeats=10, random_state=SEED, scoring="accuracy")
perm_s = pd.DataFrame({"mean": perm.importances_mean, "std": perm.importances_std},
                      index=X_test.columns).sort_values("mean")
perm_s = perm_s.drop(index=["PassengerId"], errors="ignore")
perm_s.round(4).to_csv(os.path.join(RES, "permutation_importance.csv"))

lr_best = best_models["LogisticRegression"]
lr_names = lr_best.named_steps["prep"].get_feature_names_out()
coef = pd.Series(lr_best.named_steps["model"].coef_[0], index=lr_names).sort_values()
coef.round(4).to_csv(os.path.join(RES, "lr_coefficients.csv"))

rf_names = rf_best.named_steps["prep"].get_feature_names_out()
rf_imp = pd.Series(rf_best.named_steps["model"].feature_importances_, index=rf_names).sort_values().tail(15)

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
axes[0].barh(rf_imp.index, rf_imp.values, color="#4C72B0")
axes[0].set_title("(a) RF 불순도 기반 중요도 (Top 15)")
axes[1].barh(perm_s.index, perm_s["mean"], xerr=perm_s["std"], color="#55A868", capsize=3)
axes[1].set_title("(b) Permutation Importance\n(테스트셋, 원본 컬럼 단위, 10회 평균±표준편차)")
axes[1].axvline(0, c="k", lw=0.8)
c_colors = ["#C44E52" if v < 0 else "#4C72B0" for v in coef.values]
axes[2].barh(coef.index, coef.values, color=c_colors)
axes[2].axvline(0, c="k", lw=0.8)
axes[2].set_title("(c) Logistic Regression 계수\n(파랑=생존 확률↑, 빨강=생존 확률↓)")
for ax in axes:
    ax.tick_params(axis="y", labelsize=8)
savefig("10_feature_importance_advanced.png")

# (선택) SHAP - shap 설치 시에만 실행
try:
    import shap
    Xt = rf_best[:-1].transform(X_test)
    names = rf_best.named_steps["prep"].get_feature_names_out()
    explainer = shap.TreeExplainer(rf_best.named_steps["model"])
    sv = explainer.shap_values(Xt)
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
    shap.summary_plot(sv, Xt, feature_names=names, show=False)
    savefig("11_shap_summary.png")
    print("SHAP summary plot 저장 완료")
except ImportError:
    print("shap 미설치 → SHAP 분석 생략 (pip install shap 후 재실행하면 figures/11_shap_summary.png 생성)")

print("\n완료. figures/ 와 results/ 폴더를 확인하세요.")
