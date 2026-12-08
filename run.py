"""
TOPIC 38: Impact Assessment of Skill Development and Post-Release Employment among Prisoners in India
Run:  python topic38_prison_skills/run.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ROLL_NO, DATA_DIR, REAL_DIR, OUT_DIR
from common import *
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

OUT = os.path.join(OUT_DIR, "topic38"); os.makedirs(OUT, exist_ok=True)
tee = Tee(os.path.join(OUT, "console_report.txt")); sys.stdout = tee

PRISONS = {"Uttar Pradesh": ["Lucknow CJ", "Naini CJ", "Bareilly CJ"],
           "Maharashtra": ["Yerwada CP", "Arthur Road", "Nagpur CP"],
           "Tamil Nadu": ["Puzhal CP", "Madurai CP"],
           "Haryana": ["Bhondsi CJ", "Hisar CJ"],
           "West Bengal": ["Alipore CJ", "Dum Dum CJ"],
           "Rajasthan": ["Jaipur CJ", "Jodhpur CJ"]}
REGION = {"Uttar Pradesh": "North", "Haryana": "North", "Maharashtra": "West",
          "Rajasthan": "West", "Tamil Nadu": "South", "West Bengal": "East"}
COURSES = ["Carpentry", "Tailoring", "Computer", "Welding", "Agriculture", "None"]
C_EFF = dict(Carpentry=.5, Tailoring=.3, Computer=.9, Welding=.7, Agriculture=.2, **{"None": 0.0})
C_INC = dict(Carpentry=11000, Tailoring=8500, Computer=15000, Welding=12500, Agriculture=7500, **{"None": 6500})
EDU = ["Illiterate", "Primary", "Secondary", "Graduate"]


def generate(n=800):
    """Seeded synthetic prisoner-level dataset (individual records are not public, so we simulate)."""
    rng = np.random.default_rng(ROLL_NO)
    state = rng.choice(list(PRISONS), n, p=[.28, .20, .18, .12, .12, .10])
    prison = [rng.choice(PRISONS[s]) for s in state]
    age = rng.normal(34, 9, n).clip(18, 70).round(0)
    edu = rng.choice(EDU, n, p=[.30, .30, .28, .12]); es = np.array([EDU.index(e) for e in edu])
    course = rng.choice(COURSES, n, p=[.14, .17, .12, .12, .15, .30])
    dur = np.where(course == "None", 0, rng.choice([3, 6, 9, 12], n))
    completed = np.where(course == "None", 0, (rng.random(n) < 0.4 + 0.05 * (dur / 3)).astype(int))
    logit = (-0.9 + np.array([C_EFF[c] for c in course]) + 1.1 * completed + 0.3 * es
             - 0.02 * (age - 34))
    emp = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    base = np.array([C_INC[c] for c in course])
    inc = np.where(emp == 1, base * (1 + .12 * es) * (1 + .1 * completed) * rng.lognormal(0, .15, n), 0).round(-2)
    df = pd.DataFrame(dict(prisoner_id=np.arange(1, n + 1), state=state, prison=prison, age=age,
                           education_level=edu, skill_course=course, course_duration_months=dur,
                           completed=completed, post_release_employed=emp, monthly_income=inc))
    # ---- inject realistic defects (veracity demo) ----
    df.loc[rng.choice(n, int(.04 * n), replace=False), "age"] = np.nan
    df.loc[rng.choice(n, int(.05 * n), replace=False), "education_level"] = np.nan
    df.loc[rng.choice(n, 5, replace=False), "age"] = 999            # sentinel code
    emp_idx = df.index[df.post_release_employed == 1]
    df.loc[rng.choice(emp_idx, 4, replace=False), "monthly_income"] *= 8   # data-entry outliers
    df = pd.concat([df, df.sample(10, random_state=ROLL_NO)], ignore_index=True)  # exact duplicates
    return df


def load():
    real = os.path.join(REAL_DIR, "topic38_real.csv")
    if os.path.exists(real):
        print(f"[DATA] Using REAL dataset: {real}"); return pd.read_csv(real), "real"
    print("[DATA] No real file in data/real/ -> using seeded synthetic dataset"); return generate(), "synthetic"


# ------------------------------------------------------------------ 1. LOAD + AUDIT
banner("STEP 1: PROBLEM FORMULATION & VERACITY AUDIT")
print("Question: Do prison skill-development courses improve post-release employment & income?")
print("H0: employment rate is the same for trained and untrained prisoners.")
df_raw, source = load()
os.makedirs(DATA_DIR, exist_ok=True); df_raw.to_csv(os.path.join(DATA_DIR, "topic38_raw.csv"), index=False)
audit(df_raw, sentinels=[("age", 999)])

# ------------------------------------------------------------------ 2. CLEANING
banner("STEP 2: CLEANING (sentinels, duplicates, outliers, binning)")
df = df_raw.copy()
df["age"] = df["age"].replace(999, np.nan)
df = df.drop_duplicates().reset_index(drop=True)
print(f"After de-duplication: {len(df)} rows")
inc_emp = df.loc[df.post_release_employed == 1, "monthly_income"]
lo, hi = outlier_report(inc_emp, "monthly_income (employed)")
income_before_clip = df["monthly_income"].copy()           # kept for the normalisation demo
df["monthly_income"] = np.where(df.post_release_employed == 1, df["monthly_income"].clip(upper=hi), 0)
print(f"Winsorised income at upper Tukey fence {hi:.0f}")
df["age_smooth"] = smooth_by_bin_means(df["age"].fillna(df["age"].median()), k=5)
print("Age smoothed by equal-depth bin means (5 bins) -> column 'age_smooth'")

banner("STEP 2b: MEAN vs kNN IMPUTATION (age)")
num4 = ["age", "course_duration_months", "completed", "monthly_income"]
mean_imp = df["age"].fillna(df["age"].mean())
knn_imp = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(df[num4]), columns=num4)["age"]
print(f"Std of age  -> original(non-missing): {df['age'].std():.3f} | mean-imputed: {mean_imp.std():.3f} | kNN-imputed: {knn_imp.std():.3f}")
print("Mean imputation shrinks variance; kNN keeps it closer to the original.")
df["age"] = df["age"].fillna(df["age"].median())   # simple fill for EDA (pipeline re-imputes after split)
df.to_csv(os.path.join(DATA_DIR, "topic38_clean.csv"), index=False)

# ------------------------------------------------------------------ 3. REDUNDANCY
banner("STEP 3: REDUNDANCY ANALYSIS (Pearson r and chi-square)")
corr, _ = redundancy_numeric(df, ["age", "course_duration_months", "completed", "monthly_income", "post_release_employed"])
chi2_pair(df, "state", "prison")
chi2_pair(df, "skill_course", "post_release_employed")
chi2_pair(df, "completed", "post_release_employed")

# ------------------------------------------------------------------ 4. HYPOTHESIS TESTS
banner("STEP 4: ONE-WAY ANOVA (income across courses, employed only)")
emp = df[df.post_release_employed == 1]
groups = [g["monthly_income"].values for _, g in emp.groupby("skill_course")]
F, p = stats.f_oneway(*groups)
print(f"F={F:.2f}, p={p:.3e} -> {'income differs by course' if p < .05 else 'no significant difference'}")
print(emp.groupby("skill_course")["monthly_income"].agg(["count", "mean"]).round(0).sort_values("mean", ascending=False).to_string())
rate = df.groupby("skill_course")["post_release_employed"].mean().mul(100).round(1).sort_values(ascending=False)
print("\nEmployment rate (%) by course:\n" + rate.to_string())
gap = df[df.completed == 1].post_release_employed.mean() - df[(df.completed == 0)].post_release_employed.mean()
print(f"\nCompleted vs not-completed employment gap: {gap * 100:.1f} percentage points")

# ------------------------------------------------------------------ 5. LEAKAGE-FREE PIPELINE
banner("STEP 5: LEAKAGE-FREE PIPELINE (predict post_release_employed)")
num_f = ["age", "course_duration_months", "completed"]; cat_f = ["state", "education_level", "skill_course"]
X, y = df[num_f + cat_f], df["post_release_employed"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=ROLL_NO)
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_f),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("ohe", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"))]), cat_f)])
models = {"Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
          "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=ROLL_NO)}
best, best_f1 = None, -1
for name, m in models.items():
    pipe = Pipeline([("prep", prep), ("model", m)])
    cv = cross_val_score(pipe, Xtr, ytr, cv=5, scoring="f1").mean()
    print(f"{name:<20} 5-fold CV F1 on train: {cv:.3f}")
    if cv > best_f1: best, best_f1, best_name = pipe, cv, name
best.fit(Xtr, ytr); pred = best.predict(Xte)
print(f"\nWinner: {best_name}")
print(f"Test Accuracy {accuracy_score(yte, pred):.3f} | Precision {precision_score(yte, pred):.3f} | "
      f"Recall {recall_score(yte, pred):.3f} | F1 {f1_score(yte, pred):.3f}")
print(pd.DataFrame(confusion_matrix(yte, pred), index=["Actual_NotEmp", "Actual_Emp"], columns=["Pred_NotEmp", "Pred_Emp"]).to_string())

# ------------------------------------------------------------------ 6. REDUCTION
banner("STEP 6: DIMENSIONALITY & NUMEROSITY REDUCTION")
pc_cols = ["age", "course_duration_months", "completed", "monthly_income", "post_release_employed"]
Z = StandardScaler().fit_transform(df[pc_cols]); pca = PCA().fit(Z); cum = np.cumsum(pca.explained_variance_ratio_)
print(pd.DataFrame({"Eigenvalue": pca.explained_variance_.round(3), "EVR_%": (pca.explained_variance_ratio_ * 100).round(2),
                    "Cumulative_%": (cum * 100).round(2)}, index=[f"PC{i+1}" for i in range(len(cum))]).to_string())
k95 = int(np.argmax(cum >= .95) + 1); print(f"Minimum components retaining >=95% variance: {k95}")
print("Loadings (PC1, PC2):\n" + pd.DataFrame(pca.components_[:2].T, index=pc_cols, columns=["PC1", "PC2"]).round(3).to_string())

km = KMeans(n_clusters=3, n_init=10, random_state=ROLL_NO).fit(Z[:, :4])
df["profile"] = km.labels_
print("\nk-Means prisoner profiles (k=3):")
print(df.groupby("profile").agg(n=("age", "size"), age=("age", "mean"), duration=("course_duration_months", "mean"),
                                completed=("completed", "mean"), income=("monthly_income", "mean"),
                                employed=("post_release_employed", "mean")).round(2).to_string())

n_s = int(.15 * len(df))
srs = df.sample(n_s, random_state=ROLL_NO)
strat, _ = train_test_split(df, train_size=n_s, stratify=df["skill_course"], random_state=ROLL_NO)
drift = pd.DataFrame({"Population_%": df.skill_course.value_counts(normalize=True) * 100,
                      "SRSWOR_%": srs.skill_course.value_counts(normalize=True) * 100,
                      "Stratified_%": strat.skill_course.value_counts(normalize=True) * 100}).round(2)
print(f"\nSampling comparison (15% sample, n={n_s}):\n" + drift.to_string())

# ------------------------------------------------------------------ 7. TRANSFORMATION
banner("STEP 7: NORMALISATION & SUPERVISED DISCRETISATION")
normalise_compare(income_before_clip[income_before_clip > 0])
print()
dt_discretise(df["age"], df["post_release_employed"])

# ------------------------------------------------------------------ 8. OLAP
banner("STEP 8: OLAP OPERATIONS (Prison -> State -> Region)")
df["region"] = df["state"].map(REGION)
agg = dict(prisoners=("prisoner_id", "count"), emp_rate=("post_release_employed", lambda s: round(s.mean() * 100, 1)),
           avg_income=("monthly_income", "mean"))
prison_cube = df.groupby(["state", "prison"]).agg(**agg).round(1)
state_cube = df.groupby("state").agg(**agg).round(1)
region_cube = df.groupby("region").agg(**agg).round(1)
print("Level 1 (prison):\n" + prison_cube.to_string())
print("\nRoll-up -> State:\n" + state_cube.to_string())
print("\nRoll-up -> Region:\n" + region_cube.to_string())
print("\nDrill-down (North -> states):\n" + state_cube.loc[[s for s in state_cube.index if REGION[s] == "North"]].to_string())
print("\nSlice (state = Haryana):\n" + df[df.state == "Haryana"].groupby("skill_course").post_release_employed.mean().mul(100).round(1).to_string())
dice = df[df.skill_course.isin(["Computer", "Welding"]) & df.region.isin(["North", "South"])]
print("\nDice (Computer/Welding x North/South):\n" + dice.groupby(["region", "skill_course"]).post_release_employed.agg(["count", "mean"]).round(3).to_string())
print("\nPivot (state x course, employment rate %):\n" + (df.pivot_table(index="state", columns="skill_course", values="post_release_employed", aggfunc="mean") * 100).round(1).to_string())

# ------------------------------------------------------------------ 9. DASHBOARD
banner("STEP 9: EXECUTIVE DASHBOARD")
fig, ax = plt.subplots(2, 3, figsize=(17, 9)); fig.suptitle("Skill Development & Post-Release Employment of Prisoners", fontsize=15, weight="bold")
rate.plot.bar(ax=ax[0, 0], color="#4c72b0"); ax[0, 0].set_title("Employment rate (%) by course"); ax[0, 0].set_xlabel("")
order = emp.groupby("skill_course").monthly_income.mean().sort_values().index
ax[0, 1].boxplot([emp[emp.skill_course == c].monthly_income for c in order], tick_labels=order); ax[0, 1].set_title(f"Income by course (ANOVA p={p:.1e})"); ax[0, 1].tick_params(axis="x", rotation=30)
for lab, g in df[df.post_release_employed == 1].groupby("completed"):
    ecdf(ax[0, 2], g.monthly_income, "Completed" if lab else "Not completed")
ax[0, 2].set_title("ECDF of income (employed)"); ax[0, 2].legend(frameon=False)
im = ax[1, 0].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); ax[1, 0].set_xticks(range(len(corr))); ax[1, 0].set_yticks(range(len(corr)))
ax[1, 0].set_xticklabels([c[:8] for c in corr.columns], rotation=45); ax[1, 0].set_yticklabels([c[:8] for c in corr.index]); ax[1, 0].set_title("Correlation heatmap"); fig.colorbar(im, ax=ax[1, 0], fraction=.046)
ax[1, 1].bar(range(1, len(cum) + 1), pca.explained_variance_ratio_ * 100, color="#8da0cb"); ax[1, 1].plot(range(1, len(cum) + 1), cum * 100, "ko-"); ax[1, 1].axhline(95, ls="--", c="grey"); ax[1, 1].set_title("PCA scree + cumulative EVR (%)")
state_cube["emp_rate"].sort_values().plot.barh(ax=ax[1, 2], color="#55a868"); ax[1, 2].set_title("Employment rate (%) by state (roll-up)"); ax[1, 2].set_ylabel("")
for a in ax.ravel(): tufte(a)
fig.tight_layout(rect=[0, 0, 1, .96]); fig.savefig(os.path.join(OUT, "dashboard.png"), dpi=200); plt.close(fig)

fig, a = plt.subplots(figsize=(7, 4)); a.hist(df["monthly_income"][df.post_release_employed == 1], bins=25, color="#4c72b0"); a.set_title("Histogram: monthly income (employed)"); tufte(a)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "income_hist.png"), dpi=200); plt.close(fig)
print(f"Saved charts to {OUT}")

banner("EXECUTIVE SUMMARY")
print(f"Data source: {source}. Best course for employment: {rate.index[0]} ({rate.iloc[0]}%). Worst: {rate.index[-1]} ({rate.iloc[-1]}%).")
print(f"Completing a course raises employment by {gap*100:.1f} pp. ANOVA on income: p={p:.2e}. Best model: {best_name}.")
tee.close()
