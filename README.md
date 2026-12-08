# Do prison skill courses actually help people find jobs after release?

This is my DMV (Data Mining & Visualization) assignment for Topic 38: *Impact Assessment of Skill Development and
Post-Release Employment among Prisoners in India*.

**Ashutosh Maurya** | Roll No. 12413043 | DSA, 5th Semester, IIIT Sonepat
Repo: https://github.com/Ashutosh-IIITS/DMV_Project1

## What I wanted to find out
Prisons in India run courses like carpentry, tailoring, welding and computer training. The idea is that these help
people get work once they are out. So I asked three simple questions:
1. Do prisoners who took a course get jobs more often than those who didn't?
2. Does it matter whether they *finished* the course?
3. Which course goes with the best employment rate and income?

## A note on the data (please read this)
I wanted to use real data, but nobody publishes prisoner-level records with course and job outcomes. NCRB and
data.gov.in only release state-level totals. So I **generated a synthetic dataset** (800 prisoners across 6 states),
which the assignment brief allows. The random seed is my roll number, so anyone can re-run the code and get the
same data.

I also put some mess into it on purpose (missing values, a "999" code in age, duplicate rows, a few wrong income
entries) so the cleaning steps have something real to fix.

Since I built the relationship between courses and jobs into the generator, the results show *how the analysis works*,
not what is true in real Indian prisons. Please read them that way.

If you have a real CSV, drop it in `data/real/` (see the README in that folder for the column names) and the
script will pick it up automatically.

## How to run
```bash
pip install -r requirements.txt
python run.py
```
Everything prints to the console and is also saved to `outputs/topic38/` along with the charts. The cleaned and
raw datasets land in `data/`. `config.py` holds the roll number used as the seed.

## What the code does
1. **Audit and clean:** counts missing values and duplicates, turns the 999 code into NaN, removes duplicates,
   and flags outliers with both Z-score and the IQR rule.
2. **Smoothing and imputation:** bin smoothing for age, and a comparison of mean vs kNN imputation.
3. **Redundancy checks:** Pearson correlation for numbers, chi-square for categories.
4. **Hypothesis tests:** one-way ANOVA on income by course, and the employment gap between completers and non-completers.
5. **Prediction:** a leakage-free pipeline (imputing and scaling happen only on training data) comparing Logistic
   Regression and Random Forest with 5-fold cross-validation.
6. **Reduction:** PCA, k-Means profiles of prisoners, and simple vs stratified sampling.
7. **Transformation:** four normalisation methods compared, plus decision-tree based age bins.
8. **OLAP:** roll-up from prison to state to region, plus drill-down, slice, dice and pivot.
9. **Dashboard:** a six-panel summary chart.

## What came out
- Employment is highest for Welding (about 74%) and lowest for people with no course (about 37%).
- Prisoners who completed their course were roughly 36 percentage points more likely to be employed.
- Income differs strongly across courses (ANOVA p is tiny).
- The best prediction model was Logistic Regression, with about 65% test accuracy. It isn't great, but jobs depend on
  a lot of things this dataset doesn't capture.

Exact numbers are in `outputs/topic38/console_report.txt`.

## Folder layout
```
run.py            main script
common.py         helper functions (audit, outliers, plots...)
config.py         roll number / paths
data/             raw + cleaned CSVs (and data/real/ for real data)
outputs/topic38/  report + charts
```

## Pushing to GitHub
```bash
git init
git add .
git commit -m "Topic 38: prison skills and employment"
git branch -M main
git remote add origin https://github.com/Ashutosh-IIITS/DMV_Project1.git
git push -u origin main
```
