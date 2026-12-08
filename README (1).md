# Real data goes here
Drop `topic38_real.csv` with columns: prisoner_id, state, prison, age, education_level, skill_course,
course_duration_months, completed, post_release_employed, monthly_income.
The script auto-detects it; otherwise it uses the seeded synthetic data.
NOTE: NCRB Prison Statistics India / data.gov.in publish state-level aggregates, not individual records,
so you must map those aggregates onto this schema (or adapt run.py).
