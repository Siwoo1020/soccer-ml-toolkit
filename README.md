# Soccer ML Toolkit – WWC 2019 Shot Outcome

This repository is a small data science & machine learning project that predicts
whether a shot in the 2019 Women’s World Cup becomes a goal.

It is built for a course project and shows:

- Basic data processing and feature engineering
- Several machine learning models (logistic regression, random forest)
- A small reusable Python package (`soccer_ml`)
- Unit tests with `pytest`
- Example Jupyter notebooks

---

## Data

The dataset comes from the StatsBomb open data for the 2019 Women’s World Cup.
The script

```text
scripts/make_wwc2019_shots.py