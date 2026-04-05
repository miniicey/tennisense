# TenniSense AI

ML match analysis system built with Python, scikit-learn, pandas, and matplotlib.

- Predictive models achieving **78% accuracy** on high-confidence match predictions
- Processes 12,000+ matches across 10 simulated ATP seasons
- Data visualisation dashboard (9 panels)
- Personalised player improvement recommendation system

## Setup

```bash
pip install -r requirements.txt
python main.py
```

## Project Structure

```
tennisense/
├── src/
│   ├── data_generator.py    # atp match data simulator
│   ├── preprocessing.py     # feature engineering (43 features + elo)
│   ├── models.py            # logistic regression + mlp training
│   ├── visualisation.py     # matplotlib dashboard
│   └── recommendation.py   # player improvement engine
├── notebooks/
│   └── TenniSense_AI.ipynb  # full walkthrough notebook
├── outputs/                 # generated charts and reports
├── main.py                  # run the full pipeline
└── requirements.txt
```

## Tech Stack

Python · scikit-learn · pandas · matplotlib · NumPy
