# Tanzania Water Pump Status Predictor

A machine learning web app that predicts whether a water pump in Tanzania is
**functional**, **functional but needs repair**, or **non functional**.

**Live demo:** https://tz-water-pump.streamlit.app/

## Why this project matters
Thousands of water pumps across Tanzania break down, and communities lose access
to clean water. A model that flags pumps likely to fail can help repair teams
decide where to go first.

## Data
- Source: *Pump it Up: Data Mining the Water Table* (DrivenData), data from the
  Tanzanian Ministry of Water and Taarifa.
- 59,400 pumps, 40 features (location, pump type, water quantity, age, management).
- Classes are imbalanced: 54% functional, 38% non functional, 7% needs repair.

## What I did
1. Explored the data and found hidden missing values (zeros in `construction_year`,
   `gps_height`, `population`, `amount_tsh` and `longitude`).
2. Cleaned the data, filled missing values, removed redundant columns and
   grouped rare categories.
3. Created a new feature, `pump_age` (year recorded minus year built).
4. Split the data 80/20 with stratification to keep the class balance.
5. Trained a Random Forest and compared settings. I used balanced class weights
   together with a larger minimum leaf size(`min_samples_leaf=2`) helped the
   model find far more of the rare "needs repair" pumps.
7. Built a Streamlit app where users describe a pump and get a prediction.
8. Reduced the model from 200 to 60 trees and compressed it (16 MB),
   with the same accuracy (78.6%) and macro F1 (0.70).
   
   

## Results (validation set, 11,880 pumps)
| Metric | Value |
|---|---|
| Accuracy | 78.6% |
| Macro F1 | 0.70 |
| Recall for "needs repair" | 0.56 (was 0.33 before balancing) |
| Majority-class baseline accuracy | 54.3% |

Trade-off: balancing the classes lowered overall accuracy by about 2 points
but found far more of the pumps that need repair. 

Note: these are validation metrics from one 80/20 split, and the final model
was trained on 47,520 pumps (80% of the data).

## Run it locally
~~~bash
pip install -r requirements.txt
streamlit run app.py
~~~

## Files
- `app.py` - the Streamlit app
- `pump_model.joblib` - the trained model and preprocessing information
- `requirements.txt` - Python libraries

## Project structure

```
water-pump-predictor/
├── app.py                  Streamlit web app
├── pump_model.joblib       Trained Random Forest model and preprocessing info
├── pump_predictor/
│   ├── __init__.py
│   ├── predict.py          Prediction logic (shared by the app and the API)
│   └── api.py              FastAPI REST API
├── tests/
│   ├── test_predict.py     Tests for the prediction logic
│   └── test_api.py         Tests for the API
├── requirements.txt
└── README.md
```

The prediction logic lives in one place (`predict.py`) and is used by both the
Streamlit app and the API, so they always give the same answer.

## REST API

Besides the web app, the model is available as a REST API built with FastAPI.

Install the extra packages and start the server:

```
pip install fastapi uvicorn
uvicorn pump_predictor.api:app --reload
```

Then open http://127.0.0.1:8000/docs for interactive documentation.

| Endpoint | Method | What it does |
|---|---|---|
| `/health` | GET | Checks that the API is running |
| `/regions` | GET | Lists the regions the model knows |
| `/predict` | POST | Returns the predicted status and class probabilities |

Example request body (every field is optional, missing ones use defaults):

```json
{"region": "Iringa", "quantity": "enough"}
```

Example response:

```json
{
  "prediction": "functional",
  "probabilities": {
    "functional": 0.84,
    "functional needs repair": 0.04,
    "non functional": 0.12
  }
}
```

The API validates its input. Text fields only accept values the model was
trained on (for `quantity`: `dry`, `enough`, `insufficient`, `seasonal`,
`unknown`), and `construction_year` must be between 1960 and 2013. Invalid
requests return a `422` error that lists the valid values.

## Tests

The project has 13 automated tests (7 for the prediction logic, 6 for the API).

```
pip install pytest httpx
python -m pytest -v
```

## Limitations

- Predictions reflect patterns in the data, not causes. For example, a pump
  with an unknown water quantity was predicted non functional in a test with
  default values.
- Fields such as funder and installer use the most common value from the
  training data.
- This is a demo project, not an official assessment tool.

## Author
_Salumu Mshana_ - GitHub: SIRLIM-SMS
