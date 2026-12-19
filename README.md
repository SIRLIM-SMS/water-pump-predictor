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

## Author
_Salumu Mshana_ - GitHub: SIRLIM-SMS
