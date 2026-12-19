import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Tanzania Water Pump Predictor", page_icon="💧", layout="wide")


@st.cache_resource
def load_bundle():

    return joblib.load("pump_model.joblib")


bundle = load_bundle()
model = bundle["model"]
columns = bundle["columns"]
defaults = bundle["defaults"]
options = bundle["options"]
region_info = bundle["region_info"]


def pick(label, col, container=st):

    values = options[col]
    index = values.index(str(defaults[col])) if str(defaults[col]) in values else 0
    return container.selectbox(label, values, index=index)


st.title("💧 Tanzania Water Pump Status Predictor")
st.write(
    "Describe a water pump and the model predicts whether it is **functional**, "
    "**functional but needs repair**, or **non functional**. "
    "Trained on 47,520 of the 59,400 pumps in the Pump it Up dataset"
    "(the rest were kept aside to test the model)."
)


left, right = st.columns(2)

with left:
    st.subheader("Location")
    region = pick("Region", "region", left)
    info = region_info[region]
    latitude = left.number_input("Latitude", value=info["latitude"], format="%.4f", key=f"lat_{region}")
    longitude = left.number_input("Longitude", value=info["longitude"], format="%.4f", key=f"lon_{region}")
    gps_height = left.number_input("Altitude (m)", value=int(info["gps_height"]), step=10, key=f"alt_{region}")
    basin = pick("Water basin", "basin", left)
    population = left.number_input("Population around the pump", value=int(defaults["population"]), min_value=0, step=10)

with right:
    st.subheader("Pump details")
    quantity = pick("Water quantity", "quantity", right)
    waterpoint_type = pick("Waterpoint type", "waterpoint_type", right)
    extraction_type = pick("Extraction type", "extraction_type", right)
    source = pick("Water source", "source", right)
    water_quality = pick("Water quality", "water_quality", right)
    construction_year = right.number_input("Construction year", value=int(defaults["construction_year"]), min_value=1960, max_value=2013)

with st.expander("More options (management and payment)"):
    c1, c2, c3 = st.columns(3)
    management = pick("Management", "management", c1)
    payment = pick("Payment", "payment", c2)
    permit = pick("Permit", "permit", c3)
    amount_tsh = c1.number_input("Static water head (amount_tsh)", value=float(defaults["amount_tsh"]), min_value=0.0)
    scheme_management = pick("Scheme management", "scheme_management", c2)
    public_meeting = pick("Public meeting held", "public_meeting", c3)


year_recorded = int(defaults["year_recorded"])
row = dict(defaults)
row.update({
    "region": region,
    "region_code": info["region_code"],
    "district_code": info["district_code"],
    "latitude": latitude,
    "longitude": longitude,
    "gps_height": gps_height,
    "basin": basin,
    "population": population,
    "quantity": quantity,
    "waterpoint_type": waterpoint_type,
    "extraction_type": extraction_type,
    "source": source,
    "water_quality": water_quality,
    "construction_year": construction_year,
    "management": management,
    "payment": payment,
    "permit": permit,
    "amount_tsh": amount_tsh,
    "scheme_management": scheme_management,
    "public_meeting": public_meeting,
    "year_recorded": year_recorded,
    "pump_age": max(year_recorded - construction_year, 0),
})

if st.button("Predict pump status", type="primary"):
    row_df = pd.DataFrame([row])
    row_encoded = pd.get_dummies(row_df, dtype=int).reindex(columns=columns, fill_value=0)

    prediction = model.predict(row_encoded)[0]
    probabilities = pd.Series(model.predict_proba(row_encoded)[0], index=model.classes_)

    colors = {"functional": "green", "functional needs repair": "orange", "non functional": "red"}
    st.markdown(f"### Prediction: :{colors.get(prediction, 'blue')}[{prediction}]")
    st.write("Model confidence for each outcome:")
    st.bar_chart(probabilities)
    st.caption(
        "Other fields (funder, installer, local government area) use the most common value "
        "in the training data. This is a demo model, not an official assessment."
    )
