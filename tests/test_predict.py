from pump_predictor.predict import build_row, load_bundle, predict_status

VALID_LABELS = {"functional", "functional needs repair", "non functional"}


def test_prediction_is_a_valid_label():
    result = predict_status({"region": "Iringa", "quantity": "enough"})
    assert result["prediction"] in VALID_LABELS


def test_probabilities_sum_to_one():
    result = predict_status({"region": "Iringa", "quantity": "enough"})
    total = sum(result["probabilities"].values())
    assert abs(total - 1.0) < 1e-6


def test_probabilities_cover_all_three_classes():
    result = predict_status({})
    assert set(result["probabilities"]) == VALID_LABELS


def test_pump_age_is_calculated():
    row = build_row({"construction_year": 2000})
    assert row["pump_age"] == row["year_recorded"] - 2000


def test_pump_age_is_never_negative():
    row = build_row({"construction_year": 2100})
    assert row["pump_age"] == 0


def test_region_sets_region_code():
    bundle = load_bundle()
    row = build_row({"region": "Iringa"})
    assert row["region_code"] == bundle["region_info"]["Iringa"]["region_code"]


def test_user_input_overrides_region_default():
    row = build_row({"region": "Iringa", "latitude": -5.5})
    assert row["latitude"] == -5.5