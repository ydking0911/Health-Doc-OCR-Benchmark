from app.providers.common import parse_health_fields


def test_parse_health_fields_recovers_pp_ocrv5_split_korean_rows():
    raw_text = """
고혈압
혈압(최고/최저)
110
70
mg
빈혈등
16.6 g/de
당뇨병
공
복 혈 당
109 mg/de
혈청크레아티닌
1.0 mg/de
신사구체여과율(GFR)
84 mLl/min
"""

    fields = parse_health_fields(raw_text)

    assert fields["fasting_glucose"].value == 109
    assert fields["fasting_glucose"].unit == "mg/dL"
    assert fields["systolic_bp"].value == 110
    assert fields["diastolic_bp"].value == 70
    assert fields["hemoglobin"].value == 16.6


def test_parse_health_fields_recovers_bp_before_reference_ranges():
    raw_text = """
고혈압
혈압(최고/최저)
110
70
mg
120 미만/80 미만
120 - 139/80 -89
"""

    fields = parse_health_fields(raw_text)

    assert fields["systolic_bp"].value == 110
    assert fields["diastolic_bp"].value == 70
