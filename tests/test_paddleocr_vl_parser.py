from app.providers.common import parse_paddleocr_vl_fields


def test_parse_paddleocr_vl_html_table_extracts_checkup_fields():
    raw_html = """
    <table>
      <tr><td rowspan="3">비만</td><td colspan="2">체 질 땅 지 수</td><td>24.1 kg/m²</td></tr>
      <tr><td>고월암</td><td colspan="2">월암(좌고/좌저)</td><td>110 / 70 mmHg</td></tr>
      <tr><td>빈월 등</td><td colspan="2">혈 색 소</td><td>16.6 g/dl</td></tr>
      <tr><td>간장질환</td><td colspan="2">AST(SGOT)</td><td>21 U/L</td></tr>
      <tr><td>간장질환</td><td colspan="2">ALT(SGPT)</td><td>23 U/L</td></tr>
      <tr><td>간장질환</td><td colspan="2">감마지티피</td><td>24 U/L</td></tr>
      <tr><td>신장질환</td><td colspan="2">혈청크레아티닌</td><td>0.9 mg/dL</td></tr>
      <tr><td>신장질환</td><td colspan="2">신사구체여과율</td><td>91 mL/min/1.73m²</td></tr>
      <tr><td>당뇨질환</td><td colspan="2">공복 혈당</td><td>105 mg/dL</td></tr>
    </table>
    """

    fields = parse_paddleocr_vl_fields(raw_html)

    assert fields["bmi"].value == 24.1
    assert fields["systolic_bp"].value == 110.0
    assert fields["diastolic_bp"].value == 70.0
    assert fields["hemoglobin"].value == 16.6
    assert fields["ast"].value == 21.0
    assert fields["alt"].value == 23.0
    assert fields["gamma_gtp"].value == 24.0
    assert fields["creatinine"].value == 0.9
    assert fields["egfr"].value == 91.0
    assert fields["fasting_glucose"].value == 105.0
