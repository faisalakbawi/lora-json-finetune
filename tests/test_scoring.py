from lorajson.scoring import parse_json, score_rows, validate, field_scores
from lorajson.schema import JobPosting

GOLD = {"title": "ML Engineer", "company": "NovaLabs", "location": "Milan",
        "remote": "remote", "salary": "EUR 50k", "skills": ["Python", "SQL"]}


def test_parse_plain_json():
    assert parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_with_surrounding_text():
    assert parse_json('sure! {"a": 1} hope that helps') == {"a": 1}


def test_parse_failures():
    assert parse_json("no json here") is None
    assert parse_json('{"a": ') is None
    assert parse_json("[1, 2]") is None  # not an object


def test_validate_roundtrip():
    assert validate(GOLD) is not None
    assert validate({**GOLD, "remote": "Remote"}) is None


def test_field_scores_perfect():
    pred = JobPosting.model_validate(GOLD)
    assert all(v == 1.0 for v in field_scores(pred, GOLD).values())


def test_field_scores_none_pred_zeroes():
    assert all(v == 0.0 for v in field_scores(None, GOLD).values())


def test_salary_normalization():
    pred = JobPosting.model_validate({**GOLD, "salary": "EUR 50k "})
    assert field_scores(pred, GOLD)["salary"] == 1.0


def test_skills_f1_partial():
    pred = JobPosting.model_validate({**GOLD, "skills": ["Python", "Go"]})
    assert field_scores(pred, GOLD)["skills"] == 0.5


def test_score_rows_aggregates():
    rows = [
        {"output": '{"title":"ML Engineer","company":"NovaLabs","location":"Milan","remote":"remote","salary":"EUR 50k","skills":["Python","SQL"]}',
         "gold": GOLD},
        {"output": "garbage", "gold": GOLD},
    ]
    m = score_rows(rows)
    assert m["json_parse_rate"] == 0.5
    assert m["schema_valid_rate"] == 0.5
    assert m["acc_remote"] == 0.5
