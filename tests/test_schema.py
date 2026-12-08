import pytest
from pydantic import ValidationError

from lorajson.schema import JobPosting

GOOD = {"title": "ML Engineer", "company": "NovaLabs", "location": "Milan",
        "remote": "remote", "salary": "EUR 50k", "skills": ["Python"]}


def test_valid_posting():
    j = JobPosting.model_validate(GOOD)
    assert j.remote == "remote" and j.salary == "EUR 50k"


def test_remote_enum_rejects_other_values():
    for bad in ("Remote", "on-site", "yes", "", "hybrid "):
        with pytest.raises(ValidationError):
            JobPosting.model_validate({**GOOD, "remote": bad})


def test_salary_optional():
    j = JobPosting.model_validate({**GOOD, "salary": None})
    assert j.salary is None


def test_skills_nonempty():
    with pytest.raises(ValidationError):
        JobPosting.model_validate({**GOOD, "skills": []})


def test_missing_required_field():
    for f in ("title", "company", "location", "remote", "skills"):
        with pytest.raises(ValidationError):
            JobPosting.model_validate({k: v for k, v in GOOD.items() if k != f})
