"""Synthetic job-posting generator: templated text + gold JSON.

Self-authored training data. Train and holdout splits use disjoint companies,
titles and locations so the holdout tests generalization, not memorization.
"""

import json
import random

FIRST = ["Nova", "Blue", "Red", "Green", "Silver", "Golden", "Prime", "Swift",
         "Bright", "Clear", "True", "Open", "Peak", "Bold", "Next", "Free"]
SECOND_TRAIN = ["Labs", "Systems", "Works", "Soft", "Data", "Cloud", "Logic",
                "Ware", "Tech", "Apps"]
SECOND_HOLDOUT = ["Corp", "Hub", "Base", "Flow", "Mind", "Stack", "Point", "Line"]

TITLES_TRAIN = [
    "Backend Developer", "Data Analyst", "ML Engineer", "DevOps Engineer",
    "Frontend Developer", "QA Engineer", "Product Manager", "Support Engineer",
    "Data Engineer", "Security Analyst", "Mobile Developer", "Site Reliability Engineer",
]
TITLES_HOLDOUT = [
    "Platform Engineer", "AI Researcher", "Cloud Architect", "Release Manager",
    "Technical Writer", "Solutions Engineer",
]

LOC_TRAIN = ["Milan", "Rome", "Turin", "Berlin", "Madrid", "Lisbon", "Paris",
             "Amsterdam", "Vienna", "Prague", "Dublin", "Warsaw"]
LOC_HOLDOUT = ["Porto", "Lyon", "Hamburg", "Brussels", "Oslo", "Tallinn"]

SKILLS = ["Python", "SQL", "Docker", "Kubernetes", "React", "TypeScript",
          "AWS", "Terraform", "PyTorch", "Git", "Linux", "FastAPI", "Redis",
          "PostgreSQL", "Spark", "Kafka", "Go", "Rust", "CI/CD", "GraphQL"]

REMOTE_PHRASES = {
    "onsite": ["on-site in {loc}", "from our office in {loc}",
               "on site in {loc}"],
    "hybrid": ["hybrid, based in {loc}", "a hybrid role in {loc}",
               "hybrid (office in {loc})"],
    "remote": ["fully remote", "remote-first", "100% remote"],
}
LOC_EXTRA = {"remote": "Based anywhere; team hub in {loc}.",
             "hybrid": " ", "onsite": " "}

TEMPLATES = [
    "{company} is hiring a {title} in {loc}. This is {remote_p}. You will use {skills}. {salary_p}",
    "We are {company}, looking for a {title}. The role is {remote_p}. Stack: {skills}. Location: {loc}. {salary_p}",
    "{title} wanted at {company}. Work {remote_p}. Must know {skills}. {salary_p}",
    "Join {company} as a {title} ({remote_p}). Day to day: {skills}. The team sits in {loc}. {salary_p}",
    "Hiring: {title}, {company}, {loc}. {remote_pc}. Skills needed: {skills}. {salary_p}",
]
SALARY = ["Salary: EUR {s}k per year.", "Pay range EUR {s}k-{s2}k.",
          "Compensation EUR {s}k.", "We offer EUR {s}k annually.", ""]


def _one(rng: random.Random, seconds: list[str], titles: list[str],
         locs: list[str], allow_salary: bool) -> dict:
    company = rng.choice(FIRST) + rng.choice(seconds)
    title = rng.choice(titles)
    loc = rng.choice(locs)
    remote = rng.choice(["onsite", "hybrid", "remote"])
    remote_p = rng.choice(REMOTE_PHRASES[remote]).format(loc=loc)
    skills = rng.sample(SKILLS, rng.randint(2, 4))
    has_salary = allow_salary and rng.random() < 0.7
    salary = None
    salary_p = ""
    if has_salary:
        s = rng.randint(30, 90)
        s2 = s + rng.randint(5, 20)
        salary_p = rng.choice(SALARY).format(s=s, s2=s2).strip()
        if salary_p:
            # gold carries the canonical compact form
            salary = f"EUR {s}k" if "{s2}" not in salary_p and f"{s2}" not in salary_p else f"EUR {s}k-{s2}k"
    text = rng.choice(TEMPLATES).format(
        company=company, title=title, loc=loc, remote_p=remote_p,
        remote_pc=remote_p.capitalize(), skills=", ".join(skills),
        salary_p=salary_p)
    text = " ".join(text.split())  # collapse double spaces from empty salary
    gold = {"title": title, "company": company, "location": loc,
            "remote": remote, "salary": salary, "skills": skills}
    return {"text": text, "gold": gold}


def generate(n_train: int = 150, n_holdout: int = 60, seed: int = 7) -> dict:
    rng = random.Random(seed)
    train = [_one(rng, SECOND_TRAIN, TITLES_TRAIN, LOC_TRAIN, True)
             for _ in range(n_train)]
    holdout = [_one(rng, SECOND_HOLDOUT, TITLES_HOLDOUT, LOC_HOLDOUT, True)
               for _ in range(n_holdout)]
    # entity disjointness guard
    tr_comp = {t["gold"]["company"] for t in train}
    ho_comp = {t["gold"]["company"] for t in holdout}
    assert not (tr_comp & ho_comp), "company leak between splits"
    return {"train": train, "holdout": holdout}


if __name__ == "__main__":
    out = generate()
    for split, rows in out.items():
        with open(f"data/{split}.json", "w") as f:
            json.dump(rows, f, indent=1)
    print({k: len(v) for k, v in out.items()})
