"""Synthetic jobs and resumes whose grade is fixed by construction. No real people, no LLM."""
import hashlib
import json
import random
from pathlib import Path

FAMILIES = {
    "search engineering": ["Python", "Elasticsearch", "BM25", "vector indexes", "PyTorch", "Kafka",
                           "learning to rank", "Kubernetes", "SQL", "gRPC"],
    "frontend": ["TypeScript", "React", "CSS", "Next.js", "accessibility", "Playwright", "GraphQL",
                 "Webpack", "design systems", "Vite"],
    "data analytics": ["SQL", "Tableau", "Power BI", "dbt", "Excel", "statistics", "A/B testing", "R",
                       "Airflow", "Looker"],
    "finance": ["financial modelling", "IFRS", "budgeting", "audit", "SAP", "forecasting", "tax",
                "treasury", "reconciliation", "Excel"],
    "nursing": ["patient assessment", "triage", "ICU care", "medication administration", "wound care",
                "EHR charting", "phlebotomy", "care planning", "infection control", "BLS"],
}
JOB_LINES = [
    "We are hiring for our {family} group.", "You will join a small team working on {family}.",
    "The role requires {a}.", "Day to day you will rely on {b}.", "Strong {c} is essential.",
    "We expect at least {years} years of relevant work.", "You will own projects from design to delivery.",
    "Clear written communication matters here.", "The position is hybrid with a flexible schedule.",
    "Our group serves customers in {place}.", "Team reference REF{ref}.",
]
CV_LINES = [
    "I have spent {years} years in {family}.", "My recent work used {a}.", "I regularly apply {b}.",
    "Colleagues ask me about {c}.", "I delivered projects from design to delivery.",
    "I write clear documentation.", "Previously based in {place}.", "I enjoy mentoring new teammates.",
    "Portfolio reference REF{ref}.", "I am looking for a role with more ownership.",
]
PLACES = ["Leeds", "Austin", "Pune", "Lagos", "Porto", "Osaka", "Denver", "Krakow", "Lima", "Cork"]


def _text(rng: random.Random, lines: list[str], family: str, skills: list[str], years: int) -> str:
    values = {"family": family, "years": years, "place": rng.choice(PLACES), "ref": rng.randrange(10**9),
              "a": skills[0], "b": skills[1], "c": skills[2]}
    picked = [line.format(**values) for line in lines]
    picked += [f"Hands-on with {skill}." for skill in skills[3:]]
    rng.shuffle(picked)
    return " ".join(picked)


def write(path: Path, seed: int = 13, n_jobs: int = 300) -> None:
    """For each job write one resume per grade: 3 all skills, 2 three of four, 1 one of four, 0 none."""
    rng = random.Random(seed)
    rows = []
    for j in range(n_jobs):
        family = rng.choice(sorted(FAMILIES))
        need = rng.sample(FAMILIES[family], 4)
        years = rng.randint(2, 8)
        job_text = _text(rng, JOB_LINES, family, need, years)
        for grade, shared in ((3, 4), (2, 3), (1, 1), (0, 0)):
            cv_family = family if grade else rng.choice(sorted(f for f in FAMILIES if f != family))
            spare = [s for s in FAMILIES[cv_family] if s not in need]
            have = rng.sample(need, shared) + rng.sample(spare, 4 - shared)
            rng.shuffle(have)
            cv_years = years + rng.randint(0, 3) if grade == 3 else max(1, years - rng.randint(0, 2))
            rows.append({"job_id": f"j{j}", "job_text": job_text, "job_skills": need,
                         "resume_id": "r" + hashlib.sha256(f"{seed}:{j}:{grade}".encode()).hexdigest()[:12],
                         "resume_text": _text(rng, CV_LINES, cv_family, have, cv_years),
                         "resume_skills": have, "grade": grade})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
