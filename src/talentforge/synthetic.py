"""Synthetic resumes for the demo and the evaluation.

Each person is a spec written in code (role, level, skills, employers), so the evaluation knows
who should match which query. An LLM on OpenRouter writes the resume text from the spec, and every
resume is saved as a PDF so ingestion starts from real files. People, emails and companies are
fictional; phone numbers use the reserved 555-01xx range.

Usage: uv run python -m talentforge.synthetic [--batches 2]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import textwrap
from pathlib import Path
from typing import Any

import pymupdf
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from talentforge.config import LOG_FORMAT, REPO_ROOT, get_settings
from talentforge.tls import use_system_trust_store

logger = logging.getLogger(__name__)

DATA_DIR = REPO_ROOT / "data" / "synthetic"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GEN_MODEL = "google/gemini-2.5-flash-lite"
MAX_BATCHES = 2  # the 555-01xx phone range holds 100 numbers

Spec = dict[str, Any]

ROLES: dict[str, tuple[str, str, list[str]]] = {
    "backend": (
        "Backend Software Engineer",
        "B.Tech in Computer Science",
        ["Python", "Django", "FastAPI", "Java", "Spring Boot", "PostgreSQL", "REST APIs",
         "Docker", "Redis", "Kafka", "microservices"],
    ),
    "frontend": (
        "Frontend Developer",
        "B.Tech in Information Technology",
        ["React", "TypeScript", "JavaScript", "Next.js", "HTML", "CSS", "Redux", "Jest",
         "accessibility", "Webpack"],
    ),
    "data_scientist": (
        "Data Scientist",
        "M.Sc in Statistics",
        ["Python", "machine learning", "scikit-learn", "PyTorch", "NLP", "statistics",
         "A/B testing", "pandas", "feature engineering", "deep learning"],
    ),
    "data_analyst": (
        "Data Analyst",
        "B.Com with a Data Analytics certificate",
        ["SQL", "Excel", "Power BI", "Tableau", "Python", "dashboards", "reporting",
         "data cleaning", "stakeholder communication"],
    ),
    "devops": (
        "DevOps Engineer",
        "B.E. in Electronics",
        ["AWS", "Kubernetes", "Terraform", "CI/CD", "Jenkins", "GitHub Actions", "Linux",
         "Prometheus", "Docker", "monitoring"],
    ),
    "hr": (
        "HR Generalist",
        "MBA in Human Resources",
        ["recruiting", "sourcing", "onboarding", "employee relations", "HRIS", "payroll",
         "performance reviews", "labour law compliance", "talent acquisition"],
    ),
    "accountant": (
        "Accountant",
        "B.Com, CA Inter",
        ["general ledger", "reconciliation", "GST", "TDS", "Tally", "SAP FI", "month-end close",
         "audit", "financial statements", "accounts payable"],
    ),
    "sales": (
        "Sales Executive",
        "BBA in Marketing",
        ["B2B sales", "lead generation", "Salesforce", "negotiation", "quota attainment",
         "account management", "pipeline management", "cold calling", "key accounts"],
    ),
    "marketing": (
        "Digital Marketing Specialist",
        "MBA in Marketing",
        ["SEO", "SEM", "Google Ads", "social media", "content marketing", "email campaigns",
         "Google Analytics", "HubSpot", "marketing automation"],
    ),
    "ux": (
        "UX Designer",
        "B.Des in Interaction Design",
        ["Figma", "user research", "wireframing", "prototyping", "usability testing",
         "design systems", "interaction design", "Adobe XD"],
    ),
}
# Roles that sit close together, so the evaluation has near misses. Each person also gets one skill
# from their neighbour role.
NEIGHBOUR = {
    "backend": "devops", "frontend": "ux", "data_scientist": "data_analyst",
    "data_analyst": "data_scientist", "devops": "backend", "hr": "sales",
    "accountant": "data_analyst", "sales": "marketing", "marketing": "sales", "ux": "frontend",
}
LEVELS = [("Junior", 1, 2), ("", 3, 4), ("", 4, 6), ("Senior", 7, 10), ("Lead", 10, 14)]
FIRST = [
    "Aarav", "Ananya", "Vihaan", "Diya", "Arjun", "Isha", "Kabir", "Meera", "Rohan", "Saanvi",
    "Aditya", "Kavya", "Ishaan", "Nisha", "Karan", "Pooja", "Siddharth", "Riya", "Varun", "Sneha",
    "Nikhil", "Tara", "Manav", "Leela", "Dev", "Priya", "Yash", "Anjali", "Rahul", "Neha", "Aryan",
    "Shreya", "Kunal", "Divya", "Harsh", "Lakshmi", "Omkar", "Zoya", "Pranav", "Fatima", "Tejas",
    "Gauri", "Imran", "Simran", "Abhay", "Rashmi", "Vikram", "Aditi", "Farhan", "Swati",
]
LAST = [
    "Sharma", "Iyer", "Reddy", "Nair", "Patel", "Gupta", "Menon", "Rao", "Kulkarni", "Banerjee",
    "Singh", "Das", "Joshi", "Pillai", "Chatterjee", "Kapoor", "Bhat", "Mehta", "Desai", "Verma",
    "Shetty", "Ghosh", "Agarwal", "Khan", "Naidu",
]
COMPANIES = [
    "Nimbus Systems", "Kestrel Analytics", "Bluepeak Software", "Orchid Fintech", "Saffron Retail",
    "Lattice Labs", "Monsoon Media", "Indigo Logistics", "Tamarind Health", "Copperleaf Consulting",
    "Vantage Cloudworks", "Peacock Payments", "Granite Infra", "Lotus Learning", "Harbor Insurance",
    "Zephyr Mobility",
]
CITIES = ["Bengaluru", "Pune", "Hyderabad", "Chennai", "Mumbai", "Gurugram", "Kochi", "Ahmedabad"]
UNIS = [
    "Anna University", "University of Mumbai", "Delhi University", "Jadavpur University",
    "VIT Vellore", "Osmania University", "Savitribai Phule Pune University", "Amity University",
]
SYSTEM_PROMPT = (
    "You write realistic plain-text resumes for software test data. Output only the resume text."
)


def make_specs(batches: int = MAX_BATCHES) -> list[Spec]:
    """`batches` x 50 specs: every role at every level once per batch.

    Deterministic (seed 42). Adding a batch never changes the earlier ones, so cached texts
    stay valid.
    """
    if not 1 <= batches <= MAX_BATCHES:
        raise ValueError(f"batches must be between 1 and {MAX_BATCHES}")
    rng = random.Random(42)
    names = [f"{first} {surname}" for first in FIRST for surname in LAST]
    rng.shuffle(names)
    specs: list[Spec] = []
    for batch in range(batches):
        for role_key, (role_title, degree, pool) in ROLES.items():
            for level_no, (level, low, high) in enumerate(LEVELS, 1):
                years = rng.randint(low, high)
                name = names[len(specs)]
                first, surname = name.split()
                skills = rng.sample(pool, k=rng.randint(5, 7))
                neighbour_pool = ROLES[NEIGHBOUR[role_key]][2]
                extra = rng.choice([s for s in neighbour_pool if s not in skills])
                n_jobs = 1 if years <= 2 else (2 if years <= 6 else 3)
                specs.append(
                    {
                        "candidate_id": f"syn-{role_key}-{batch * len(LEVELS) + level_no}",
                        "role": role_key,
                        "name": name,
                        "email": f"{first.lower()}.{surname.lower()}@example.com",
                        "phone": f"+1 (415) 555-01{len(specs):02d}",
                        "city": rng.choice(CITIES),
                        "title": f"{level} {role_title}".strip(),
                        "years": years,
                        "skills": skills,
                        "extra_skill": extra,
                        "employers": rng.sample(COMPANIES, n_jobs),
                        "degree": degree,
                        "university": rng.choice(UNIS),
                        "grad_year": 2026 - years - rng.randint(0, 1),
                    }
                )
    return specs


def resume_prompt(spec: Spec) -> str:
    """The instruction the LLM gets for one person."""
    skills = ", ".join([*spec["skills"], spec["extra_skill"]])
    lines = [
        "Write a resume for this fictional candidate.",
        "",
        f"Name: {spec['name']}",
        f"Contact line (copy exactly): {spec['email']} | {spec['phone']} | {spec['city']}, India",
        f"Current title: {spec['title']}",
        f"Total experience: {spec['years']} years",
        f"Skills to show (use these and do not add other technical skills): {skills}",
        f"Employers, most recent first: {', '.join(spec['employers'])}",
        f"Education: {spec['degree']}, {spec['university']}, {spec['grad_year']}",
        "",
        "Format rules:",
        "- Line 1: the full name. Line 2: the contact line. "
        "Line 3: the current title in capital letters.",
        "- Then these headings, each on its own line, in this order: "
        "SUMMARY, SKILLS, EXPERIENCE, EDUCATION.",
        "- SKILLS: one comma-separated line.",
        '- EXPERIENCE: for each employer, a job title line, then a line "Company | Mon YYYY - '
        'Mon YYYY" (the most recent ends with "Present"), then 3 to 5 lines starting with "- " '
        "describing concrete work and results that use the skills above.",
        "- No markdown, no asterisks, no tables. 300 to 500 words.",
    ]
    return "\n".join(lines)


def generate_texts(
    specs: list[Spec], text_dir: Path, *, model: str = GEN_MODEL, max_concurrency: int = 8
) -> tuple[dict[str, str], dict[str, int]]:
    """Write a resume for every spec without a cached text. Returns all texts and token counts."""
    text_dir.mkdir(parents=True, exist_ok=True)

    def path(spec: Spec) -> Path:
        return text_dir / f"{spec['candidate_id']}.txt"

    missing = [s for s in specs if not path(s).exists()]
    usage = {"calls": len(missing), "input_tokens": 0, "output_tokens": 0}
    if missing:
        key = get_settings().openrouter_api_key
        if key is None:
            raise RuntimeError("OPENROUTER_API_KEY is not set (add it to .env)")
        llm = ChatOpenAI(
            model=model,
            base_url=OPENROUTER_BASE_URL,
            api_key=key,
            temperature=0.8,
            max_completion_tokens=1400,
            max_retries=4,
            timeout=90,
            default_headers={"X-Title": "TalentForge"},
        )
        prompts: list[LanguageModelInput] = [
            [SystemMessage(SYSTEM_PROMPT), HumanMessage(resume_prompt(s))] for s in missing
        ]
        with get_usage_metadata_callback() as callback:
            replies = llm.batch(prompts, config={"max_concurrency": max_concurrency})
        for spec, reply in zip(missing, replies, strict=True):
            path(spec).write_text(str(reply.content).strip(), encoding="utf-8")
        for counts in callback.usage_metadata.values():
            usage["input_tokens"] += counts["input_tokens"]
            usage["output_tokens"] += counts["output_tokens"]
    texts = {s["candidate_id"]: path(s).read_text(encoding="utf-8") for s in specs}
    return texts, usage


def write_pdf(text: str, path: Path) -> None:
    """Render plain text to a simple A4 PDF (Helvetica 10 pt, lines wrapped at 95 characters)."""
    doc = pymupdf.open()
    page: Any = None
    y = 0.0
    for raw in text.replace("*", "").splitlines():
        for line in textwrap.wrap(raw, 95) or [""]:
            if page is None or y > 800:
                page, y = doc.new_page(width=595, height=842), 50.0
            page.insert_text((50, y), line, fontsize=10, fontname="helv")
            y += 14
    doc.save(path)
    doc.close()


def main(argv: list[str] | None = None) -> int:
    """Create the specs, write the missing resumes and render every PDF."""
    parser = argparse.ArgumentParser(description="Generate synthetic resumes (specs, text, PDFs).")
    parser.add_argument("--batches", type=int, default=MAX_BATCHES, help="50 resumes per batch")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    use_system_trust_store()

    specs = make_specs(args.batches)
    spec_file = args.data_dir / "specs.json"
    if spec_file.exists():
        old = json.loads(spec_file.read_text(encoding="utf-8"))
        shared = min(len(old), len(specs))
        if old[:shared] != specs[:shared]:
            logger.error("%s does not match the specs; cached texts would not fit", spec_file)
            return 1
    args.data_dir.mkdir(parents=True, exist_ok=True)
    spec_file.write_text(json.dumps(specs, indent=1), encoding="utf-8")

    texts, usage = generate_texts(specs, args.data_dir / "text")
    pdf_dir = args.data_dir / "pdf"
    pdf_dir.mkdir(exist_ok=True)
    for candidate_id, text in texts.items():
        write_pdf(text, pdf_dir / f"{candidate_id}.pdf")
    logger.info(
        "%d specs | %d resumes written now (%d input, %d output tokens) | %d PDFs in %s",
        len(specs), usage["calls"], usage["input_tokens"], usage["output_tokens"],
        len(texts), pdf_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
