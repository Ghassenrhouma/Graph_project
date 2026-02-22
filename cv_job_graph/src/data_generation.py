"""
Step 1 — Synthetic Dataset Generation
Generates cv_nodes.csv, job_nodes.csv, and edges.csv with realistic data.
"""

import random
import pandas as pd
from faker import Faker
import os

# Reproducibility
SEED = 42
random.seed(SEED)
fake = Faker()
Faker.seed(SEED)

# Domain definitions with associated skills and job titles
DOMAINS = ["Data Science", "Finance", "Marketing", "Software Engineering", "HR"]

DOMAIN_SKILLS = {
    "Data Science": [
        "Python", "R", "SQL", "Machine Learning", "Deep Learning", "TensorFlow",
        "PyTorch", "Statistics", "Data Visualization", "Pandas", "Scikit-learn",
        "NLP", "Computer Vision", "Spark", "Tableau"
    ],
    "Finance": [
        "Excel", "Financial Modeling", "Risk Analysis", "Bloomberg", "SQL",
        "Python", "Accounting", "Valuation", "VBA", "SAP", "Compliance",
        "Portfolio Management", "Derivatives", "Auditing"
    ],
    "Marketing": [
        "SEO", "Google Analytics", "Content Strategy", "Social Media", "Copywriting",
        "Email Marketing", "PPC", "Branding", "Market Research", "CRM",
        "HubSpot", "Adobe Creative Suite", "A/B Testing", "Campaign Management"
    ],
    "Software Engineering": [
        "Python", "Java", "JavaScript", "C++", "React", "Node.js", "Docker",
        "Kubernetes", "AWS", "Git", "SQL", "REST APIs", "CI/CD", "Agile",
        "TypeScript", "Go", "Microservices"
    ],
    "HR": [
        "Recruiting", "Employee Relations", "HRIS", "Payroll", "Onboarding",
        "Performance Management", "Labor Law", "Training", "Compensation",
        "Benefits Administration", "Talent Acquisition", "Diversity & Inclusion",
        "Workforce Planning", "Conflict Resolution"
    ],
}

DOMAIN_JOB_TITLES = {
    "Data Science": [
        "Data Scientist", "Data Analyst", "ML Engineer", "Data Engineer",
        "AI Researcher", "Business Intelligence Analyst", "NLP Engineer",
        "Analytics Manager"
    ],
    "Finance": [
        "Financial Analyst", "Investment Banker", "Risk Manager", "Accountant",
        "Portfolio Manager", "Compliance Officer", "Auditor", "Treasury Analyst"
    ],
    "Marketing": [
        "Marketing Manager", "Digital Marketing Specialist", "SEO Analyst",
        "Content Strategist", "Brand Manager", "Growth Hacker",
        "Social Media Manager", "Campaign Manager"
    ],
    "Software Engineering": [
        "Software Engineer", "Backend Developer", "Frontend Developer",
        "Full Stack Developer", "DevOps Engineer", "Site Reliability Engineer",
        "Mobile Developer", "Cloud Architect"
    ],
    "HR": [
        "HR Manager", "Recruiter", "Talent Acquisition Specialist",
        "HR Business Partner", "Compensation Analyst", "Training Coordinator",
        "Employee Relations Manager", "HRIS Analyst"
    ],
}

COMPANIES = [
    "TechCorp", "FinanceHub", "MarketPro", "DevSolutions", "PeopleFirst",
    "DataWave", "CloudNine", "InnovateLab", "GrowthEngine", "PrimeSoft",
    "AlphaBank", "NexGen", "BrightPath", "CoreLogic", "QuantumLeap",
    "BlueShift", "SynergyAI", "PeakMetrics", "UrbanTech", "VistaCorp"
]


def _get_seniority(exp_years):
    """Derive seniority level from experience years."""
    if exp_years <= 2:
        return "Junior"
    elif exp_years <= 6:
        return "Mid"
    else:
        return "Senior"


def generate_cvs(n=200):
    """Generate n synthetic CV node records."""
    rows = []
    education_choices = ["Bachelor"] * 60 + ["Master"] * 30 + ["PhD"] * 10

    for i in range(1, n + 1):
        domain = random.choice(DOMAINS)
        exp = random.randint(0, 15)
        seniority = _get_seniority(exp)
        education = random.choice(education_choices)
        num_skills = random.randint(3, 7)
        skills = random.sample(DOMAIN_SKILLS[domain], min(num_skills, len(DOMAIN_SKILLS[domain])))

        rows.append({
            "cv_id": f"CV_{i:03d}",
            "name": fake.name(),
            "domain": domain,
            "experience_years": exp,
            "education_level": education,
            "skills": ", ".join(skills),
            "seniority": seniority,
        })

    return pd.DataFrame(rows)


def generate_jobs(n=80):
    """Generate n synthetic Job node records."""
    rows = []
    levels = ["Junior", "Mid", "Senior"]

    for i in range(1, n + 1):
        domain = random.choice(DOMAINS)
        level = random.choice(levels)
        title = random.choice(DOMAIN_JOB_TITLES[domain])
        company = random.choice(COMPANIES)
        num_skills = random.randint(3, 6)
        req_skills = random.sample(DOMAIN_SKILLS[domain], min(num_skills, len(DOMAIN_SKILLS[domain])))

        rows.append({
            "job_id": f"JOB_{i:03d}",
            "title": title,
            "company": company,
            "domain": domain,
            "level": level,
            "required_skills": ", ".join(req_skills),
        })

    return pd.DataFrame(rows)


def generate_edges(cv_df, job_df, target_edges=350):
    """
    Generate bipartite edges between CVs and Jobs.
    CVs are more likely to match jobs in the same domain AND matching seniority/level.
    Each CV gets 1-5 connections.
    """
    edges = set()
    cv_ids = cv_df["cv_id"].tolist()
    job_ids = job_df["job_id"].tolist()
    cv_domains = dict(zip(cv_df["cv_id"], cv_df["domain"]))
    cv_seniority = dict(zip(cv_df["cv_id"], cv_df["seniority"]))
    job_domains = dict(zip(job_df["job_id"], job_df["domain"]))
    job_levels = dict(zip(job_df["job_id"], job_df["level"]))

    # Group jobs by domain and by (domain, level) for structured sampling
    jobs_by_domain = {}
    jobs_by_domain_level = {}
    for _, row in job_df.iterrows():
        jobs_by_domain.setdefault(row["domain"], []).append(row["job_id"])
        key = (row["domain"], row["level"])
        jobs_by_domain_level.setdefault(key, []).append(row["job_id"])

    # Track edges per CV for efficient lookup
    cv_edge_count = {cv_id: 0 for cv_id in cv_ids}

    def _pick_job(cv_domain, cv_level):
        r = random.random()
        if r < 0.50 and (cv_domain, cv_level) in jobs_by_domain_level:
            return random.choice(jobs_by_domain_level[(cv_domain, cv_level)])
        elif r < 0.85 and cv_domain in jobs_by_domain:
            return random.choice(jobs_by_domain[cv_domain])
        else:
            return random.choice(job_ids)

    for cv_id in cv_ids:
        cv_domain = cv_domains[cv_id]
        cv_level = cv_seniority[cv_id]
        num_connections = random.randint(1, 5)
        attempts = 0

        while cv_edge_count[cv_id] < num_connections and attempts < 50:
            attempts += 1
            job_id = _pick_job(cv_domain, cv_level)
            edge = (cv_id, job_id)
            if edge not in edges:
                edges.add(edge)
                cv_edge_count[cv_id] += 1

    # If we have too many, subsample but GUARANTEE each CV keeps at least 1 edge
    edges = list(edges)
    if len(edges) > target_edges:
        # Separate: first edge per CV (protected) vs extra edges (can be removed)
        first_edges = {}
        extra_edges = []
        for e in edges:
            if e[0] not in first_edges:
                first_edges[e[0]] = e
            else:
                extra_edges.append(e)
        random.shuffle(extra_edges)
        n_to_keep = target_edges - len(first_edges)
        edges = list(first_edges.values()) + extra_edges[:max(n_to_keep, 0)]

    return pd.DataFrame(edges, columns=["cv_id", "job_id"])


def generate_all():
    """Main entry point: generate all datasets and print summary."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)

    print("  Generating CV nodes...")
    cv_df = generate_cvs(200)
    cv_df.to_csv(os.path.join(data_dir, "cv_nodes.csv"), index=False)

    print("  Generating Job nodes...")
    job_df = generate_jobs(80)
    job_df.to_csv(os.path.join(data_dir, "job_nodes.csv"), index=False)

    print("  Generating edges...")
    edges_df = generate_edges(cv_df, job_df, target_edges=350)
    edges_df.to_csv(os.path.join(data_dir, "edges.csv"), index=False)

    # Summary
    print(f"\n  === Dataset Summary ===")
    print(f"  CV nodes:  {len(cv_df)}")
    print(f"  Job nodes: {len(job_df)}")
    print(f"  Edges:     {len(edges_df)}")
    print(f"\n  CV domain distribution:")
    for domain, count in cv_df["domain"].value_counts().items():
        print(f"    {domain}: {count}")
    print(f"\n  Job domain distribution:")
    for domain, count in job_df["domain"].value_counts().items():
        print(f"    {domain}: {count}")

    # Average degree
    cv_degree = edges_df["cv_id"].value_counts()
    job_degree = edges_df["job_id"].value_counts()
    print(f"\n  Average degree (CV nodes):  {cv_degree.mean():.2f}")
    print(f"  Average degree (Job nodes): {job_degree.mean():.2f}")

    return cv_df, job_df, edges_df


if __name__ == "__main__":
    generate_all()
