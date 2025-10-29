import datetime as dt
import re
import json
import random
from pathlib import Path
import litellm
from pydantic import BaseModel
from dotenv import load_dotenv
from faker import Faker

load_dotenv()


class ProfileData(BaseModel):
    name: str
    dob: dt.date
    age: int
    country: str
    city: str | None = None
    address: str | None = None
    phone: str | None = None
    email: str | None = None


def generate_faker_profile(locale: str = "en_US") -> tuple[ProfileData, dict]:
    fake = Faker(locale)
    dob = fake.date_of_birth(minimum_age=25, maximum_age=65)
    today = dt.date.today()
    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))

    import random

    include_optional = random.random() > 0.3

    profile = ProfileData(
        name=fake.name(),
        dob=dob,
        age=age,
        country=fake.country_code(),
        city=fake.city() if include_optional else None,
        address=fake.address().replace("\n", ", ") if include_optional else None,
        phone=fake.phone_number() if include_optional else None,
        email=fake.email() if include_optional else None,
    )

    extra_context = {
        "job_title": fake.job(),
        "company": fake.company(),
        "education": f"BS in {fake.job().split()[0]} from {fake.company()} University",
        "interests": [
            fake.bs().split()[0].title(),
            fake.bs().split()[0].title(),
            fake.catch_phrase().split()[0].lower(),
        ],
    }

    return profile, extra_context


def generate_source_extracts(profile: ProfileData, extra_context: dict, num_sources: int = 4) -> list[dict]:
    location = f"{profile.city}, {profile.country}" if profile.city else profile.country

    prompt = f"""Generate {num_sources} realistic source extracts about this person from different source types (LinkedIn, company blog, news article, interview, podcast transcript, etc.).

Person details:
- Name: {profile.name}
- Age: {profile.age}
- Location: {location}
- Job: {extra_context['job_title']} at {extra_context['company']}
- Education: {extra_context['education']}
- Interests: {', '.join(extra_context['interests'])}

Requirements for EACH source:
1. ALWAYS include the person's name
2. Usually DON'T mention age (only include in ~20% of sources if it feels natural)
3. Include 4-5 sentences of realistic, detailed context
4. Mention SOME but NOT ALL details from above (2-3 details per article)
5. Add 1-2 plausible additional details not in the original data
6. Use natural variations in how details are presented
7. Make the text feel like a real excerpt from that source type
8. DO NOT include source type labels like "LINKEDIN:" or "COMPANY_BLOG:" in the text
9. Generate a realistic URL matching the source type

Return as a JSON array of objects with "url" and "text" keys."""

    response = litellm.completion(
        model="openai/gpt-4.1",
        messages=[{"role": "user", "content": prompt}],
    )

    content = response.choices[0].message.content.strip()
    if content.startswith("```json"):
        content = content[7:]
    if content.endswith("```"):
        content = content[:-3]

    return json.loads(content.strip())


def generate_summary(profile: ProfileData, sources: list[dict]) -> str:
    articles_text = "\n\n".join([f"Article {i+1}: {source['text']}" for i, source in enumerate(sources)])

    original_data = f"""Original Profile Data:
- Name: {profile.name}
- Date of Birth: {profile.dob}
- Age: {profile.age}
- Country: {profile.country}
- City: {profile.city if profile.city else 'Not specified'}
- Address: {profile.address if profile.address else 'Not specified'}
- Phone: {profile.phone if profile.phone else 'Not specified'}
- Email: {profile.email if profile.email else 'Not specified'}"""

    prompt = f"""Based on the original profile data AND the following articles about {profile.name}, write a 5-8 sentence biographical summary.

{original_data}

Articles:
{articles_text}

Requirements:
1. Include ALL available information from the original profile data
2. ONLY include verifiable, identifiable facts (job titles, companies, education, locations, specific achievements)
3. DO NOT include subjective statements like "passionate about", "dedicated to", "enthusiastic", etc.
4. DO NOT include personality traits or emotions
5. Focus on concrete facts: where they work, what they do, where they studied, where they live, specific projects/accomplishments
6. Write in third person
7. Make it 5-8 sentences
8. Synthesize information from multiple articles where facts overlap

Return ONLY the summary text, no JSON, no formatting."""

    response = litellm.completion(
        model="openai/gpt-4.1",
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content.strip()


def save_profile(profile: ProfileData, sources: list[dict], summary: str):
    clean_name = re.sub(r"\b(Dr\.|Prof\.|Mr\.|Ms\.|Mrs\.|B\.A\.|M\.A\.|Ph\.D\.)\b", "", profile.name)
    name_parts = [p for p in clean_name.split() if p.strip()]
    first_name = name_parts[0].lower().replace(".", "")
    last_name = name_parts[-1].lower().replace(".", "")
    filename = f"{first_name}_{last_name}.json"

    profiles_dir = Path("data/profiles")
    profiles_dir.mkdir(parents=True, exist_ok=True)

    data = {
        "original": profile.model_dump(mode="json"),
        "summary": summary,
        "researched": sources,
    }

    filepath = profiles_dir / filename
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)

    print(f"✓ Saved profile for {profile.name} to {filepath}")


def generate_profiles(count: int = 1):
    locales = ["en_US", "en_GB", "de_DE", "fr_FR", "es_ES", "ja_JP", "pt_BR"]

    for i in range(count):
        locale = locales[i % len(locales)]
        print(f"\nGenerating profile {i+1}/{count} with locale {locale}...")

        profile, extra_context = generate_faker_profile(locale)
        print(f"  Person: {profile.name}, {profile.age}, {extra_context['job_title']}")

        num_sources = random.randint(4, 8)
        print(f"  Generating {num_sources} source extracts...")
        sources = generate_source_extracts(profile, extra_context, num_sources=num_sources)

        print(f"  Generating summary...")
        summary = generate_summary(profile, sources)

        save_profile(profile, sources, summary)


if __name__ == "__main__":
    generate_profiles(100)
