import os, sys
from pathlib import Path
from dotenv import load_dotenv

# Load API key
load_dotenv('my_agent/.env')
api_key = os.getenv('GOOGLE_API_KEY')
if not api_key:
    raise RuntimeError('GOOGLE_API_KEY not set')

# Ensure project root is importable
sys.path.append(str(Path(__file__).resolve().parents[1]))

from google import genai
from my_agent.tools import search_arxiv_papers, save_paper_note_and_citation, log_academic_deadline

client = genai.Client(api_key=api_key)

TOPIC = "Lenz's law"
MAX_RESULTS = 2

papers = search_arxiv_papers(TOPIC, max_results=MAX_RESULTS)

def analyze_and_critique(paper):
    # Build prompt for analysis (same as earlier in app)
    analysis_prompt = f"""
You are an expert academic research assistant. Analyze this research paper:

Title: {paper['title']}
Authors: {', '.join(paper['authors'])}
Published: {paper['published']}
Abstract: {paper['abstract']}

Perform these 2 tasks:
1. Write a structured Markdown note with Summary, Key Contributions, Methodology, Potential Applications.
2. Provide a short critic (1‑2 sentences) scoring novelty (1‑10) and noting a weakness.

Reply with the following separators exactly:
===NOTE===\n<Markdown note>\n===CRITIC===\n<critic text>\n===END===
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=analysis_prompt,
    )
    text = response.text or ''
    # Parse sections
    note, critic = '', ''
    if '===NOTE===' in text and '===CRITIC===' in text:
        note_part = text.split('===NOTE===')[1].split('===CRITIC===')[0].strip()
        critic_part = text.split('===CRITIC===')[1].split('===END===')[0].strip()
        note, critic = note_part, critic_part
    return note, critic

for p in papers:
    # Fetch abstract field (our tools use 'abstract' but search_arxiv returns 'abstract' key?)
    # Ensure abstract key exists
    if 'abstract' not in p:
        p['abstract'] = ''
    note, critic = analyze_and_critique(p)
    # Combine note and critic into final markdown
    full_md = f"{note}\n\n---\n\n**Critic:** {critic}\n"
    # Simple BibTeX entry (placeholder)
    bibtex = f"@article{{{p['bib_key']},\n  title={{ {p['title']} }},\n  author={{ {' and '.join(p['authors'])} }},\n  year={{ {p['published'][:4]} }},\n  url={{ {p['pdf_url']} }}\n}}"
    # Save note and citation
    save_msg = save_paper_note_and_citation(
        title=p['title'],
        authors=', '.join(p['authors']),
        published_date=p['published'],
        pdf_url=p['pdf_url'],
        bib_key=p['bib_key'],
        markdown_notes=full_md,
        bibtex_entry=bibtex,
    )
    print(save_msg)
    # Log any deadlines if found in abstract (simple heuristic)
    if 'deadline' in p['abstract'].lower():
        log_academic_deadline(p['title'], 'Found deadline mention in abstract')

print('✅ Pipeline completed for Lenz\'s law')
