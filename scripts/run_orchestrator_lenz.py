import os, sys
from pathlib import Path
from dotenv import load_dotenv

# Load the Gemini API key from the .env in my_agent
load_dotenv('my_agent/.env')
api_key = os.getenv('GOOGLE_API_KEY')
if not api_key:
    raise RuntimeError('GOOGLE_API_KEY not set')

# Ensure the project root is on sys.path so we can import my_agent
sys.path.append(str(Path(__file__).resolve().parents[1]))

from my_agent.agent import root_agent

prompt = "Find recent papers on Lenz's law, summarize each, critique them, and save notes and citations."

# Run the orchestrator – this will delegate to the fetcher, analyzer, critic, and citation agents
response = root_agent.run(prompt)

# Save the full response to a file for you to review
out_path = Path(__file__).with_name('lenz_response.txt')
out_path.write_text(response, encoding='utf-8')
print(f"✅ Orchestrator finished – response written to {out_path}")
