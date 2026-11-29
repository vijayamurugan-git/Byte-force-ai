import os, sys
from dotenv import load_dotenv
load_dotenv('my_agent/.env')
from my_agent.agent import root_agent

prompt = "Find recent papers on Lenz's law, summarize each, critique them, and save notes and citations."

# Run the orchestrator agent directly
response = root_agent.run(prompt)
print('=== ORCHESTRATOR RESPONSE START ===')
print(response)
print('=== ORCHESTRATOR RESPONSE END ===')
