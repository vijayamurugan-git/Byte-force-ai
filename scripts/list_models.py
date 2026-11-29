import os
from dotenv import load_dotenv
load_dotenv('my_agent/.env')
from google import genai
api_key = os.getenv('GOOGLE_API_KEY')
if not api_key:
    raise RuntimeError('GOOGLE_API_KEY not found')
client = genai.Client(api_key=api_key)
models = [m.name for m in client.models.list()]
print('Models count:', len(models))
for m in models:
    print(m)
