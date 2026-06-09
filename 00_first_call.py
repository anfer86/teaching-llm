import os
from openai import OpenAI
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()

API_KEY  = os.environ["OPENROUTER_API_KEY"]
MODEL    = os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
BASE_URL = "https://openrouter.ai/api/v1"

console = Console()
client  = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# Entrada do modelo
response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": ""},
        {"role": "user", "content": ""},
    ]
)

# Saída do modelo
print(response.choices[0].message.content)