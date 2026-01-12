import os
import requests
from dotenv import load_dotenv
from linkup import LinkupClient

load_dotenv()

OLLAMA_URL = "http://localhost:11434/api/generate"

# ==============================
# FAST OLLAMA CLIENT (STREAMING)
# ==============================

def ollama_generate(prompt: str):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "phi3",
            "prompt": prompt,
            "stream": True   # enable streaming
        },
        stream=True,
        timeout=600
    )

    full_text = ""

    for line in response.iter_lines():
        if line:
            data = line.decode("utf-8")
            if '"response":"' in data:
                token = data.split('"response":"')[1].split('"')[0]
                full_text += token

    return full_text


# ==============================
# LINKUP SEARCH (FAST MODE)
# ==============================

def linkup_search(query: str) -> str:
    api_key = os.getenv("LINKUP_API_KEY")
    if not api_key:
        return "ERROR: LINKUP_API_KEY missing"

    client = LinkupClient(api_key=api_key)

    # Use STANDARD depth (much faster)
    result = client.search(
        query=query,
        depth="standard",
        output_type="searchResults"
    )

    return str(result)[:1500]   # hard limit for speed


# ==============================
# FAST AGENT PIPELINE
# ==============================

def run_research(query: str):

    # Step 1 — Fast web search
    web_data = linkup_search(query)

    # Step 2 — Fast analysis
    analysis_prompt = f"""
Summarize the most important facts in 5 bullet points.

{web_data}
"""

    analysis = ollama_generate(analysis_prompt)

    # Step 3 — Fast report
    report_prompt = f"""
Write a short professional summary (max 150 words) with sources.

{analysis}
"""

    report = ollama_generate(report_prompt)

    return report
