from pathlib import Path
import numpy as np
import requests

OLLAMA = "http://localhost:11434"

text = Path("docs/handbook.md").read_text()
chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
print(len(chunks), "chunks")