# RAG learning

A small program that answers questions about your own documents. It runs entirely on your computer, using plain Python and two local AI models. I built it to learn how RAG works without a framework hiding the details.

## What is RAG?

An AI model only knows what it was trained on. Ask it for your cafe's alarm code and it will either say it doesn't know or make something up.

RAG stands for **retrieval augmented generation**. It fixes this in three steps:

1. **Retrieval:** search your documents for the parts related to the question.
2. **Augmented:** add those parts to the prompt.
3. **Generation:** the model reads the prompt and writes an answer.

The model doesn't learn anything new. It's like an open-book exam: you hand it the right page just before it answers.

## How this project works

```text
When the program starts:
  handbook.md  ->  split into chunks  ->  turn each chunk into numbers

Each time you ask a question:
  question  ->  turn into numbers  ->  find the closest chunks
            ->  put chunks + question in a prompt  ->  chat model  ->  answer
```

It uses two models, both run by [Ollama](https://ollama.com):

| Model | Job |
|---|---|
| `nomic-embed-text` | Turns text into numbers so meanings can be compared |
| `qwen3:4b-instruct` | Reads the prompt and writes the answer |

| File | Purpose |
|---|---|
| `rag.py` | The whole program |
| `docs/handbook.md` | The document it answers questions about |
| `pyproject.toml` | The Python packages it needs |

## Run it

You need [Ollama](https://ollama.com/download) and [uv](https://docs.astral.sh/uv/). Download the models once (about 2.8 GB):

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

Then, from this folder:

```bash
uv run rag.py
```

Type a question and press Enter. Press Ctrl+C to quit. The first answer is slow because the model has to load.

## Examples

These use the sample handbook. The model's exact wording will vary.

| Question | Expected answer | What it shows |
|---|---|---|
| What's the alarm code? | 4821 | It can use facts it was never trained on |
| Can I bring my puppy? | Only on the patio, not inside | Search works by meaning: the handbook says "dogs", not "puppy" |
| When do you open on Sunday? | 8am | The model connects "Sunday" with "weekends" |
| What's the wifi password? | I don't know | It should admit when the answer isn't there |

Before each answer, the program prints the chunks it found and their scores.

## The code, piece by piece

Together, these blocks are the whole of `rag.py`.

### 1. Split the document into chunks

```python
from pathlib import Path
import numpy as np
import requests

OLLAMA = "http://localhost:11434"

text = Path("docs/handbook.md").read_text()
chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
print(len(chunks), "chunks")
```

- `OLLAMA` is the address of the Ollama server running on your own computer.
- `split("\n\n")` cuts the text at every blank line, so each paragraph becomes one chunk.
- `strip()` removes extra spaces, and `if p.strip()` skips empty chunks.

Why split at all? A whole document is about many things, so it matches every question a little. A single paragraph can match one question well.

### 2. Turn text into numbers

```python
def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed",
                      json={"model": "nomic-embed-text", "input": texts})
    r.raise_for_status()
    return np.array(r.json()["embeddings"])

vectors = embed(["search_document: " + c for c in chunks])
print(vectors.shape)
```

- `embed` sends a list of texts to the embedding model and gets back 768 numbers for each. A list of numbers like this is called a **vector**, or an **embedding**.
- Texts with similar meanings get similar vectors.
- `raise_for_status()` stops with an error if the request failed.
- `search_document: ` is a label that tells this model the text is a document. Questions get `search_query: ` instead.
- `vectors.shape` prints `(5, 768)`: five chunks, 768 numbers each.

### 3. Find the closest chunks

```python
def retrieve(question, k=2):
    q = embed(["search_query: " + question])[0]
    lengths = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q)
    scores = vectors @ q / lengths
    best = np.argsort(scores)[::-1][:k]
    for i in best:
        print(f"  {scores[i]:.2f}  {chunks[i]}")
    return [chunks[i] for i in best]

retrieve("Can I bring my puppy?")
```

This is the retrieval step. Think of each vector as an arrow: the more two arrows point the same way, the closer their meanings. That measure is called **cosine similarity**.

- `q` is the question as a vector. It has to come from the same model as the chunks, or the numbers can't be compared.
- `vectors @ q` compares the question with every chunk at once.
- Dividing by `lengths` cancels out how long the arrows are, so only direction counts. A score near 1 means very similar, and near 0 means unrelated.
- `np.argsort(scores)` lists chunk positions from lowest to highest score, `[::-1]` reverses that, and `[:k]` keeps the top `k`.
- The last line is a quick test that runs at startup. You can delete it.

### 4. Ask the chat model

```python
def ask(question):
    context = "\n\n".join(retrieve(question))
    prompt = f"""Answer using only the context below.
If the answer is not there, say "I don't know".

Context:
{context}

Question: {question}"""
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": "qwen3:4b-instruct",
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    })
    r.raise_for_status()
    return r.json()["message"]["content"]
```

- `context` joins the retrieved chunks into one piece of text.
- `prompt` has three parts: the rules, the context and the question.
- The "I don't know" rule makes the model less likely to invent an answer.
- `"stream": False` returns the answer all at once instead of word by word.

### 5. Keep asking questions

```python
while True:
    print(ask(input("\nAsk: ")))
```

This waits for a question, prints the answer, and repeats until you press Ctrl+C.

## When an answer is wrong

Look at the chunks printed above the answer.

- **The right chunk is missing:** the search is the problem. Raise `k` or split the document differently.
- **The right chunk is there:** the prompt or the chat model is the problem. Tighten the rules or try a stronger model.

## Things to try

- Set `k=1`, then `k=5`, and compare the answers.
- Remove the "I don't know" rule and ask for the wifi password.
- Replace the handbook with your own notes. Don't commit private documents to git.

## What bigger systems add

- **A vector database**, so documents aren't processed again on every run.
- **Smarter chunking**, such as overlapping chunks and keeping tables whole.
- **Reranking**, where a second model re-scores the search results.
- **Evals**, a fixed set of test questions that shows whether a change helped.

## Credit

Based on Tech With Tim's video [How to Build RAG From Scratch in 50 Lines of Python](https://www.youtube.com/watch?v=f9uAG3AQGWM).
