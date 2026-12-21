# Sherlock RAG

A small end-to-end retrieval-augmented generation project built with Python,
OpenAI embeddings and chat models, and Qdrant. It answers questions about five
condensed Sherlock Holmes stories in `rag/corpus/` and cites the retrieved
story sections used for each answer.

## Features

- Loads five public-domain Sherlock Holmes story summaries
- Splits each story into paragraph-aware chunks
- Generates OpenAI text embeddings
- Stores and retrieves chunks in a Qdrant collection
- Generates answers with source-section citations
- Includes predefined validation questions and custom learner questions
- Saves validation output for reference

## Project Structure

```text
sherlock-rag/
├── README.md
└── rag/
    ├── corpus/
    │   ├── 01_red_headed_league.txt
    │   ├── 02_speckled_band.txt
    │   ├── 03_blue_carbuncle.txt
    │   ├── 04_engineers_thumb.txt
    │   └── 05_scandal_in_bohemia.txt
    └── learner/
        ├── mp2_rag.py
        ├── mp2_reflection.md
        ├── mp2_validation.txt
        ├── requirements.txt
        └── data/
            ├── predefined_questions.jsonl
            └── learner_questions.jsonl
```

## Requirements

- Python 3.9 or later
- An OpenAI API key
- A reachable Qdrant instance
- An internet connection for API calls

## Setup

From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r rag\learner\requirements.txt
```

Set the following environment variables in PowerShell:

```powershell
$env:OPENAI_API_KEY = "your-openai-api-key"
$env:QDRANT_URL = "http://localhost:6333"
$env:QDRANT_API_KEY = "your-qdrant-api-key" # Optional for local Qdrant
```

The project uses:

- `text-embedding-3-small` for embeddings
- `gpt-4o-mini` for answer generation
- A Qdrant collection named `mp2_sherlock`

## Usage

Run all commands from `rag\learner`:

```powershell
cd rag\learner

# Create the collection and ingest corpus chunks
python mp2_rag.py ingest

# Run the predefined and learner validation questions
python mp2_rag.py validate

# Ask questions interactively
python mp2_rag.py ask
```

Re-run `ingest` after changing the corpus or chunking implementation. It recreates
the `mp2_sherlock` collection before adding the current chunks.

## Validation Questions

The predefined questions are stored in
`rag/learner/data/predefined_questions.jsonl`. Example validation results are
captured in `rag/learner/mp2_validation.txt`.

Custom questions can be added to
`rag/learner/data/learner_questions.jsonl` using the existing JSONL format:

```json
{"id":"question_id","question":"What is the question?","expected_source":"01_red_headed_league.txt","expected_facts":["required fact"],"guidance":"How to evaluate a strong answer"}
```

## Implementation Notes

The current pipeline:

1. Loads all `.txt` files from the corpus directory
2. Detects section headings and paragraph boundaries
3. Packs text into overlapping chunks
4. Embeds chunk text with OpenAI
5. Upserts points into Qdrant
6. Retrieves the most relevant chunks for a question
7. Sends the retrieved context to the chat model
8. Prints the answer and cited source sections

See `rag/learner/mp2_reflection.md` for implementation observations and lessons
learned from ingestion and validation.

## Repository

https://github.com/gayathrigs99/sherlock-rag
