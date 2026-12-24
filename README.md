# Labour Law RAG Agent (India)

Answers questions on wages, working hours, provident fund, gratuity and maternity benefit under
India's Labour Codes. RAG fits because entitlements depend on exact thresholds and eligibility
conditions.

Adapted from [NisargKadam/rag-fitness-agent](https://github.com/NisargKadam/rag-fitness-agent) (MIT).

**Information only, not legal advice.** The documents in `data/docs/` are curated summaries
(checked December 2026), not the official text. See `data/docs/SOURCES.txt`.

## Run
Use a new virtual environment with Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate          # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env              # add your OPENAI_API_KEY
python -m app.ingest              # build the index
python -m app.main                # or: streamlit run streamlit_app.py
```

## Test and evaluate
```bash
python -m pytest -q
python evaluate.py lexical        # no API key or downloads
python evaluate.py embeddings     # downloads two embedding models
python evaluate.py answers        # needs the API key
```

## Add documents
Put `.pdf`, `.md` or `.txt` files (for example official Gazette PDFs) in `data/docs/`, then run
`python -m app.ingest` again.
