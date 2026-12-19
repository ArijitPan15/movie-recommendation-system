# Movie recommendation system

A FastAPI recommendation backend and Streamlit frontend. Local TF-IDF vectors identify similar titles, while TMDB supplies movie metadata, posters, search and genre-based recommendations.

## Local setup

1. Create and activate a Python 3.11 or 3.12 virtual environment.
2. Install the dependencies: `python -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and supply your own TMDB API key. Do not commit the key.
4. Start FastAPI: `python -m uvicorn main:app --reload`.
5. In a second terminal, point Streamlit to the local API:

   **PowerShell:** `$env:MOVIE_API_BASE_URL="http://127.0.0.1:8000"`

   **Bash:** `export MOVIE_API_BASE_URL=http://127.0.0.1:8000`

6. Run `python -m streamlit run app.py`.

Open the backend documentation at http://127.0.0.1:8000/docs.

## Main API routes

- `GET /health` — backend status
- `GET /home` — TMDB home feed
- `GET /tmdb/search?query=batman` — movie search
- `GET /movie/id/{tmdb_id}` — movie details
- `GET /recommend/tfidf?title=Batman` — local TF-IDF recommendations
- `GET /recommend/genre?tmdb_id=123` — genre recommendations
- `GET /movie/search?query=Batman` — combined result

A missing TMDB configuration returns HTTP 503 for TMDB-backed routes; upstream errors return a generic HTTP 502. A local title missing from the TF-IDF index returns HTTP 404.

## Test

```bash
python -m unittest -v test_recommender.py
```

Offline tests use small synthetic vectors and mock TMDB network responses. They do not measure recommendation quality or require the production artifacts or an API key. Only load trusted serialized model artifacts.
