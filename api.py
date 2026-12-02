
import pandas as pd
import joblib
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(
    title="Medium Article Recommendation API",
    description="Find similar Medium articles based on text or keywords.",
    version="1.0"
)

# Load trained model and article data
vectorizer = joblib.load("tfidf_vectorizer.pkl")
article_vectors = load_npz("article_vectors.npz")
articles = pd.read_csv("article_metadata.csv")

articles["Claps"] = pd.to_numeric(
    articles["Claps"], errors="coerce"
).fillna(0)


class SearchRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "Article Recommendation API is running!"}


@app.post("/recommend")
def recommend_articles(request: SearchRequest):

    query = request.text.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Please enter text or keywords."
        )

    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(
        query_vector, article_vectors
    ).flatten()

    relevant_indices = np.where(similarities > 0)[0]

    if len(relevant_indices) == 0:
        return {
            "query": query,
            "total_recommendations": 0,
            "recommendations": []
        }

    # Rank matching articles by claps, then similarity
    ranked_indices = sorted(
        relevant_indices,
        key=lambda i: (
            articles.iloc[i]["Claps"],
            similarities[i]
        ),
        reverse=True
    )

    results = []

    for index in ranked_indices[:10]:
        results.append({
            "title": articles.iloc[index]["Title"],
            "url": articles.iloc[index]["URL"],
            "claps": int(articles.iloc[index]["Claps"]),
            "similarity": round(float(similarities[index]), 3)
        })

    return {
        "query": query,
        "total_recommendations": len(results),
        "recommendations": results
    }
