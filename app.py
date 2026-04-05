from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import torch
import time
from typing import List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RuBERT Mini Frida Embedding Service")

class EmbedRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text for embedding")

class EmbedResponse(BaseModel):
    embedding: List[float]
    embedding_dim: int
    inference_time_ms: float

model = None
MODEL_NAME = "sergeyzh/rubert-mini-frida"

def load_model():
    """Функция для загрузки модели. Вызывается при старте сервера."""
    global model
    logger.info(f"Loading model {MODEL_NAME}...")
    start_time = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    model = SentenceTransformer(MODEL_NAME, device=device)
    load_time = time.time() - start_time
    logger.info(f"Model loaded in {load_time:.2f} seconds")

@app.get("/health", status_code=200)
async def health_check():
    """Проверка работоспособности сервиса."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(model.device)
    }

@app.post("/embed", response_model=EmbedResponse)
async def get_embedding(request: EmbedRequest):
    """Принимает текст, возвращает embedding."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    
    try:
        inference_start = time.time()
        embedding = model.encode(request.text).tolist()
        inference_time = (time.time() - inference_start) * 1000
        return EmbedResponse(
            embedding=embedding,
            embedding_dim=len(embedding),
            inference_time_ms=round(inference_time, 2)
        )
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.on_event("startup")
async def startup_event():
    """Загружает модель при старте сервера (один раз)."""
    load_model()