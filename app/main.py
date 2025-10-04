from fastapi import FastAPI
from app.routes import process

app = FastAPI(
    title="Medical Report Simplifier (demo)",
    version="0.1.0",
    description="OCR -> normalize -> patient-friendly summary (backend demo)"
)

app.include_router(process.router, prefix="/api", tags=["pipeline"])


@app.get("/")
def root():
    return {"status": "ready", "message": "Medical Report Simplifier API"}
