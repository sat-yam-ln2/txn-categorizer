"""
FastAPI main application.
"""

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Transaction Categorizer API",
    description="API for categorizing and searching financial transactions",
    version="0.1.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import and include routers
from .routes import categorize, search, health

app.include_router(health.router, tags=["Health"])
app.include_router(categorize.router, prefix="/categorize", tags=["Categorization"])
app.include_router(search.router, prefix="/search", tags=["Search"])

@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "Welcome to Transaction Categorizer API"}