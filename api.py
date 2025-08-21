#!/usr/bin/env python3
"""
FastAPI server for multilingual intent processing

Provides /intent endpoint using the intent_processor library with preloaded models.

Usage:
  python api.py
  curl "http://localhost:8000/intent?text=cari%20penerbangan%20jakarta%20bali%202%20orang%20besok&language=id"
"""

import sys
import json
import numpy as np
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager

# FastAPI imports
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    FASTAPI_AVAILABLE = True
except ImportError:
    print("FastAPI not available. Install with: pip install fastapi uvicorn")
    FASTAPI_AVAILABLE = False
    sys.exit(1)

# Import intent processor library
try:
    from libs.intent_processor import IntentProcessor
    INTENT_PROCESSOR_AVAILABLE = True
except ImportError:
    print("Intent processor library not available. Check libs/intent_processor.py")
    INTENT_PROCESSOR_AVAILABLE = False
    sys.exit(1)

# Custom JSON encoder to handle numpy types
class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

# Global intent processor - loaded at startup
processor = None

def load_models():
    """Load all models at startup using IntentProcessor."""
    global processor
    print("Loading intent processor with models...")
    
    try:
        # Initialize IntentProcessor with preloading enabled
        processor = IntentProcessor(preload_models=True, device='cpu')
        print("✓ IntentProcessor loaded with all models")
    except Exception as e:
        print(f"✗ Failed to load IntentProcessor: {e}")
        processor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models on startup
    load_models()
    yield
    # Cleanup on shutdown (if needed)

# Create FastAPI app with lifespan
app = FastAPI(
    title="Multilingual Intent Processing API",
    description="API for language detection, intent classification, and flight data extraction",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
async def root():
    """Health check endpoint."""
    return {"message": "Multilingual Intent Processing API", "status": "running"}

@app.get("/health")
async def health_check():
    """Detailed health check with processor status."""
    processor_status = processor is not None
    
    return {
        "status": "healthy",
        "intent_processor_loaded": processor_status,
        "ready": processor_status
    }

@app.get("/intent")
async def process_intent(text: str, language: Optional[str] = None):
    """
    Process intent from text input using GET parameters.
    
    Uses the IntentProcessor library with preloaded models for better performance.
    
    Args:
        text: Input text to process
        language: Optional language code (e.g., 'id', 'en', 'ja'). If not provided, will auto-detect.
    
    Example:
        GET /intent?text=cari%20penerbangan%20jakarta%20bali%202%20orang%20besok&language=id
    """
    try:
        if not processor:
            raise HTTPException(status_code=503, detail="Intent processor not available")
        
        if not text:
            raise HTTPException(status_code=400, detail="Missing 'text' parameter")
        
        # Process intent using the IntentProcessor
        result = processor.process_intent(text, language)
        
        # Convert result to JSON string using custom encoder that handles numpy types
        json_str = json.dumps(result, cls=NumpyJSONEncoder, indent=2, ensure_ascii=False)
        
        return JSONResponse(content=json.loads(json_str))
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
