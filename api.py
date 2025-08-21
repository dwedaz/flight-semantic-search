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

# Import IATA predictor library
try:
    from libs.iata_predictor import IATAPredictor
    IATA_PREDICTOR_AVAILABLE = True
except ImportError:
    print("IATA predictor library not available. Check libs/iata_predictor.py")
    IATA_PREDICTOR_AVAILABLE = False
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

# Global processors - loaded at startup
processor = None
iata_predictor = None

def load_models():
    """Load all models at startup using IntentProcessor and IATAPredictor."""
    global processor, iata_predictor
    print("Loading models...")
    
    # Load IntentProcessor
    try:
        processor = IntentProcessor(preload_models=True, device='cpu')
        print("✓ IntentProcessor loaded with all models")
    except Exception as e:
        print(f"✗ Failed to load IntentProcessor: {e}")
        processor = None
    
    # Load IATAPredictor (try Indonesian first, fallback to available models)
    try:
        iata_predictor = IATAPredictor(language='id', device='cpu')
        print("✓ IATAPredictor loaded (Indonesian model)")
    except FileNotFoundError:
        try:
            # Try Japanese model if Indonesian not available
            iata_predictor = IATAPredictor(language='ja', device='cpu')
            print("✓ IATAPredictor loaded (Japanese model)")
        except FileNotFoundError:
            try:
                # Try default model
                iata_predictor = IATAPredictor(device='cpu')
                print("✓ IATAPredictor loaded (default model)")
            except Exception as e:
                print(f"✗ Failed to load IATAPredictor: {e}")
                iata_predictor = None
    except Exception as e:
        print(f"✗ Failed to load IATAPredictor: {e}")
        iata_predictor = None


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
    iata_predictor_status = iata_predictor is not None
    
    return {
        "status": "healthy",
        "intent_processor_loaded": processor_status,
        "iata_predictor_loaded": iata_predictor_status,
        "ready": processor_status or iata_predictor_status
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

@app.get("/iata")
async def predict_iata(text: str, language: Optional[str] = None, top_k: Optional[int] = 3):
    """
    Predict IATA airport codes from text input using GET parameters.
    
    Uses the IATAPredictor library with language-specific models for optimal prediction.
    
    Args:
        text: Input text (city name, airport name, etc.)
        language: Optional language code (e.g., 'id', 'ja'). If provided, will use language-specific model.
        top_k: Number of top predictions to return (default: 3)
    
    Example:
        GET /iata?text=Jakarta
        GET /iata?text=Jakarta&language=id
        GET /iata?text=Tokyo&language=ja&top_k=5
    """
    try:
        if not text:
            raise HTTPException(status_code=400, detail="Missing 'text' parameter")
        
        if top_k is not None and (top_k < 1 or top_k > 10):
            raise HTTPException(status_code=400, detail="top_k must be between 1 and 10")
        
        # Determine which predictor to use
        predictor_to_use = None
        
        if language:
            # Try to create a language-specific predictor
            try:
                predictor_to_use = IATAPredictor(language=language, device='cpu')
            except FileNotFoundError:
                raise HTTPException(status_code=400, detail=f"Language model '{language}' not available")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to load language model '{language}': {str(e)}")
        else:
            # Use the global predictor
            if not iata_predictor:
                raise HTTPException(status_code=503, detail="IATA predictor not available")
            predictor_to_use = iata_predictor
        
        # Predict IATA codes using the selected predictor
        result = predictor_to_use.predict(text, top_k=top_k or 3)
        
        # Add model information to the result
        result['model_info'] = predictor_to_use.get_model_info()
        result['input_text'] = text
        result['language_requested'] = language
        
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
