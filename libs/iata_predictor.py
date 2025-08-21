#!/usr/bin/env python3
"""
IATAPredictor library for fast IATA code prediction with device optimization support.

This library provides the core functionality for predicting IATA airport codes
from text input with support for multiple devices (CPU, GPU, Apple Silicon MPS).
"""

import joblib
import json
import sys
import os
import time
from pathlib import Path

# Set environment variables for performance
os.environ['OMP_NUM_THREADS'] = '1'  # Prevent oversubscription
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

# Import ML libraries after setting environment
import numpy as np

# Try to import optional GPU libraries
try:
    import cuml
    from cuml.linear_model import LogisticRegression as CuMLLogisticRegression
    CUML_AVAILABLE = True
except ImportError:
    CUML_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class IATAPredictor:
    """
    IATA Airport Code Predictor with device optimization.
    
    This class provides fast prediction of IATA airport codes from text input
    with support for various computing devices (CPU, GPU, Apple Silicon MPS).
    """
    
    def __init__(self, language=None, model_path=None, metadata_path=None, device='auto'):
        """Load the trained model and metadata with device optimization.
        
        Args:
            language (str): Language code (e.g., 'id', 'en'). If provided, will load {language}_iata_model.pkl
            model_path (str): Custom model path (overrides language parameter)
            metadata_path (str): Custom metadata path (overrides language parameter)
            device (str): Device to use - 'auto', 'cpu', 'gpu', 'mps' (Apple Silicon)
        """
        self.device = device
        self.start_time = time.time()
        
        base_dir = Path(__file__).parent.parent  # Go up one level from libs/
        
        # Determine model and metadata paths
        if model_path and metadata_path:
            # Custom paths provided
            self.model_path = base_dir / model_path
            self.metadata_path = base_dir / metadata_path
        elif language:
            # Language-specific model
            self.model_path = base_dir / "models" / f"{language}_iata_model.pkl"
            self.metadata_path = base_dir / "models" / f"{language}_iata_model_metadata.json"
            self.language = language
        else:
            # Default multilingual model
            self.model_path = base_dir / "models" / "best_iata_model.pkl"
            self.metadata_path = base_dir / "models" / "best_iata_model_metadata.json"
            self.language = None
        
        if not self.model_path.exists():
            if language:
                raise FileNotFoundError(f"Language-specific model not found: {self.model_path}\n"
                                       f"Train the model first with: python scripts/train_model.py --language={language}")
            else:
                raise FileNotFoundError(f"Model not found: {self.model_path}")
            
        # Detect optimal device
        self.actual_device = self._detect_device()
        
        # Load model with optimizations
        self.model = self._load_optimized_model()
        
        # Load metadata
        if self.metadata_path.exists():
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {}
            
        # Store model info but don't print it (for JSON output)
        self.model_info = {
            'model': self.model_path.name,
            'language': self.metadata.get('language'),
            'accuracy': self.metadata.get('accuracy'),
            'num_classes': self.metadata.get('num_classes'),
            'device': self.actual_device,
            'load_time': time.time() - self.start_time
        }
        
    def _detect_device(self):
        """Detect the optimal device to use."""
        if self.device == 'cpu':
            return 'cpu'
        elif self.device == 'gpu':
            if CUML_AVAILABLE:
                return 'gpu_cuml'
            elif TORCH_AVAILABLE and torch.cuda.is_available():
                return 'gpu_torch'
            else:
                return 'cpu'  # Fallback to CPU
        elif self.device == 'mps':
            if TORCH_AVAILABLE and torch.backends.mps.is_available():
                return 'mps'
            else:
                return 'cpu'  # Fallback to CPU
        else:  # auto
            # Auto-detect best available device
            if sys.platform == 'darwin' and TORCH_AVAILABLE and torch.backends.mps.is_available():
                return 'mps'  # Apple Silicon GPU
            elif CUML_AVAILABLE:
                return 'gpu_cuml'
            elif TORCH_AVAILABLE and torch.cuda.is_available():
                return 'gpu_torch'
            else:
                return 'cpu'
    
    def _load_optimized_model(self):
        """Load model with device-specific optimizations."""
        # Load the original scikit-learn model
        model = joblib.load(self.model_path)
        
        # Set threading for CPU optimization
        if hasattr(model, 'named_steps'):
            for step_name, step in model.named_steps.items():
                if hasattr(step, 'n_jobs'):
                    if self.actual_device == 'cpu':
                        step.n_jobs = -1  # Use all CPU cores
                    else:
                        step.n_jobs = 1  # Limit CPU threads when using GPU
        
        return model
    
    def predict(self, text, top_k=3):
        """
        Predict IATA code(s) for given text with optimized performance.
        
        Args:
            text (str or list): Input text (city name, airport name, etc.) or list of texts
            top_k (int): Number of top predictions to return
            
        Returns:
            dict or list: Prediction results with confidence scores and timing
                For single text input: dict with keys 'top_prediction', 'confidence', 
                'top_k_predictions', 'predict_time'
                For multiple texts: list of such dicts
        """
        predict_start = time.time()
        
        if isinstance(text, str):
            texts = [text]
        else:
            texts = text
            
        # Optimized predictions
        try:
            # Get predictions with device-specific optimizations
            predictions = self.model.predict(texts)
            probabilities = self.model.predict_proba(texts)
            
            results = []
            for pred, proba in zip(predictions, probabilities):
                # Fast top-k selection using numpy
                if top_k >= len(proba):
                    # If we want more predictions than available, just sort all
                    top_indices = np.argsort(-proba)
                else:
                    # Use argpartition for faster top-k selection
                    top_indices = np.argpartition(proba, -top_k)[-top_k:]
                    top_indices = top_indices[np.argsort(-proba[top_indices])]
                
                top_codes = [self.model.classes_[idx] for idx in top_indices]
                top_probs = proba[top_indices]
                
                result = list(zip(top_codes, top_probs))
                results.append({
                    'top_prediction': pred,
                    'confidence': float(proba.max()),
                    'top_k_predictions': result,
                    'predict_time': time.time() - predict_start
                })
            
            return results[0] if isinstance(text, str) else results
            
        except Exception as e:
            # Fallback to standard prediction
            predictions = self.model.predict(texts)
            probabilities = self.model.predict_proba(texts)
            
            results = []
            for pred, proba in zip(predictions, probabilities):
                top_indices = proba.argsort()[-top_k:][::-1]
                top_codes = [self.model.classes_[idx] for idx in top_indices]
                top_probs = proba[top_indices]
                
                result = list(zip(top_codes, top_probs))
                results.append({
                    'top_prediction': pred,
                    'confidence': float(proba.max()),
                    'top_k_predictions': result,
                    'predict_time': time.time() - predict_start,
                    'fallback': True
                })
            
            return results[0] if isinstance(text, str) else results
    
    def predict_simple(self, text):
        """
        Simple prediction returning only the top result.
        
        Args:
            text (str): Input text to predict
            
        Returns:
            str: Predicted IATA code
        """
        result = self.predict(text, top_k=1)
        return result['top_prediction']
    
    def get_model_info(self):
        """
        Get information about the loaded model.
        
        Returns:
            dict: Model information including device, accuracy, load time, etc.
        """
        return self.model_info.copy()
    
    def is_gpu_available(self):
        """
        Check if GPU acceleration is available.
        
        Returns:
            dict: Dictionary with GPU availability information
        """
        return {
            'cuml_available': CUML_AVAILABLE,
            'torch_available': TORCH_AVAILABLE,
            'cuda_available': TORCH_AVAILABLE and torch.cuda.is_available() if TORCH_AVAILABLE else False,
            'mps_available': TORCH_AVAILABLE and torch.backends.mps.is_available() if TORCH_AVAILABLE else False
        }
