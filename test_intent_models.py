#!/usr/bin/env python3
"""
Test script to verify that intent models can be loaded and used correctly.
"""

import joblib
import json
from pathlib import Path

def test_model_loading(language="id"):
    """Test loading and using an intent model."""
    models_dir = Path("models/intent")
    model_path = models_dir / f"{language}.joblib"
    metadata_path = models_dir / f"{language}_metadata.json"
    
    # Check if files exist
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        return False
    
    if not metadata_path.exists():
        print(f"❌ Metadata file not found: {metadata_path}")
        return False
    
    print(f"🔍 Testing {language} intent model...")
    
    # Load metadata
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        print(f"✅ Metadata loaded successfully")
        print(f"   - Model: {metadata['model_name']}")
        print(f"   - Language: {metadata['language']}")
        print(f"   - Accuracy: {metadata['test_evaluation'].get('accuracy', 'N/A'):.4f}")
        print(f"   - Intents: {metadata['dataset_info']['unique_intents']}")
    except Exception as e:
        print(f"❌ Error loading metadata: {e}")
        return False
    
    # Load model
    try:
        model = joblib.load(model_path)
        print(f"✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False
    
    # Test predictions
    if language == "id":
        test_texts = [
            "cari penerbangan jakarta bali besok",
            "halo selamat pagi",
            "bantuan cara pesan tiket",
            "batal pesanan saya",
            "cek status booking"
        ]
    else:  # English
        test_texts = [
            "hello",
            "can you help me?",
            "cancel my booking",
            "check status"
        ]
    
    print(f"🧪 Testing predictions:")
    try:
        for text in test_texts:
            prediction = model.predict([text.lower()])[0]
            print(f"   '{text}' → {prediction}")
        print(f"✅ Predictions successful")
    except Exception as e:
        print(f"❌ Error making predictions: {e}")
        return False
    
    return True

def main():
    """Test all available intent models."""
    print("🚀 Intent Model Loading Test")
    print("=" * 40)
    
    models_dir = Path("models/intent")
    if not models_dir.exists():
        print(f"❌ Intent models directory not found: {models_dir}")
        return 1
    
    # Find all available models
    model_files = list(models_dir.glob("*.joblib"))
    languages = []
    
    for model_file in model_files:
        # Skip timestamped backup files
        if not any(x in model_file.name for x in ['_20', '_19', '_21']):
            lang = model_file.stem
            languages.append(lang)
    
    if not languages:
        print("❌ No intent models found")
        return 1
    
    print(f"Found models for languages: {', '.join(languages)}")
    print("=" * 40)
    
    all_passed = True
    for lang in languages:
        success = test_model_loading(lang)
        if not success:
            all_passed = False
        print("-" * 40)
    
    if all_passed:
        print("✅ All tests passed!")
        return 0
    else:
        print("❌ Some tests failed!")
        return 1

if __name__ == "__main__":
    exit(main())
