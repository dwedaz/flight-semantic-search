#!/usr/bin/env python3
"""
Intent Classification Prediction Script

This script loads trained intent models from models/intent/{lang}.joblib
and performs intent prediction on input text.

Usage:
  python intent2.py --language=id "Cari tiket Jakarta Bali besok 2 orang"
  python intent2.py --language=en "Hello, I need help"
  python intent2.py -l id "Bantuan cara pesan tiket"
"""

import argparse
import json
import joblib
import sys
import re
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
from datetime import datetime, timedelta

# Add current directory to Python path to import config
sys.path.append(str(Path(__file__).parent))
from config import *


class EntityExtractor:
    """Simple rule-based entity extraction for flight booking domains."""
    
    def __init__(self, language: str = "id"):
        self.language = language
        
        if language == "id":
            self.patterns = {
                # Cities/Airports - Indonesian cities with better origin/destination logic
                "origin": [
                    r'\b(dari|from)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',
                    r'\b(cari\s+tiket|tiket)\s+([A-Za-z]+)\s+([A-Za-z]+)',  # "cari tiket Jakarta Bali" - first city is origin
                ],
                "destination": [
                    r'\b(ke|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',
                    r'\b(cari\s+tiket|tiket)\s+([A-Za-z]+)\s+([A-Za-z]+)',  # "cari tiket Jakarta Bali" - second city is destination
                ],
                # Dates
                "departure_date": [
                    r'\b(tanggal|tgl|date)\s+(\d{1,2}[-/]\d{1,2}[-/]\d{4})',
                    r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b',
                    r'\b(besok|tomorrow|lusa|hari\s+ini|today|minggu\s+depan|next\s+week|bulan\s+depan|next\s+month)\b',
                    r'\b(\d{1,2}\s+(januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember)\s+\d{4})\b',
                ],
                # Passenger counts
                "adult": [
                    r'\b(\d+)\s+(dewasa|adult|orang(?!\s+anak))\b',
                    r'\b(\d+)\s+orang(?!\s+(anak|bayi))\b',
                ],
                "child": [
                    r'\b(\d+)\s+(anak|child|children|anak-anak)\b',
                ],
                "infant": [
                    r'\b(\d+)\s+(bayi|infant|baby)\b',
                ],
                # Flight class
                "class": [
                    r'\b(kelas|class)\s+(economy|business|first|premium\s+economy)\b',
                    r'\b(economy|business|first|premium\s+economy)\b',
                ],
            }
        else:  # English
            self.patterns = {
                "origin": [
                    r'\b(from)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',
                    r'\b(jakarta|singapore|bangkok|tokyo|seoul|hong\s+kong|dubai|sydney|london|new\s+york)\b',
                ],
                "destination": [
                    r'\b(to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',
                    r'\b(jakarta|singapore|bangkok|tokyo|seoul|hong\s+kong|dubai|sydney|london|new\s+york|bali|kuala\s+lumpur)\b',
                ],
                "departure_date": [
                    r'\b(on|date)\s+(\d{1,2}[-/]\d{1,2}[-/]\d{4})',
                    r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b',
                    r'\b(tomorrow|today|next\s+week|next\s+month)\b',
                ],
                "adult": [
                    r'\b(\d+)\s+(adults?|passengers?)\b',
                    r'\b(\d+)\s+people\b',
                ],
                "child": [
                    r'\b(\d+)\s+(children|kids?)\b',
                ],
                "infant": [
                    r'\b(\d+)\s+(infants?|babies?)\b',
                ],
                "class": [
                    r'\b(class|cabin)\s+(economy|business|first|premium\s+economy)\b',
                    r'\b(economy|business|first|premium\s+economy)\s+(class|cabin)\b',
                    r'\b(economy|business|first|premium\s+economy)\b',
                ],
            }
    
    def extract_entities(self, text: str) -> Dict[str, Any]:
        """Extract entities from text using pattern matching."""
        entities = {}
        text_lower = text.lower()
        
        # Special handling for Indonesian route patterns
        if self.language == "id":
            # Try multiple patterns for origin-destination extraction
            route_patterns = [
                # Pattern 1: "cari tiket Jakarta Bali"
                r'\b(cari\s+tiket|tiket)\s+([a-zA-Z]+)\s+([a-zA-Z]+)',
                # Pattern 2: Direct "Jakarta Bali" at start of sentence
                r'^\s*([a-zA-Z]+)\s+([a-zA-Z]+)\s+(?:besok|tomorrow|\d|tanggal)',
                # Pattern 3: "Jakarta Bali" followed by time/date indicators
                r'\b([a-zA-Z]+)\s+([a-zA-Z]+)\s+(?:besok|tomorrow|lusa|hari|tanggal|\d+\s+\w+|minggu|bulan)'
            ]
            
            for pattern in route_patterns:
                route_match = re.search(pattern, text_lower, re.IGNORECASE)
                if route_match:
                    if len(route_match.groups()) >= 3:  # "cari tiket Jakarta Bali" pattern
                        origin = route_match.group(2).title()
                        destination = route_match.group(3).title()
                    else:  # Direct "Jakarta Bali" patterns
                        origin = route_match.group(1).title()
                        destination = route_match.group(2).title()
                    
                    # Validate that both are known cities
                    known_cities = ['jakarta', 'surabaya', 'bandung', 'medan', 'bali', 'yogyakarta', 
                                  'semarang', 'makassar', 'pontianak', 'palembang', 'denpasar',
                                  'singapore', 'kuala lumpur', 'bangkok', 'tokyo', 'seoul', 
                                  'hong kong', 'dubai', 'sydney', 'london']
                    
                    if (origin.lower() in known_cities and destination.lower() in known_cities 
                        and origin.lower() != destination.lower()):
                        entities["origin"] = origin
                        entities["destination"] = destination
                        break  # Stop after finding first valid match
        
        # Process other entity types (non-location)
        for entity_type, patterns in self.patterns.items():
            if entity_type in ["origin", "destination"] and self.language == "id" and "origin" in entities:
                # Skip location patterns if we already found route via special handling
                continue
                
            for pattern in patterns:
                matches = re.finditer(pattern, text_lower, re.IGNORECASE)
                for match in matches:
                    if entity_type in ["origin", "destination"]:
                        # For locations, extract the location part
                        if match.groups():
                            if len(match.groups()) >= 2:
                                location = match.group(2).title()
                            else:
                                location = match.group(1).title()
                            entities[entity_type] = location
                        else:
                            entities[entity_type] = match.group().title()
                    elif entity_type in ["adult", "child", "infant"]:
                        # For passenger counts, extract the number
                        if match.groups():
                            try:
                                count = int(match.group(1))
                                entities[entity_type] = count
                            except ValueError:
                                pass
                    elif entity_type == "departure_date":
                        # For dates, extract the date part
                        if match.groups():
                            if len(match.groups()) >= 2:
                                date_str = match.group(2)
                            else:
                                date_str = match.group(1)
                        else:
                            date_str = match.group()
                        entities[entity_type] = date_str
                    elif entity_type == "class":
                        # For flight class
                        if match.groups():
                            if len(match.groups()) >= 2:
                                class_name = match.group(2)
                            else:
                                class_name = match.group(1)
                        else:
                            class_name = match.group()
                        entities[entity_type] = class_name.lower()
        
        # Post-process entities
        self._normalize_entities(entities)
        
        return entities
    
    def _normalize_entities(self, entities: Dict[str, Any]):
        """Normalize extracted entities."""
        # Normalize city names to common IATA codes/names
        city_mapping = {
            "jakarta": "Jakarta",
            "surabaya": "Surabaya", 
            "bandung": "Bandung",
            "medan": "Medan",
            "bali": "Bali",
            "denpasar": "Bali",
            "yogyakarta": "Yogyakarta",
            "singapore": "Singapore",
            "bangkok": "Bangkok",
            "tokyo": "Tokyo",
            "seoul": "Seoul",
            "hong kong": "Hong Kong",
            "kuala lumpur": "Kuala Lumpur",
            "dubai": "Dubai",
            "sydney": "Sydney",
            "london": "London",
        }
        
        for field in ["origin", "destination"]:
            if field in entities:
                city_lower = entities[field].lower()
                if city_lower in city_mapping:
                    entities[field] = city_mapping[city_lower]
        
        # Set defaults for missing passenger counts
        if "adult" not in entities and any(key in entities for key in ["child", "infant"]):
            entities["adult"] = 1  # Default to 1 adult if children/infants specified
        
        # Normalize class names
        if "class" in entities:
            class_mapping = {
                "economy": "economy",
                "business": "business", 
                "first": "first",
                "premium economy": "premium_economy"
            }
            class_lower = entities["class"].lower()
            if class_lower in class_mapping:
                entities["class"] = class_mapping[class_lower]


class IntentPredictor:
    def __init__(self, language: str = "id"):
        """Initialize the Intent Predictor."""
        self.language = language
        self.model = None
        self.metadata = None
        self.models_dir = BASE_DIR / "models" / "intent"
        self.entity_extractor = EntityExtractor(language)
        
        self.load_model()
        
    def load_model(self) -> bool:
        """Load the intent model and metadata for the specified language."""
        model_path = self.models_dir / f"{self.language}.joblib"
        metadata_path = self.models_dir / f"{self.language}_metadata.json"
        
        # Check if model file exists
        if not model_path.exists():
            print(f"❌ Error: Model file not found: {model_path}")
            print(f"Available models:")
            self._list_available_models()
            return False
            
        # Load the model
        try:
            self.model = joblib.load(model_path)
            print(f"✅ Loaded intent model: {model_path}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
            
        # Load metadata if available
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
                print(f"✅ Loaded model metadata: {metadata_path}")
                print(f"   - Model type: {self.metadata.get('model_name', 'Unknown')}")
                print(f"   - Training accuracy: {self.metadata.get('test_evaluation', {}).get('accuracy', 'N/A'):.4f}" 
                      if isinstance(self.metadata.get('test_evaluation', {}).get('accuracy'), (int, float)) else 
                      f"   - Training accuracy: {self.metadata.get('test_evaluation', {}).get('accuracy', 'N/A')}")
                print(f"   - Supported intents: {self.metadata.get('dataset_info', {}).get('unique_intents', 'N/A')}")
            except Exception as e:
                print(f"⚠️ Warning: Could not load metadata: {e}")
                
        return True
        
    def _list_available_models(self):
        """List all available intent models."""
        if not self.models_dir.exists():
            print(f"   Models directory not found: {self.models_dir}")
            return
            
        model_files = list(self.models_dir.glob("*.joblib"))
        if not model_files:
            print(f"   No models found in {self.models_dir}")
            return
            
        print(f"   Found models in {self.models_dir}:")
        for model_file in sorted(model_files):
            # Skip timestamped backup files
            if not any(x in model_file.name for x in ['_20', '_19', '_21']):
                lang = model_file.stem
                metadata_file = self.models_dir / f"{lang}_metadata.json"
                
                info = f"     - {lang}.joblib"
                if metadata_file.exists():
                    try:
                        with open(metadata_file, 'r', encoding='utf-8') as f:
                            meta = json.load(f)
                        model_name = meta.get('model_name', 'unknown')
                        accuracy = meta.get('test_evaluation', {}).get('accuracy', 'N/A')
                        if isinstance(accuracy, (int, float)):
                            info += f" ({model_name}, accuracy: {accuracy:.4f})"
                        else:
                            info += f" ({model_name})"
                    except:
                        pass
                print(info)
                
    def predict(self, text: str, show_confidence: bool = False) -> Dict[str, Any]:
        """
        Predict intent for the given text.
        
        Args:
            text: Input text to classify
            show_confidence: Whether to show prediction confidence scores
            
        Returns:
            Dictionary containing prediction results
        """
        if not self.model:
            return {"error": "Model not loaded"}
            
        try:
            # Normalize text (same as training)
            normalized_text = text.lower().strip()
            
            # Make prediction
            predicted_intent = self.model.predict([normalized_text])[0]
            
            # Extract entities
            entities = self.entity_extractor.extract_entities(text)
            
            result = {
                "text": text,
                "predicted_intent": predicted_intent,
                "entities": entities,
                "language": self.language,
                "success": True
            }
            
            # Get confidence scores if requested
            if show_confidence:
                try:
                    # Try different ways to get confidence scores
                    probabilities = None
                    classes = None
                    
                    # Method 1: Direct model predict_proba (works for most models)
                    if hasattr(self.model, 'predict_proba'):
                        probabilities = self.model.predict_proba([normalized_text])[0]
                        classes = self.model.classes_
                    
                    # Method 2: Pipeline with predict_proba (works for pipelines)
                    elif hasattr(self.model, 'named_steps') and hasattr(self.model.named_steps.get('classifier'), 'predict_proba'):
                        probabilities = self.model.predict_proba([normalized_text])[0]
                        classes = self.model.named_steps['classifier'].classes_
                    
                    # Method 3: Pipeline with decision_function (for SVM)
                    elif hasattr(self.model, 'named_steps') and hasattr(self.model.named_steps.get('classifier'), 'decision_function'):
                        decision_scores = self.model.decision_function([normalized_text])[0]
                        classes = self.model.named_steps['classifier'].classes_
                        
                        # Convert decision scores to probabilities using softmax
                        import numpy as np
                        exp_scores = np.exp(decision_scores - np.max(decision_scores))
                        probabilities = exp_scores / np.sum(exp_scores)
                    
                    # Method 4: Direct decision_function
                    elif hasattr(self.model, 'decision_function'):
                        decision_scores = self.model.decision_function([normalized_text])[0]
                        classes = self.model.classes_
                        
                        # Convert decision scores to probabilities using softmax
                        import numpy as np
                        exp_scores = np.exp(decision_scores - np.max(decision_scores))
                        probabilities = exp_scores / np.sum(exp_scores)
                    
                    if probabilities is not None and classes is not None:
                        # Ensure probabilities is a list/array and classes match
                        if len(probabilities) != len(classes):
                            # Handle binary classification case
                            if len(classes) == 2 and len(probabilities) == 1:
                                # Binary SVM returns single score, convert to two probabilities
                                prob_positive = 1 / (1 + np.exp(-probabilities[0]))
                                probabilities = [1 - prob_positive, prob_positive]
                        
                        # Create confidence scores for all classes
                        confidence_scores = {}
                        for i, class_name in enumerate(classes):
                            confidence_scores[class_name] = float(probabilities[i])
                        
                        # Sort by confidence
                        sorted_scores = sorted(confidence_scores.items(), key=lambda x: x[1], reverse=True)
                        
                        result["confidence_scores"] = confidence_scores
                        result["top_predictions"] = sorted_scores[:3]  # Top 3 predictions
                        result["confidence"] = float(confidence_scores.get(predicted_intent, 0.0))
                    else:
                        result["confidence_error"] = "Model does not support confidence scoring"
                    
                except Exception as e:
                    result["confidence_error"] = f"Could not get confidence scores: {e}"
                    
            return result
            
        except Exception as e:
            return {
                "text": text,
                "error": f"Prediction failed: {e}",
                "success": False
            }
            
    def predict_batch(self, texts: List[str], show_confidence: bool = False) -> List[Dict[str, Any]]:
        """Predict intents for multiple texts."""
        return [self.predict(text, show_confidence) for text in texts]
        
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if not self.model:
            return {"error": "Model not loaded"}
            
        info = {
            "language": self.language,
            "model_loaded": True,
            "model_path": str(self.models_dir / f"{self.language}.joblib")
        }
        
        # Add metadata if available
        if self.metadata:
            info.update({
                "model_type": self.metadata.get('model_name', 'Unknown'),
                "training_accuracy": self.metadata.get('test_evaluation', {}).get('accuracy', 'N/A'),
                "supported_intents": self.metadata.get('dataset_info', {}).get('unique_intents', 'N/A'),
                "training_samples": self.metadata.get('dataset_info', {}).get('total_samples', 'N/A'),
                "intent_distribution": self.metadata.get('dataset_info', {}).get('intent_distribution', {}),
                "timestamp": self.metadata.get('timestamp', 'N/A')
            })
            
        # Try to get model classes
        try:
            classes = self.model.classes_ if hasattr(self.model, 'classes_') else self.model.named_steps['classifier'].classes_
            info["available_intents"] = classes.tolist()
        except:
            info["available_intents"] = "Could not determine"
            
        return info


def main():
    """Main function to run intent prediction."""
    parser = argparse.ArgumentParser(
        description='Predict intent from text using trained models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python intent2.py --language=id "Cari tiket Jakarta Bali besok 2 orang"
  python intent2.py --language=en "Hello, I need help"
  python intent2.py -l id "Bantuan cara pesan tiket"
  python intent2.py -l id "Halo selamat pagi" --confidence
  python intent2.py -l id --info  # Show model information
        """
    )
    
    parser.add_argument('text', nargs='?', help='Text to classify (required unless using --info)')
    parser.add_argument('--language', '-l', type=str, default='id',
                       help='Language code (default: id) - loads models/intent/{language}.joblib')
    parser.add_argument('--confidence', '-c', action='store_true',
                       help='Show confidence scores for all intent classes')
    parser.add_argument('--info', '-i', action='store_true',
                       help='Show model information and exit')
    parser.add_argument('--human', '-r', action='store_true',
                       help='Output result in human-readable format (default is JSON)')
    parser.add_argument('--batch', '-b', action='store_true',
                       help='Read multiple lines from stdin for batch processing')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.info and not args.batch and not args.text:
        parser.print_help()
        print("\n❌ Error: Text argument is required (unless using --info or --batch)")
        return 1
        
    try:
        # Initialize predictor
        predictor = IntentPredictor(language=args.language)
        
        # Show model info if requested
        if args.info:
            model_info = predictor.get_model_info()
            if args.human:
                print(f"\n📊 Model Information:")
                print(f"   Language: {model_info.get('language', 'N/A')}")
                print(f"   Model Type: {model_info.get('model_type', 'N/A')}")
                print(f"   Training Accuracy: {model_info.get('training_accuracy', 'N/A')}")
                print(f"   Training Samples: {model_info.get('training_samples', 'N/A')}")
                print(f"   Supported Intents: {model_info.get('supported_intents', 'N/A')}")
                print(f"   Available Intents: {model_info.get('available_intents', 'N/A')}")
                print(f"   Model Path: {model_info.get('model_path', 'N/A')}")
                
                if model_info.get('intent_distribution'):
                    print(f"\n   Intent Distribution in Training Data:")
                    for intent, count in sorted(model_info['intent_distribution'].items()):
                        print(f"     - {intent}: {count} samples")
            else:
                print(json.dumps(model_info, indent=2, ensure_ascii=False))
            return 0
            
        # Batch processing
        if args.batch:
            if args.human:
                print("📝 Enter texts to classify (one per line, Ctrl+C or Ctrl+D to finish):")
            results = []
            try:
                while True:
                    try:
                        line = input().strip()
                        if line:
                            result = predictor.predict(line, show_confidence=args.confidence)
                            results.append(result)
                            
                            if args.human:
                                status = "✅" if result.get('success', False) else "❌"
                                print(f"{status} '{line}' → {result.get('predicted_intent', 'Error')}")
                                if args.confidence and 'confidence' in result:
                                    print(f"   Confidence: {result['confidence']:.4f}")
                            else:
                                print(json.dumps(result, ensure_ascii=False))
                    except EOFError:
                        break
            except KeyboardInterrupt:
                pass
                
            if args.human and results:
                print(f"\n📊 Processed {len(results)} texts")
            return 0
            
        # Single prediction
        result = predictor.predict(args.text, show_confidence=args.confidence)
        
        if args.human:
            if result.get('success', False):
                print(f"\n🎯 Intent Prediction:")
                print(f"   Text: '{result['text']}'")
                print(f"   Predicted Intent: {result['predicted_intent']}")
                print(f"   Language: {result['language']}")
                
                # Display entities if any were found
                entities = result.get('entities', {})
                if entities:
                    print(f"\n   📋 Extracted Entities:")
                    for entity_type, value in entities.items():
                        entity_display = entity_type.replace('_', ' ').title()
                        print(f"     - {entity_display}: {value}")
                else:
                    print(f"\n   📋 Extracted Entities: (none)")
                
                if args.confidence:
                    if 'confidence' in result:
                        print(f"   Confidence: {result['confidence']:.4f}")
                    
                    if 'top_predictions' in result:
                        print(f"\n   Top 3 Predictions:")
                        for i, (intent, score) in enumerate(result['top_predictions'], 1):
                            print(f"     {i}. {intent}: {score:.4f}")
                            
                    if 'confidence_error' in result:
                        print(f"   ⚠️ {result['confidence_error']}")
            else:
                print(f"❌ {result.get('error', 'Unknown error')}")
                return 1
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        
        return 0
        
    except KeyboardInterrupt:
        print("\n❌ Interrupted by user")
        return 1
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
