#!/usr/bin/env python3
"""
Intent Processing Library

Provides multilingual intent processing capabilities including:
- Language detection
- Intent classification 
- Flight data extraction
- IATA code conversion
- Date processing

Usage:
    from libs.intent_processor import IntentProcessor
    
    processor = IntentProcessor()
    result = processor.process_intent("cari penerbangan jakarta bali 2 orang besok", language="id")
"""

import json
import re
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, Tuple

# ML imports
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    from .iata_predictor import IATAPredictor
    IATA_PREDICTOR_AVAILABLE = True
except ImportError:
    try:
        from libs.iata_predictor import IATAPredictor
        IATA_PREDICTOR_AVAILABLE = True
    except ImportError:
        IATA_PREDICTOR_AVAILABLE = False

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


class IntentProcessor:
    """
    Main intent processing class that handles language detection,
    intent classification, and data extraction.
    """
    
    def __init__(self, preload_models: bool = False, device: str = 'cpu'):
        """
        Initialize IntentProcessor.
        
        Args:
            preload_models: If True, load all models at initialization (slower startup, faster inference)
            device: Device to use for models ('cpu', 'gpu', 'mps')
        """
        self.device = -1 if device == 'cpu' else 0
        self.models = {}
        
        if preload_models:
            self.load_all_models()
    
    def load_all_models(self):
        """Load all ML models for faster inference."""
        print("Loading models...")
        
        if TRANSFORMERS_AVAILABLE:
            try:
                print("Loading language detection model...")
                self.models['language_detector'] = pipeline(
                    "text-classification",
                    model="papluca/xlm-roberta-base-language-detection",
                    device=self.device
                )
                print("✓ Language detection model loaded")
            except Exception as e:
                print(f"✗ Failed to load language detection model: {e}")
                self.models['language_detector'] = None

            try:
                print("Loading intent classification model...")
                self.models['intent_classifier'] = pipeline(
                    "zero-shot-classification",
                    model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
                    device=self.device
                )
                print("✓ Intent classification model loaded")
            except Exception as e:
                print(f"✗ Failed to load intent classification model: {e}")
                self.models['intent_classifier'] = None

            try:
                print("Loading NER model...")
                self.models['ner_pipeline'] = pipeline(
                    "ner",
                    model="dbmdz/bert-large-cased-finetuned-conll03-english",
                    aggregation_strategy="simple",
                    device=self.device
                )
                print("✓ NER model loaded")
            except Exception as e:
                print(f"✗ Failed to load NER model: {e}")
                try:
                    print("Loading fallback NER model...")
                    self.models['ner_pipeline'] = pipeline(
                        "ner",
                        model="dslim/bert-base-NER",
                        aggregation_strategy="simple",
                        device=self.device
                    )
                    print("✓ Fallback NER model loaded")
                except Exception as e2:
                    print(f"✗ Failed to load fallback NER model: {e2}")
                    self.models['ner_pipeline'] = None

        if IATA_PREDICTOR_AVAILABLE:
            try:
                print("Loading IATA predictor (Indonesian)...")
                self.models['iata_predictor'] = IATAPredictor(language='id', device='cpu')
                print("✓ IATA predictor loaded")
            except Exception as e:
                print(f"✗ Failed to load IATA predictor: {e}")
                self.models['iata_predictor'] = None

        print("All models loaded successfully!")
    
    def _load_model_if_needed(self, model_name: str):
        """Load a specific model if not already loaded."""
        if model_name in self.models and self.models[model_name] is not None:
            return
        
        if not TRANSFORMERS_AVAILABLE:
            return
        
        try:
            if model_name == 'language_detector':
                self.models['language_detector'] = pipeline(
                    "text-classification",
                    model="papluca/xlm-roberta-base-language-detection",
                    device=self.device
                )
            elif model_name == 'intent_classifier':
                self.models['intent_classifier'] = pipeline(
                    "zero-shot-classification",
                    model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
                    device=self.device
                )
            elif model_name == 'ner_pipeline':
                try:
                    self.models['ner_pipeline'] = pipeline(
                        "ner",
                        model="dbmdz/bert-large-cased-finetuned-conll03-english",
                        aggregation_strategy="simple",
                        device=self.device
                    )
                except Exception:
                    self.models['ner_pipeline'] = pipeline(
                        "ner",
                        model="dslim/bert-base-NER",
                        aggregation_strategy="simple",
                        device=self.device
                    )
            elif model_name == 'iata_predictor':
                if IATA_PREDICTOR_AVAILABLE:
                    self.models['iata_predictor'] = IATAPredictor(language='id', device='cpu')
        except Exception as e:
            print(f"Failed to load {model_name}: {e}")
            self.models[model_name] = None
    
    def detect_language(self, text: str) -> Tuple[Optional[str], Any, float]:
        """Detect language of the input text."""
        self._load_model_if_needed('language_detector')
        
        if not self.models.get('language_detector'):
            return None, "language detection model not available", 0
        
        start_time = datetime.now()
        
        try:
            result = self.models['language_detector'](text)
            prediction_time = (datetime.now() - start_time).total_seconds()
            
            if result:
                detected_lang = result[0]['label']
                confidence = result[0]['score']
                return detected_lang, confidence, prediction_time
            else:
                return None, "no detection result", prediction_time
                
        except Exception as e:
            prediction_time = (datetime.now() - start_time).total_seconds()
            return None, str(e), prediction_time
    
    def classify_intent(self, text: str) -> Tuple[Optional[str], Any, Any, float]:
        """Classify intent of the input text."""
        self._load_model_if_needed('intent_classifier')
        
        if not self.models.get('intent_classifier'):
            return None, "intent classification model not available", None, 0
        
        start_time = datetime.now()
        
        try:
            candidate_labels = [
                "looking_for_flight",
                "looking_for_hotel", 
                "looking_for_other"
            ]
            
            result = self.models['intent_classifier'](text, candidate_labels)
            prediction_time = (datetime.now() - start_time).total_seconds()
            
            if result:
                predicted_intent = result['labels'][0]  # Top prediction
                confidence = result['scores'][0]  # Confidence for top prediction
                
                all_predictions = [
                    {"intent": label, "confidence": score}
                    for label, score in zip(result['labels'], result['scores'])
                ]
                
                return predicted_intent, confidence, all_predictions, prediction_time
            else:
                return None, None, "no classification result", prediction_time
                
        except Exception as e:
            prediction_time = (datetime.now() - start_time).total_seconds()
            return None, None, str(e), prediction_time
    
    def convert_to_iata_code(self, location_text: str, language: str = 'id') -> str:
        """Convert location text to IATA code."""
        # First try hardcoded mappings for common locations
        location_mappings = {
            # Jakarta variants
            'jakarta': 'CGK',
            'jkt': 'CGK', 
            'cgk': 'CGK',
            'ジャカルタ': 'CGK',  # Japanese
            
            # Yogyakarta/Jogja variants
            'yogyakarta': 'JOG',
            'yogya': 'JOG',
            'jogja': 'JOG',
            'jog': 'JOG',
            'yyj': 'JOG',
            'ジョグジャカルタ': 'JOG',  # Japanese
            'ジョグジャ': 'JOG',  # Japanese
            
            # Other common locations
            'bali': 'DPS',
            'denpasar': 'DPS',
            'dps': 'DPS',
            'バリ': 'DPS',  # Japanese
            
            'surabaya': 'MLG',
            'sby': 'MLG',
            'スラバヤ': 'MLG',  # Japanese
            
            'medan': 'KNO',
            'mdn': 'KNO',
            'kno': 'KNO',
            'メダン': 'KNO',  # Japanese
            
            'bandung': 'BDO',
            'bdg': 'BDO',
            'バンドン': 'BDO',  # Japanese
            
            'singapore': 'SIN',
            'sin': 'SIN',
            'sgp': 'SIN',
            'シンガポール': 'SIN',  # Japanese
            
            'kuala lumpur': 'KUL',
            'kul': 'KUL',
            'クアラルンプール': 'KUL',  # Japanese
            
            'bangkok': 'BKK',
            'bkk': 'BKK',
            'バンコク': 'BKK',  # Japanese
        }
        
        # Check hardcoded mappings first
        location_lower = location_text.lower().strip()
        if location_lower in location_mappings:
            return location_mappings[location_lower]
        
        # Check exact text for Japanese
        location_exact = location_text.strip()
        if location_exact in location_mappings:
            return location_mappings[location_exact]
        
        # Fallback to IATA predictor if available
        self._load_model_if_needed('iata_predictor')
        
        if self.models.get('iata_predictor'):
            try:
                result = self.models['iata_predictor'].predict_simple(location_text)
                return result
            except Exception as e:
                pass
        
        return location_text  # Return original text if all fails
    
    def convert_relative_date_to_absolute(self, date_text: str) -> str:
        """Convert relative date expressions to yyyy-mm-dd format."""
        today = datetime.now().date()
        
        relative_dates = {
            # Indonesian
            'besok': today + timedelta(days=1),
            'hari ini': today,
            'lusa': today + timedelta(days=2),
            'kemarin': today - timedelta(days=1),
            # English
            'tomorrow': today + timedelta(days=1),
            'today': today,
            'day after tomorrow': today + timedelta(days=2),
            'yesterday': today - timedelta(days=1),
            # Japanese
            '今日': today,  # Today
            '明日': today + timedelta(days=1),  # Tomorrow
            '明後日': today + timedelta(days=2),  # Day after tomorrow
            '昨日': today - timedelta(days=1),  # Yesterday
            '今週末': today + timedelta(days=(5-today.weekday()) % 7),  # This weekend (Saturday)
        }
        
        date_lower = date_text.lower().strip()
        
        if date_lower in relative_dates:
            return relative_dates[date_lower].strftime('%Y-%m-%d')
        
        # Check exact text for Japanese (case-sensitive)
        if date_text.strip() in relative_dates:
            return relative_dates[date_text.strip()].strftime('%Y-%m-%d')
        
        # Try to parse existing date formats
        date_patterns = [
            # DD/MM/YYYY or DD-MM-YYYY
            (r'^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$', lambda m: f"{m.group(3)}-{m.group(2):0>2}-{m.group(1):0>2}"),
            # YYYY/MM/DD or YYYY-MM-DD (already correct format)
            (r'^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$', lambda m: f"{m.group(1)}-{m.group(2):0>2}-{m.group(3):0>2}"),
            # DD Month YYYY (Indonesian)
            (r'^(\d{1,2})\s+(januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember)\s+(\d{4})$', 
             lambda m: self._convert_indonesian_month_to_date(m.group(1), m.group(2), m.group(3))),
            # DD Month YYYY (English)
            (r'^(\d{1,2})\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{4})$', 
             lambda m: self._convert_english_month_to_date(m.group(1), m.group(2), m.group(3)))
        ]
        
        for pattern, converter in date_patterns:
            match = re.match(pattern, date_lower)
            if match:
                try:
                    return converter(match)
                except:
                    continue
        
        return date_text
    
    def _convert_indonesian_month_to_date(self, day: str, month_name: str, year: str) -> str:
        """Convert Indonesian month name to date."""
        month_mapping = {
            'januari': '01', 'februari': '02', 'maret': '03', 'april': '04',
            'mei': '05', 'juni': '06', 'juli': '07', 'agustus': '08',
            'september': '09', 'oktober': '10', 'november': '11', 'desember': '12'
        }
        month_num = month_mapping.get(month_name.lower(), '01')
        return f"{year}-{month_num}-{day:0>2}"
    
    def _convert_english_month_to_date(self, day: str, month_name: str, year: str) -> str:
        """Convert English month name to date."""
        month_mapping = {
            'january': '01', 'february': '02', 'march': '03', 'april': '04',
            'may': '05', 'june': '06', 'july': '07', 'august': '08',
            'september': '09', 'october': '10', 'november': '11', 'december': '12'
        }
        month_num = month_mapping.get(month_name.lower(), '01')
        return f"{year}-{month_num}-{day:0>2}"
    
    def extract_flight_data(self, text: str, detected_language: str = 'id') -> Tuple[Optional[Dict], Any, float]:
        """Extract flight-related entities from text."""
        self._load_model_if_needed('ner_pipeline')
        
        if not self.models.get('ner_pipeline'):
            return None, "NER model not available", 0
        
        start_time = datetime.now()
        
        try:
            # Extract entities
            entities = self.models['ner_pipeline'](text)
            prediction_time = (datetime.now() - start_time).total_seconds()
            
            # Initialize extraction result with structured format
            extracted_data = {
                "dptFrom": None,
                "dptTo": None, 
                "adult": 0,
                "child": 0,
                "infant": 0,
                "dptDate": None,
                "dptReturn": None
            }
            
            # Process entities to extract relevant information
            locations = []
            
            for entity in entities:
                entity_label = entity['entity_group']
                entity_text = entity['word']
                
                if entity_label in ['LOC', 'GPE']:
                    locations.append(entity_text)
            
            # If NER didn't find locations, use pattern matching as fallback
            if not locations:
                # Create a comprehensive pattern that matches all cities
                all_city_pattern = r'(jakarta|jkt|cgk|bali|denpasar|dps|surabaya|sby|medan|mdn|kno|bandung|bdg|yogyakarta|yogya|jog|yyj|makassar|upg|semarang|smg|singapore|sin|sgp|kuala lumpur|kul|bangkok|bkk|ジャカルタ|ジョグジャカルタ|ジョグジャ|バリ|スラバヤ|メダン|バンドン|マカッサル|スマラン|シンガポール|クアラルンプール|バンコク)'
                
                # Find all matches in order they appear in the text
                matches = re.findall(all_city_pattern, text.lower(), re.IGNORECASE)
                if not matches:  # Try case-sensitive for Japanese
                    matches = re.findall(all_city_pattern, text)
                
                # Remove duplicates while preserving order
                seen = set()
                for match in matches:
                    if match not in seen:
                        locations.append(match)
                        seen.add(match)
            
            # Extract departure and destination (keep raw text)
            if len(locations) >= 1:
                extracted_data["dptFrom"] = locations[0]  # Keep raw text
            if len(locations) >= 2:
                extracted_data["dptTo"] = locations[1]  # Keep raw text
            
            # Extract passenger count - Adults
            adult_patterns = [
                r'(\d+)\s*(?:orang|penumpang|dewasa|adults?)', 
                r'(\d+)\s*(?:pax|passengers?)',
                r'(satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh)\s*(?:orang|penumpang)'
            ]
            
            for pattern in adult_patterns:
                match = re.search(pattern, text.lower())
                if match:
                    passenger_text = match.group(1)
                    indonesian_numbers = {
                        'satu': 1, 'dua': 2, 'tiga': 3, 'empat': 4, 'lima': 5,
                        'enam': 6, 'tujuh': 7, 'delapan': 8, 'sembilan': 9, 'sepuluh': 10
                    }
                    if passenger_text in indonesian_numbers:
                        extracted_data["adult"] = indonesian_numbers[passenger_text]
                    else:
                        try:
                            extracted_data["adult"] = int(passenger_text)
                        except ValueError:
                            extracted_data["adult"] = 1
                    break
            
            # Extract child passengers
            child_patterns = [
                r'(\d+)\s*(?:anak|children?)',
                r'(satu|dua|tiga|empat|lima)\s*(?:anak|child)'
            ]
            
            for pattern in child_patterns:
                match = re.search(pattern, text.lower())
                if match:
                    child_text = match.group(1)
                    indonesian_numbers = {'satu': 1, 'dua': 2, 'tiga': 3, 'empat': 4, 'lima': 5}
                    if child_text in indonesian_numbers:
                        extracted_data["child"] = indonesian_numbers[child_text]
                    else:
                        try:
                            extracted_data["child"] = int(child_text)
                        except ValueError:
                            extracted_data["child"] = 0
                    break
            
            # Extract infant passengers
            infant_patterns = [
                r'(\d+)\s*(?:bayi|infants?|babies)',
                r'(satu|dua|tiga)\s*(?:bayi|infant)'
            ]
            
            for pattern in infant_patterns:
                match = re.search(pattern, text.lower())
                if match:
                    infant_text = match.group(1)
                    indonesian_numbers = {'satu': 1, 'dua': 2, 'tiga': 3}
                    if infant_text in indonesian_numbers:
                        extracted_data["infant"] = indonesian_numbers[infant_text]
                    else:
                        try:
                            extracted_data["infant"] = int(infant_text)
                        except ValueError:
                            extracted_data["infant"] = 0
                    break
            
            # Fallback for general passenger count
            if extracted_data["adult"] == 0 and extracted_data["child"] == 0 and extracted_data["infant"] == 0:
                general_patterns = [
                    r'(\d+)\s*(?:orang|penumpang|pax|passengers?)',
                    r'(satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh)\s*(?:orang|penumpang)'
                ]
                
                for pattern in general_patterns:
                    match = re.search(pattern, text.lower())
                    if match:
                        passenger_text = match.group(1)
                        indonesian_numbers = {
                            'satu': 1, 'dua': 2, 'tiga': 3, 'empat': 4, 'lima': 5,
                            'enam': 6, 'tujuh': 7, 'delapan': 8, 'sembilan': 9, 'sepuluh': 10
                        }
                        if passenger_text in indonesian_numbers:
                            extracted_data["adult"] = indonesian_numbers[passenger_text]
                        else:
                            try:
                                extracted_data["adult"] = int(passenger_text)
                            except ValueError:
                                extracted_data["adult"] = 1
                        break
            
            # Set default adult count to 1 if no passengers were found
            if extracted_data["adult"] == 0 and extracted_data["child"] == 0 and extracted_data["infant"] == 0:
                extracted_data["adult"] = 1
            
            # Extract dates
            date_patterns = [
                # Indonesian
                r'(besok|tomorrow)',
                r'(hari\s*ini|today)', 
                r'(lusa|day\s*after\s*tomorrow)',
                # English
                r'(tomorrow)', 
                r'(today)',
                r'(day\s*after\s*tomorrow)',
                # Japanese
                r'(今日)',  # Today
                r'(明日)',  # Tomorrow  
                r'(明後日)',  # Day after tomorrow
                r'(昨日)',  # Yesterday
                r'(今週末)',  # This weekend
                # Date formats
                r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
                r'(\d{1,2}\s+(?:januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember)\s+\d{2,4})',
                r'(\d{1,2}\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{2,4})'
            ]
            
            raw_departure_date = None
            for pattern in date_patterns:
                match = re.search(pattern, text.lower())
                if not match:  # Try case-sensitive for Japanese
                    match = re.search(pattern, text)
                if match:
                    raw_departure_date = match.group(1)
                    break
            
            # Keep raw date text in extracted_data (don't convert yet)
            if raw_departure_date:
                extracted_data["dptDate"] = raw_departure_date  # Keep raw text like "besok"
            
            # Look for return date patterns
            return_patterns = [
                r'(?:pulang|return|kembali)\s+([^\s]+)',
                r'pp|return|round.?trip'
            ]
            
            raw_return_date = None
            for pattern in return_patterns:
                match = re.search(pattern, text.lower())
                if match and len(match.groups()) > 0:
                    raw_return_date = match.group(1)
                    break
                elif pattern in ['pp', 'return', 'round.?trip'] and re.search(pattern, text.lower()):
                    raw_return_date = "round_trip_requested"
                    break
            
            # Keep raw return date text in extracted_data (don't convert yet)
            if raw_return_date and raw_return_date != "round_trip_requested":
                extracted_data["dptReturn"] = raw_return_date  # Keep raw text
            elif raw_return_date == "round_trip_requested":
                extracted_data["dptReturn"] = "round_trip_requested"
            
            return extracted_data, entities, prediction_time
            
        except Exception as e:
            prediction_time = (datetime.now() - start_time).total_seconds()
            return None, str(e), prediction_time
    
    def finalize_flight_data(self, extracted_data: Dict[str, Any], detected_language: str = 'id') -> Dict[str, Any]:
        """Convert raw extracted data to finalized format."""
        finalized_data = extracted_data.copy()
        
        # Convert location names to IATA codes
        if finalized_data.get('dptFrom'):
            finalized_data['dptFrom'] = self.convert_to_iata_code(finalized_data['dptFrom'], detected_language)
        
        if finalized_data.get('dptTo'):
            finalized_data['dptTo'] = self.convert_to_iata_code(finalized_data['dptTo'], detected_language)
        
        # Convert dates from raw text to yyyy-mm-dd format
        if finalized_data.get('dptDate'):
            finalized_data['dptDate'] = self.convert_relative_date_to_absolute(finalized_data['dptDate'])
        
        if finalized_data.get('dptReturn') and finalized_data['dptReturn'] != "round_trip_requested":
            finalized_data['dptReturn'] = self.convert_relative_date_to_absolute(finalized_data['dptReturn'])
        
        return finalized_data
    
    def process_intent(self, text: str, language: Optional[str] = None) -> Dict[str, Any]:
        """
        Main method to process intent from text.
        
        Args:
            text: Input text to process
            language: Optional language code. If not provided, will auto-detect.
            
        Returns:
            Dictionary containing all processing results
        """
        # Prepare result
        result = {
            'input': text,
            'received_at': datetime.now().isoformat()
        }
        
        # Handle language detection or specified language
        if language:
            result['language'] = {
                'code': language,
                'source': 'user_specified'
            }
        else:
            detected_lang, confidence_or_error, detection_time = self.detect_language(text)
            
            if detected_lang:
                result['language'] = {
                    'code': detected_lang,
                    'confidence': confidence_or_error,
                    'source': 'auto_detected',
                    'model': 'papluca/xlm-roberta-base-language-detection',
                    'predict_time': detection_time
                }
            else:
                result['language'] = {
                    'code': None,
                    'error': confidence_or_error,
                    'source': 'detection_failed',
                    'predict_time': detection_time
                }
        
        # Classify intent
        predicted_intent, confidence, all_predictions_or_error, prediction_time = self.classify_intent(text)
        
        if predicted_intent:
            result['intent'] = {
                'predicted': predicted_intent,
                'confidence': confidence,
                'all_predictions': all_predictions_or_error,
                'model': 'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli',
                'predict_time': prediction_time
            }
            
            # Perform data extraction only for flight search intent
            if predicted_intent == "looking_for_flight":
                # Determine language for IATA prediction
                language_for_iata = language if language else (
                    result['language']['code'] if result.get('language', {}).get('code') else 'id'
                )
                
                extraction_result, entities_or_error, extraction_time = self.extract_flight_data(
                    text, language_for_iata
                )
                
                if extraction_result is not None:
                    # Create finalized data with IATA codes and processed values
                    finalized_data = self.finalize_flight_data(extraction_result, language_for_iata)
                    
                    result['data_extraction'] = {
                        'extracted_data': extraction_result,  # Raw extracted data
                        'raw_entities': entities_or_error,
                        'model': 'dbmdz/bert-large-cased-finetuned-conll03-english',
                        'predict_time': extraction_time
                    }
                    
                    result['data_finalization'] = finalized_data  # Processed/clean data
                    
                else:
                    result['data_extraction'] = {
                        'extracted_data': None,
                        'error': entities_or_error,
                        'extraction_failed': True,
                        'predict_time': extraction_time
                    }
        else:
            result['intent'] = {
                'predicted': None,
                'error': all_predictions_or_error,
                'classification_failed': True,
                'predict_time': prediction_time
            }
        
        return result
    
    def to_json(self, data: Dict[str, Any]) -> str:
        """Convert result to JSON string with proper numpy handling."""
        return json.dumps(data, cls=NumpyJSONEncoder, indent=2, ensure_ascii=False)
