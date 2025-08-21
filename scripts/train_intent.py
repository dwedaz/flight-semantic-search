#!/usr/bin/env python3
"""
Intent Classification Model Training

This script trains machine learning models for intent classification using
JSON training data from data/intents/{lang}-*.json files.

Usage:
  python scripts/train_intent.py --language=id
  python scripts/train_intent.py --language=en --test-size=0.3
  python scripts/train_intent.py --language=id --models-dir=custom_models/
"""

import logging
import pandas as pd
import numpy as np
import json
import joblib
import sys
import argparse
import glob
from pathlib import Path
from datetime import datetime
from collections import Counter
from typing import List, Dict, Tuple, Any, Optional

# Machine Learning imports
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support, f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

# Add parent directory to Python path to import config
sys.path.append(str(Path(__file__).parent.parent))
from config import *


class IntentModelTrainer:
    def __init__(self, language: str = "id", test_size: float = 0.2, 
                 random_state: int = 42, models_dir: Optional[Path] = None):
        """Initialize the Intent model trainer."""
        self.language = language
        self.test_size = test_size
        self.random_state = random_state
        
        # Set up directories
        self.models_dir = models_dir or (BASE_DIR / "models")
        self.models_dir.mkdir(exist_ok=True)
        
        # Create intent-specific model directory
        self.intent_models_dir = self.models_dir / "intent"
        self.intent_models_dir.mkdir(exist_ok=True)
        
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Model storage
        self.models = {}
        self.cv_results = {}
        self.best_model = None
        self.best_score = 0
        self.best_model_name = None
        
        self.setup_logging()
        
    def setup_logging(self):
        """Set up logging configuration."""
        # Ensure logs directory exists
        LOGS_DIR.mkdir(exist_ok=True)
        
        # Create intent-specific log file
        intent_log_file = LOGS_DIR / f"intent_training_{self.language}.log"
        
        logging.basicConfig(
            level=getattr(logging, LOG_LEVEL),
            format=LOG_FORMAT,
            handlers=[
                logging.FileHandler(intent_log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def find_intent_files(self) -> List[Path]:
        """Find all intent JSON files for the specified language."""
        data_intents_dir = BASE_DIR / "data" / "intents"
        pattern = data_intents_dir / f"{self.language}-*.json"
        
        json_files = [Path(f) for f in glob.glob(str(pattern))]
        
        if not json_files:
            self.logger.error(f"No intent JSON files found for language '{self.language}' in {data_intents_dir}")
            return []
        
        self.logger.info(f"Found {len(json_files)} intent JSON files for language '{self.language}':")
        for file in sorted(json_files):
            self.logger.info(f"  - {file.name}")
            
        return sorted(json_files)
        
    def load_intent_data(self) -> bool:
        """Load and preprocess intent data from JSON files."""
        self.logger.info(f"Loading intent data for language: {self.language}")
        
        json_files = self.find_intent_files()
        if not json_files:
            return False
            
        X, y = [], []
        total_entries = 0
        malformed_entries = 0
        
        for json_file in json_files:
            self.logger.info(f"Processing: {json_file.name}")
            
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                if not isinstance(data, list):
                    self.logger.warning(f"Expected list format in {json_file.name}, got {type(data)}")
                    continue
                    
                file_entries = 0
                for item in data:
                    if not isinstance(item, dict):
                        malformed_entries += 1
                        continue
                        
                    text = item.get("text", "").strip()
                    intent = item.get("intent", "").strip()
                    
                    if not text or not intent:
                        malformed_entries += 1
                        self.logger.debug(f"Skipping malformed entry: text='{text}', intent='{intent}'")
                        continue
                        
                    X.append(text.lower())  # Normalize text to lowercase
                    y.append(intent)
                    file_entries += 1
                    
                self.logger.info(f"  - Loaded {file_entries} valid entries from {json_file.name}")
                total_entries += file_entries
                
            except json.JSONDecodeError as e:
                self.logger.error(f"JSON decode error in {json_file.name}: {e}")
                continue
            except Exception as e:
                self.logger.error(f"Error processing {json_file.name}: {e}")
                continue
                
        if malformed_entries > 0:
            self.logger.warning(f"Skipped {malformed_entries} malformed entries")
            
        if not X:
            self.logger.error("No valid intent data found!")
            return False
            
        # Convert to pandas for easier manipulation
        self.df = pd.DataFrame({"text": X, "intent": y})
        
        # Log dataset statistics
        self.logger.info(f"Dataset loaded successfully:")
        self.logger.info(f"  - Total utterances: {len(self.df)}")
        unique_intents = self.df["intent"].nunique()
        self.logger.info(f"  - Unique intents: {unique_intents}")
        
        if unique_intents < 2:
            self.logger.warning(f"Single intent class detected: {unique_intents}")
            self.logger.info("For single-intent training, consider creating a binary classification dataset.")
            self.logger.info("Example: Add negative samples with different intents (e.g., 'greeting', 'help', 'cancel')")
            self.logger.info("")
            self.logger.info("Suggestions for additional intents:")
            self.logger.info("  - greeting: 'halo', 'hi', 'selamat pagi'")
            self.logger.info("  - help: 'bantuan', 'tolong', 'cara pesan tiket'")
            self.logger.info("  - cancel: 'batal pesanan', 'cancel booking'")
            self.logger.info("  - check_status: 'cek status', 'status penerbangan'")
            self.logger.error(f"Cannot proceed with only {unique_intents} intent class. Minimum 2 required.")
            return False
            
        # Display intent distribution
        intent_counts = self.df["intent"].value_counts()
        self.logger.info("Intent distribution:")
        for intent, count in intent_counts.items():
            self.logger.info(f"  - {intent}: {count} samples")
            
        # Prepare features and targets
        self.X = self.df["text"]
        self.y = self.df["intent"]
        
        return True
        
    def prepare_data(self):
        """Prepare training and testing datasets."""
        self.logger.info("Preparing train/test split...")
        
        # Check if we have enough samples for stratified split
        min_samples_per_class = int(1 / self.test_size) + 1
        intent_counts = self.y.value_counts()
        insufficient_classes = intent_counts[intent_counts < min_samples_per_class]
        
        if len(insufficient_classes) > 0:
            self.logger.warning(f"Some intent classes have insufficient samples for stratified split:")
            for intent, count in insufficient_classes.items():
                self.logger.warning(f"  - {intent}: {count} samples (need at least {min_samples_per_class})")
            self.logger.info("Using non-stratified split")
            stratify = None
        else:
            stratify = self.y
            
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, 
            test_size=self.test_size, 
            random_state=self.random_state,
            stratify=stratify
        )
        
        self.logger.info(f"Training samples: {len(self.X_train)}")
        self.logger.info(f"Testing samples: {len(self.X_test)}")
        
        # Log training set intent distribution
        train_intent_counts = self.y_train.value_counts()
        self.logger.info("Training set intent distribution:")
        for intent, count in train_intent_counts.items():
            self.logger.info(f"  - {intent}: {count} samples")
            
    def create_models(self):
        """Create different ML model configurations."""
        self.logger.info("Creating model configurations...")
        
        # Define vectorizer
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10000,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            lowercase=True,
            strip_accents='unicode'
        )
        
        # Model configurations
        model_configs = [
            ("logistic_regression", LogisticRegression(
                max_iter=1000, 
                random_state=self.random_state,
                multi_class='ovr'
            )),
            ("linear_svm", LinearSVC(
                random_state=self.random_state,
                max_iter=1000
            )),
            ("random_forest", RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            )),
            ("naive_bayes", MultinomialNB(alpha=0.1))
        ]
        
        # Create pipelines
        for name, model in model_configs:
            pipeline = Pipeline([
                ('vectorizer', vectorizer),
                ('classifier', model)
            ])
            self.models[name] = pipeline
            
        self.logger.info(f"Created {len(self.models)} model configurations")
        
    def train_and_evaluate_models(self):
        """Train all models with cross-validation and select the best one."""
        self.logger.info("Training models with cross-validation...")
        
        # Use stratified k-fold if possible
        intent_counts = self.y_train.value_counts()
        min_samples = intent_counts.min()
        
        if min_samples >= 5:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            cv_folds = 5
        elif min_samples >= 3:
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
            cv_folds = 3
        else:
            cv = 3  # Simple k-fold
            cv_folds = 3
            
        self.logger.info(f"Using {cv_folds}-fold cross-validation")
        
        for name, model in self.models.items():
            self.logger.info(f"Training {name}...")
            
            try:
                # Perform cross-validation
                cv_scores = cross_val_score(
                    model, self.X_train, self.y_train,
                    cv=cv, 
                    scoring='f1_macro',
                    n_jobs=-1
                )
                
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
                
                self.cv_results[name] = {
                    'cv_scores': cv_scores.tolist(),
                    'cv_mean': cv_mean,
                    'cv_std': cv_std
                }
                
                self.logger.info(f"{name} - CV F1 (macro): {cv_mean:.4f} ± {cv_std:.4f}")
                
                # Track best model
                if cv_mean > self.best_score:
                    self.best_score = cv_mean
                    self.best_model_name = name
                    
            except Exception as e:
                self.logger.error(f"Error training {name}: {e}")
                continue
                
        if not self.best_model_name:
            self.logger.error("No models were successfully trained!")
            return False
            
        self.logger.info(f"Best model: {self.best_model_name} (CV F1: {self.best_score:.4f})")
        
        # Train the best model on full training set
        self.logger.info(f"Training best model ({self.best_model_name}) on full training set...")
        self.best_model = self.models[self.best_model_name]
        self.best_model.fit(self.X_train, self.y_train)
        
        return True
        
    def evaluate_best_model(self):
        """Detailed evaluation of the best model on test set."""
        self.logger.info("Evaluating best model on test set...")
        
        if not self.best_model:
            self.logger.error("No best model found!")
            return
            
        # Make predictions
        y_pred = self.best_model.predict(self.X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        f1_macro = f1_score(self.y_test, y_pred, average='macro')
        f1_micro = f1_score(self.y_test, y_pred, average='micro')
        f1_weighted = f1_score(self.y_test, y_pred, average='weighted')
        
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_test, y_pred, average='macro'
        )
        
        # Store evaluation results
        self.evaluation_results = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_micro': f1_micro,  
            'f1_weighted': f1_weighted,
            'precision_macro': precision,
            'recall_macro': recall
        }
        
        # Log results
        self.logger.info("Test set evaluation results:")
        self.logger.info(f"  - Accuracy: {accuracy:.4f}")
        self.logger.info(f"  - F1 (macro): {f1_macro:.4f}")
        self.logger.info(f"  - F1 (micro): {f1_micro:.4f}")
        self.logger.info(f"  - F1 (weighted): {f1_weighted:.4f}")
        self.logger.info(f"  - Precision (macro): {precision:.4f}")
        self.logger.info(f"  - Recall (macro): {recall:.4f}")
        
        # Detailed classification report
        self.logger.info("\\nDetailed Classification Report:")
        report = classification_report(
            self.y_test, y_pred, 
            output_dict=False, 
            zero_division=0
        )
        self.logger.info(f"\\n{report}")
        
        # Show some sample predictions
        self.show_sample_predictions()
        
    def show_sample_predictions(self, n_samples: int = 10):
        """Show sample predictions for manual inspection."""
        self.logger.info(f"\\nSample predictions (first {n_samples}):")
        
        sample_size = min(n_samples, len(self.X_test))
        sample_texts = self.X_test.iloc[:sample_size]
        sample_true = self.y_test.iloc[:sample_size]
        sample_pred = self.best_model.predict(sample_texts)
        
        for i, (text, true_label, pred_label) in enumerate(
            zip(sample_texts, sample_true, sample_pred), 1
        ):
            status = "✓" if true_label == pred_label else "✗"
            self.logger.info(f"  {i:2d}. {status} '{text}'")
            self.logger.info(f"      True: {true_label}, Predicted: {pred_label}")
            
    def save_model(self) -> Tuple[Path, Path]:
        """Save the best model and metadata."""
        if not self.best_model:
            self.logger.error("No model to save!")
            return None, None
            
        # Generate filenames following the requested format: models/intent/{lang}.joblib
        model_filename = f"{self.language}.joblib"
        metadata_filename = f"{self.language}_metadata.json"
        
        # Also create timestamped versions for backup/versioning
        timestamped_model_filename = f"{self.language}_{self.best_model_name}_{self.timestamp}.joblib"
        timestamped_metadata_filename = f"{self.language}_{self.best_model_name}_{self.timestamp}_metadata.json"
        
        model_path = self.intent_models_dir / model_filename
        metadata_path = self.intent_models_dir / metadata_filename
        timestamped_model_path = self.intent_models_dir / timestamped_model_filename
        timestamped_metadata_path = self.intent_models_dir / timestamped_metadata_filename
        
        # Prepare metadata
        metadata = {
            "model_name": self.best_model_name,
            "language": self.language,
            "timestamp": self.timestamp,
            "training_params": {
                "test_size": self.test_size,
                "random_state": self.random_state
            },
            "dataset_info": {
                "total_samples": len(self.X),
                "training_samples": len(self.X_train),
                "test_samples": len(self.X_test),
                "unique_intents": self.y.nunique(),
                "intent_distribution": self.y.value_counts().to_dict()
            },
            "cross_validation_results": self.cv_results,
            "test_evaluation": self.evaluation_results if hasattr(self, 'evaluation_results') else {},
            "model_path": str(model_path),
            "created_by": "train_intent.py"
        }
        
        # Save main model (models/intent/{lang}.joblib)
        try:
            joblib.dump(self.best_model, model_path)
            self.logger.info(f"Model saved to: {model_path}")
        except Exception as e:
            self.logger.error(f"Error saving model: {e}")
            return None, None
            
        # Save main metadata (models/intent/{lang}_metadata.json)
        try:
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Metadata saved to: {metadata_path}")
        except Exception as e:
            self.logger.error(f"Error saving metadata: {e}")
            return model_path, None
            
        # Save timestamped versions for versioning/backup
        try:
            joblib.dump(self.best_model, timestamped_model_path)
            with open(timestamped_metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Timestamped backup saved: {timestamped_model_path}")
        except Exception as e:
            self.logger.warning(f"Could not save timestamped backup: {e}")
            
        return model_path, metadata_path
        
    def train_complete_pipeline(self) -> bool:
        """Execute the complete training pipeline."""
        self.logger.info("=" * 60)
        self.logger.info(f"🚀 Intent Classification Training for Language: {self.language.upper()}")
        self.logger.info("=" * 60)
        
        try:
            # Load intent data
            if not self.load_intent_data():
                self.logger.error("Failed to load intent data")
                return False
                
            # Prepare data splits
            self.prepare_data()
            
            # Create model configurations
            self.create_models()
            
            # Train and evaluate models
            if not self.train_and_evaluate_models():
                self.logger.error("Model training failed")
                return False
                
            # Evaluate best model
            self.evaluate_best_model()
            
            # Save model and metadata
            model_path, metadata_path = self.save_model()
            if not model_path:
                self.logger.error("Failed to save model")
                return False
                
            self.logger.info("=" * 60)
            self.logger.info("✅ Training completed successfully!")
            self.logger.info(f"📊 Best model: {self.best_model_name}")
            self.logger.info(f"🎯 CV F1 Score: {self.best_score:.4f}")
            if hasattr(self, 'evaluation_results'):
                self.logger.info(f"🎯 Test Accuracy: {self.evaluation_results['accuracy']:.4f}")
            self.logger.info(f"💾 Model saved: {model_path}")
            self.logger.info(f"📄 Metadata saved: {metadata_path}")
            self.logger.info("=" * 60)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Training pipeline failed with error: {e}", exc_info=True)
            return False


def main():
    """Main function to run the intent training pipeline."""
    parser = argparse.ArgumentParser(
        description='Train intent classification models from JSON data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/train_intent.py --language=id
  python scripts/train_intent.py --language=en --test-size=0.3
  python scripts/train_intent.py --language=id --models-dir=custom_models/
        """
    )
    
    parser.add_argument('--language', '-l', type=str, default='id',
                       help='Language code (default: id) - will look for data/intents/{language}-*.json')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='Test set size as fraction (default: 0.2)')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random state for reproducibility (default: 42)')
    parser.add_argument('--models-dir', type=str,
                       help='Custom directory to save models (default: models/)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not (0.1 <= args.test_size <= 0.5):
        print("Error: --test-size must be between 0.1 and 0.5")
        return 1
        
    models_dir = Path(args.models_dir) if args.models_dir else None
    
    try:
        # Initialize trainer
        trainer = IntentModelTrainer(
            language=args.language,
            test_size=args.test_size,
            random_state=args.random_state,
            models_dir=models_dir
        )
        
        # Run training pipeline
        success = trainer.train_complete_pipeline()
        
        return 0 if success else 1
        
    except KeyboardInterrupt:
        print("\\n❌ Training interrupted by user")
        return 1
    except Exception as e:
        print(f"❌ Training failed with error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
