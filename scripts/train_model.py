#!/usr/bin/env python3
"""
Train machine learning models for IATA airport code prediction.
This script trains models on language-specific CSV files.

Usage:
  python train_model.py --language=id
  python train_model.py --language=en
  python train_model.py --language=zh-CN
"""

import logging
import pandas as pd
import numpy as np
import pickle
import joblib
import sys
import argparse
import glob
from pathlib import Path
from datetime import datetime
import json

# Machine Learning imports
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    precision_recall_fscore_support, top_k_accuracy_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

# Add parent directory to Python path to import config
sys.path.append(str(Path(__file__).parent.parent))
from config import *

class IATAModelTrainer:
    def __init__(self, language=None, data_path=None):
        """Initialize the IATA model trainer."""
        self.language = language
        self.data_path = data_path
        
        self.models_dir = BASE_DIR / "models"
        self.models_dir.mkdir(exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Model storage
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.vectorizer = None
        self.label_encoder = None
        
        self.setup_logging()
        
        # If language is specified, find the corresponding CSV file
        if language and not data_path:
            self.data_path = self.find_language_csv(language)
            if not self.data_path:
                raise FileNotFoundError(f"No CSV file found for language '{language}' in data/airports/")
        elif not data_path:
            self.data_path = FINAL_CSV_FILE
        
    def find_language_csv(self, language):
        """Find and combine all CSV files for the specified language in data/airports/."""
        airport_data_dir = BASE_DIR / "data" / "airports"
        
        # Look for files like {language}-*.csv
        pattern = airport_data_dir / f"{language}-*.csv"
        csv_files = list(glob.glob(str(pattern)))
        
        if not csv_files:
            return None
            
        self.logger.info(f"Found {len(csv_files)} CSV files for language '{language}':")
        for file in csv_files:
            self.logger.info(f"  - {Path(file).name}")
        
        # If only one file, return it directly
        if len(csv_files) == 1:
            return Path(csv_files[0])
        
        # Combine multiple CSV files into one
        combined_data = []
        total_entries = 0
        
        for csv_file in sorted(csv_files):
            try:
                df = pd.read_csv(csv_file, encoding='utf-8')
                combined_data.append(df)
                total_entries += len(df)
                self.logger.info(f"  - {Path(csv_file).name}: {len(df)} entries")
            except Exception as e:
                self.logger.error(f"Error reading {csv_file}: {e}")
                continue
        
        if not combined_data:
            self.logger.error(f"No valid CSV files found for language '{language}'")
            return None
            
        # Combine all dataframes
        combined_df = pd.concat(combined_data, ignore_index=True)
        
        # Save combined file temporarily
        combined_file_path = airport_data_dir / f"{language}-combined-temp.csv"
        combined_df.to_csv(combined_file_path, index=False)
        
        self.logger.info(f"Combined {len(csv_files)} files into {combined_file_path}")
        self.logger.info(f"Total entries: {len(combined_df)} ({total_entries} from individual files)")
        
        return combined_file_path
        
    def setup_logging(self):
        """Set up logging configuration."""
        logging.basicConfig(
            level=getattr(logging, LOG_LEVEL),
            format=LOG_FORMAT,
            handlers=[
                logging.FileHandler(LOG_FILE),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_data(self):
        """Load and preprocess the multilingual IATA dataset."""
        self.logger.info(f"Loading data from {self.data_path}")
        
        try:
            # Load the dataset
            self.df = pd.read_csv(self.data_path, encoding='utf-8')
            self.logger.info(f"Loaded {len(self.df)} samples")
            
            # Check minimum requirements
            if len(self.df) < 10:
                self.logger.error(f"Insufficient data: only {len(self.df)} samples (minimum 10 required)")
                return False
            
            # Basic data info
            if self.language:
                self.logger.info(f"Language: {self.language}")
            else:
                self.logger.info("Language: Mixed/Multilingual")
            unique_codes = self.df['iata_code'].nunique()
            self.logger.info(f"Unique IATA codes: {unique_codes}")
            
            # Check minimum classes
            if unique_codes < 2:
                self.logger.error(f"Insufficient classes: only {unique_codes} unique IATA codes (minimum 2 required for ML training)")
                return False
            
            # Create training text by combining available text columns
            # The CSV now has: iata_code, city, airport_name
            text_columns = []
            if 'city' in self.df.columns:
                text_columns.append(self.df['city'].astype(str))
            if 'airport_name' in self.df.columns:
                text_columns.append(self.df['airport_name'].astype(str))
            
            if not text_columns:
                self.logger.error("No text columns found (city, airport_name)")
                return False
            
            # Combine text columns into training features
            self.X = pd.concat(text_columns, ignore_index=True)
            # Repeat IATA codes for each text column
            self.y = pd.concat([self.df['iata_code'].astype(str)] * len(text_columns), ignore_index=True)
            
            self.logger.info(f"Generated {len(self.X)} training samples from {len(text_columns)} text columns")
            
            # Prepare features and targets
            self.y = self.y.astype(str)
            
            # Display class distribution
            class_counts = self.y.value_counts()
            self.logger.info(f"Top 10 most common IATA codes:")
            for code, count in class_counts.head(10).items():
                self.logger.info(f"  {code}: {count} samples")
                
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading data: {e}")
            return False
    
    def prepare_data(self, test_size=0.2, random_state=42):
        """Prepare training and testing datasets."""
        self.logger.info("Preparing train/test split")
        
        # Check if stratification is possible
        unique_classes = len(self.y.unique())
        total_samples = len(self.y)
        test_samples = int(total_samples * test_size)
        
        # Adjust test_size if needed for stratification
        use_stratify = True
        if test_samples < unique_classes:
            # Can't use stratification if test set would be smaller than number of classes
            # Adjust test_size to have at least 2 samples per class in test set
            min_test_size = max(0.1, (unique_classes * 2) / total_samples)
            if min_test_size > 0.5:
                # Too many classes for stratification, disable it
                use_stratify = False
                self.logger.warning(f"Disabling stratification: {unique_classes} classes with {total_samples} samples")
            else:
                test_size = min_test_size
                self.logger.info(f"Adjusted test_size to {test_size:.3f} for stratification")
        
        # Split the data
        if use_stratify:
            try:
                self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                    self.X, self.y, test_size=test_size, random_state=random_state, 
                    stratify=self.y
                )
            except ValueError as e:
                self.logger.warning(f"Stratification failed: {e}")
                self.logger.info("Falling back to random split without stratification")
                self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                    self.X, self.y, test_size=test_size, random_state=random_state
                )
        else:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state
            )
        
        self.logger.info(f"Training samples: {len(self.X_train)}")
        self.logger.info(f"Testing samples: {len(self.X_test)}")
        
        # Encode labels - fit on all data to avoid unseen labels in test
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.y)  # Fit on all labels to include all classes
        self.y_train_encoded = self.label_encoder.transform(self.y_train)
        self.y_test_encoded = self.label_encoder.transform(self.y_test)
        
        # Check for class imbalance
        classes_in_train = set(self.y_train)
        classes_in_test = set(self.y_test)
        missing_in_train = classes_in_test - classes_in_train
        if missing_in_train:
            self.logger.warning(f"Classes only in test set: {missing_in_train}")
        
        self.logger.info(f"Number of classes: {len(self.label_encoder.classes_)}")
        self.logger.info(f"Classes in train: {len(classes_in_train)}")
        self.logger.info(f"Classes in test: {len(classes_in_test)}")
        
    def create_models(self):
        """Create different ML model configurations."""
        self.logger.info("Creating model configurations")
        
        # Model configurations
        model_configs = {
            'naive_bayes_tfidf': {
                'vectorizer': TfidfVectorizer(
                    ngram_range=(1, 3),
                    max_features=10000,
                    min_df=2,
                    max_df=0.95,
                    lowercase=True,
                    strip_accents='unicode'
                ),
                'model': MultinomialNB(alpha=0.1)
            },
            
            'logistic_regression_tfidf': {
                'vectorizer': TfidfVectorizer(
                    ngram_range=(1, 3),
                    max_features=15000,
                    min_df=2,
                    max_df=0.95,
                    lowercase=True,
                    strip_accents='unicode'
                ),
                'model': LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                    multi_class='ovr'
                )
            },
            
            'random_forest_tfidf': {
                'vectorizer': TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=8000,
                    min_df=2,
                    max_df=0.95,
                    lowercase=True,
                    strip_accents='unicode'
                ),
                'model': RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                )
            },
            
            'naive_bayes_count': {
                'vectorizer': CountVectorizer(
                    ngram_range=(1, 3),
                    max_features=10000,
                    min_df=2,
                    max_df=0.95,
                    lowercase=True,
                    strip_accents='unicode'
                ),
                'model': MultinomialNB(alpha=0.1)
            }
        }
        
        # Create pipelines
        for name, config in model_configs.items():
            pipeline = Pipeline([
                ('vectorizer', config['vectorizer']),
                ('classifier', config['model'])
            ])
            self.models[name] = pipeline
            
        self.logger.info(f"Created {len(self.models)} model configurations")
        
    def train_models(self):
        """Train all model configurations."""
        self.logger.info("Training models...")
        
        results = {}
        
        for name, model in self.models.items():
            self.logger.info(f"Training {name}...")
            
            try:
                # Train the model
                model.fit(self.X_train, self.y_train)
                
                # Evaluate on test set
                y_pred = model.predict(self.X_test)
                accuracy = accuracy_score(self.y_test, y_pred)
                
                # Cross-validation score - adjust CV folds for small datasets
                unique_classes = len(set(self.y_train))
                min_samples_per_class = min([list(self.y_train).count(cls) for cls in set(self.y_train)])
                cv_folds = min(5, min_samples_per_class, len(self.y_train) // 10)
                cv_folds = max(2, cv_folds)  # At least 2 folds
                
                if cv_folds >= 2:
                    try:
                        cv_scores = cross_val_score(
                            model, self.X_train, self.y_train, 
                            cv=cv_folds, scoring='accuracy', n_jobs=-1
                        )
                        cv_mean = cv_scores.mean()
                        cv_std = cv_scores.std()
                    except Exception as cv_e:
                        self.logger.warning(f"Cross-validation failed for {name}: {cv_e}")
                        cv_mean = accuracy
                        cv_std = 0.0
                else:
                    # Skip cross-validation for very small datasets
                    cv_mean = accuracy
                    cv_std = 0.0
                
                # Top-k accuracy (useful for recommendation systems)
                try:
                    y_proba = model.predict_proba(self.X_test)
                    # Only use classes that are in both training and test sets for top-k accuracy
                    classes_in_both = set(self.y_train) & set(self.y_test)
                    if len(classes_in_both) >= 3:
                        top3_accuracy = top_k_accuracy_score(
                            self.y_test_encoded, y_proba, k=min(3, y_proba.shape[1])
                        )
                        top5_accuracy = top_k_accuracy_score(
                            self.y_test_encoded, y_proba, k=min(5, y_proba.shape[1])
                        )
                    else:
                        # For very sparse datasets, use accuracy as fallback
                        top3_accuracy = accuracy
                        top5_accuracy = accuracy
                except Exception as topk_e:
                    self.logger.warning(f"Top-k accuracy calculation failed for {name}: {topk_e}")
                    top3_accuracy = accuracy
                    top5_accuracy = accuracy
                
                results[name] = {
                    'accuracy': accuracy,
                    'cv_mean': cv_mean,
                    'cv_std': cv_std,
                    'top3_accuracy': top3_accuracy,
                    'top5_accuracy': top5_accuracy,
                    'model': model
                }
                
                self.logger.info(f"{name} - Accuracy: {accuracy:.4f}")
                self.logger.info(f"{name} - CV: {cv_mean:.4f} ± {cv_std:.4f}")
                self.logger.info(f"{name} - Top-3: {top3_accuracy:.4f}")
                self.logger.info(f"{name} - Top-5: {top5_accuracy:.4f}")
                
                # Track best model
                if accuracy > self.best_score:
                    self.best_score = accuracy
                    self.best_model = model
                    self.best_model_name = name
                    # Store the vectorizer from the best model's pipeline
                    self.vectorizer = model.named_steps['vectorizer']
                    
            except Exception as e:
                self.logger.error(f"Error training {name}: {e}")
                continue
        
        self.results = results
        
        # Check if we have any successful models
        if not hasattr(self, 'best_model_name') or self.best_model is None:
            self.logger.error("No models were successfully trained!")
            return False
            
        self.logger.info(f"Best model: {self.best_model_name} (Accuracy: {self.best_score:.4f})")
        return True
        
    def evaluate_best_model(self):
        """Detailed evaluation of the best model."""
        self.logger.info("Detailed evaluation of best model")
        
        if not self.best_model:
            self.logger.error("No best model found")
            return
        
        # Predictions
        y_pred = self.best_model.predict(self.X_test)
        y_proba = self.best_model.predict_proba(self.X_test)
        
        # Classification report
        report = classification_report(
            self.y_test, y_pred, 
            output_dict=True, zero_division=0
        )
        
        self.logger.info("Classification Report:")
        self.logger.info(f"Accuracy: {report['accuracy']:.4f}")
        self.logger.info(f"Macro Avg - Precision: {report['macro avg']['precision']:.4f}")
        self.logger.info(f"Macro Avg - Recall: {report['macro avg']['recall']:.4f}")
        self.logger.info(f"Macro Avg - F1: {report['macro avg']['f1-score']:.4f}")
        
        # Per-language performance
        self.evaluate_by_language()
        
        # Show some predictions
        self.show_sample_predictions()
        
    def evaluate_by_language(self):
        """Evaluate model performance by language."""
        if not self.language:
            self.logger.info("Language-specific evaluation skipped (multilingual model)")
            return
            
        self.logger.info(f"Performance for language: {self.language}")
        
        # Since we don't have language column in CSV anymore, just show overall performance
        y_pred = self.best_model.predict(self.X_test)
        accuracy = accuracy_score(self.y_test, y_pred)
        
        lang_name = LANGUAGE_NAMES.get(self.language, self.language) if 'LANGUAGE_NAMES' in globals() else self.language
        sample_count = len(self.y_test)
        self.logger.info(f"  {self.language} ({lang_name}): {accuracy:.4f} ({sample_count} samples)")
    
    def show_sample_predictions(self, n_samples=10):
        """Show sample predictions for manual inspection."""
        self.logger.info(f"Sample predictions (first {n_samples}):")
        
        sample_indices = self.X_test.index[:n_samples]
        sample_texts = self.X_test.iloc[:n_samples]
        sample_true = self.y_test.iloc[:n_samples]
        sample_pred = self.best_model.predict(sample_texts)
        sample_proba = self.best_model.predict_proba(sample_texts)
        
        for i, (text, true_label, pred_label, probabilities) in enumerate(
            zip(sample_texts, sample_true, sample_pred, sample_proba)
        ):
            # Get top 3 predictions
            top_3_indices = np.argsort(probabilities)[-3:][::-1]
            top_3_codes = [self.label_encoder.classes_[idx] for idx in top_3_indices]
            top_3_probs = probabilities[top_3_indices]
            
            status = "✓" if true_label == pred_label else "✗"
            self.logger.info(f"  {status} '{text}' → True: {true_label}, Pred: {pred_label}")
            self.logger.info(f"    Top-3: {list(zip(top_3_codes, top_3_probs.round(3)))}")
    
    def save_model(self):
        """Save the best model and associated components."""
        if not self.best_model:
            self.logger.error("No model to save")
            return
        
        # Generate model filename based on language if specified
        if self.language:
            model_filename = f"{self.language}_iata_model"
            timestamped_filename = f"{self.language}_iata_model_{self.best_model_name}_{self.timestamp}"
        else:
            model_filename = f"iata_model_{self.best_model_name}_{self.timestamp}"
            timestamped_filename = model_filename
            
        model_path = self.models_dir / f"{timestamped_filename}.pkl"
        metadata_path = self.models_dir / f"{timestamped_filename}_metadata.json"
        
        # Save model
        joblib.dump(self.best_model, model_path)
        
        # Save metadata
        metadata = {
            'model_name': self.best_model_name,
            'language': self.language,
            'data_path': str(self.data_path),
            'accuracy': self.best_score,
            'timestamp': self.timestamp,
            'training_samples': len(self.X_train),
            'test_samples': len(self.X_test),
            'num_classes': len(self.label_encoder.classes_),
            'classes': self.label_encoder.classes_.tolist(),
            'language_codes': [self.language] if self.language else LANGUAGE_CODES,
            'results': {k: {
                'accuracy': v['accuracy'],
                'cv_mean': v['cv_mean'],
                'cv_std': v['cv_std'],
                'top3_accuracy': v['top3_accuracy'],
                'top5_accuracy': v['top5_accuracy']
            } for k, v in self.results.items()}
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Model saved to: {model_path}")
        self.logger.info(f"Metadata saved to: {metadata_path}")
        
        # Save a simple version for easy loading
        if self.language:
            simple_model_path = self.models_dir / f"{self.language}_iata_model.pkl"
            simple_metadata_path = self.models_dir / f"{self.language}_iata_model_metadata.json"
        else:
            simple_model_path = self.models_dir / "best_iata_model.pkl"
            simple_metadata_path = self.models_dir / "best_iata_model_metadata.json"
        
        joblib.dump(self.best_model, simple_model_path)
        with open(simple_metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
            
        self.logger.info(f"Best model also saved as: {simple_model_path}")
        
        return model_path, metadata_path
    
    
    def train_complete_pipeline(self):
        """Execute the complete training pipeline."""
        self.logger.info("Starting complete training pipeline")
        
        # Load data
        if not self.load_data():
            return False
        
        # Prepare data
        self.prepare_data()
        
        # Create and train models
        self.create_models()
        
        # Train models and check if successful
        if not self.train_models():
            self.logger.error("Model training failed - insufficient data or other issues")
            return False
        
        # Evaluate best model
        self.evaluate_best_model()
        
        # Save model
        self.save_model()
     
        
        self.logger.info("Training pipeline completed successfully!")
        
        # Clean up temporary combined file if it was created
        if self.language and hasattr(self, 'data_path') and str(self.data_path).endswith('-combined-temp.csv'):
            try:
                Path(self.data_path).unlink()
                self.logger.info(f"Cleaned up temporary file: {self.data_path}")
            except Exception as e:
                self.logger.warning(f"Could not clean up temporary file {self.data_path}: {e}")
        
        return True

def main():
    """Main function to run the training pipeline."""
    parser = argparse.ArgumentParser(description='Train IATA airport code prediction models')
    parser.add_argument('--language', '-l', type=str, 
                       help='Language code (e.g., id, en, zh-CN) - will look for data/airports/{language}-*.csv')
    parser.add_argument('--data-path', type=str,
                       help='Custom path to CSV data file')
    
    args = parser.parse_args()
    
    if args.language:
        print(f"🚀 IATA {args.language.upper()} Model Training")
        print("=" * (25 + len(args.language)))
        trainer = IATAModelTrainer(language=args.language, data_path=args.data_path)
        print(f"📁 Training data: {trainer.data_path}")
    else:
        print("🚀 IATA Multilingual Model Training")
        print("====================================")
        trainer = IATAModelTrainer(data_path=args.data_path)
        print(f"📁 Training data: {trainer.data_path}")
    
    if trainer.train_complete_pipeline():
        print("\n✅ Training completed successfully!")
        print(f"📊 Best model: {trainer.best_model_name}")
        print(f"🎯 Accuracy: {trainer.best_score:.4f}")
        print(f"💾 Model saved in: {trainer.models_dir}")
        
        if args.language:
            print(f"🔮 Model files: {args.language}_iata_model.pkl, {args.language}_iata_model_metadata.json")
        else:
            print("🔮 Use predict_iata.py to make predictions!")
    else:
        print("\n❌ Training failed!")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
