"""
Configuration file for multilingual IATA airport code dataset generation.
"""

import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SCRIPTS_DIR = BASE_DIR / "scripts"
LOGS_DIR = BASE_DIR / "logs"

# Data sources
AIRPORT_CODES_URL = "https://raw.githubusercontent.com/datasets/airport-codes/master/data/airport-codes.csv"
AIRPORT_CODES_FILE = RAW_DATA_DIR / "airport-codes.csv"
MAJOR_AIRPORTS_FILE = PROCESSED_DATA_DIR / "major_airports.csv"
FINAL_CSV_FILE = BASE_DIR.parent / "multilingual_airport_iata.csv"

# Language configurations - 37 languages total
LANGUAGES = [
    ('English', 'en'),
    ('ภาษาไทย', 'th'),
    ('繁體中文', 'zh-TW'),
    ('Indonesia', 'id'),
    ('Malay', 'ms'),
    ('简体中文', 'zh-CN'),
    ('日本語', 'ja'),
    ('한국어', 'ko'),
    ('Tiếng Việt', 'vi'),
    ('Tagalog', 'tl'),
    ('Deutsch', 'de'),
    ('Français', 'fr'),
    ('Русский', 'ru'),
    ('Español', 'es'),
    ('Italiano', 'it'),
    ('Português', 'pt'),
    ('हिन्दी', 'hi'),
    ('বাংলা', 'bn'),
    ('ភាសាខ្មែរ', 'km'),
    ('Nederlands', 'nl'),
    ('Polski', 'pl'),
    ('Türkçe', 'tr'),
    ('Svenska', 'sv'),
    ('Čeština', 'cs'),
    ('Norsk', 'no'),
    ('Română', 'ro'),
    ('Ελληνικά', 'el'),
    ('Dansk', 'da'),
    ('українська', 'uk'),
    ('Hrvatski', 'hr'),
    ('Català', 'ca'),
    ('Српски', 'sr'),
    ('Magyar', 'hu'),
    ('Slovak', 'sk'),
    ('Suomi', 'fi'),
    ('Slovene', 'sl'),
    ('български език', 'bg')
]

# Extract language codes for easier access
LANGUAGE_CODES = [lang[1] for lang in LANGUAGES]
LANGUAGE_NAMES = {lang[1]: lang[0] for lang in LANGUAGES}

# Airport filtering criteria
AIRPORT_TYPES = ["large_airport", "medium_airport"]  # Focus on major airports
MIN_IATA_CODE_LENGTH = 3
MAX_IATA_CODE_LENGTH = 3

# Translation settings
TRANSLATION_CACHE_DB = BASE_DIR / "translation_cache.sqlite"
MAX_TRANSLATION_BATCH_SIZE = 100
TRANSLATION_RATE_LIMIT_SECONDS = 1.0  # Delay between translation API calls

# Text variation settings
AIRPORT_SUFFIXES = [
    "Airport", "International Airport", "Intl Airport", "Intl", 
    "Regional Airport", "Airfield", "Airbase", "Air Base"
]

CITY_SUFFIXES = [
    "City", "Metropolitan Area", "Area", "Region"
]

# CSV output settings
CSV_COLUMNS = ["text", "iata_code", "language", "city", "airport_name", "country"]
CSV_ENCODING = "utf-8"

# Logging settings
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = LOGS_DIR / "iata_dataset_generation.log"

# Quality assurance
QA_SAMPLE_SIZE_PER_LANGUAGE = 5  # Random samples to display for manual inspection
MIN_VARIATIONS_PER_AIRPORT = 10  # Expected minimum text variations per airport
MAX_TEXT_LENGTH = 200  # Maximum length for text field
