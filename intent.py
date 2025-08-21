#!/usr/bin/env python3
"""
Intent Processing CLI

Command-line interface for multilingual intent processing.
Uses the intent_processor library for all processing logic.

Usage:
  ./intent.py "hello"
  ./intent.py --language=id "cari tiket jakarta bali besok"
  ./intent.py --preload --language=en "find flights from jakarta to bali tomorrow"
"""

import sys
import argparse
from libs.intent_processor import IntentProcessor


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description='Multilingual Intent Processing CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  ./intent.py "hello"
  ./intent.py --language=id "cari tiket jakarta bali besok"
  ./intent.py --language=en "find flights from jakarta to bali tomorrow"
  ./intent.py --preload "cari penerbangan jakarta bali 2 orang besok"
        """
    )
    
    parser.add_argument('text', nargs='?', help='Text input yang akan diproses')
    parser.add_argument('--language', '-l', type=str, 
                       help='Specify language code (e.g., id, en, ja). If not specified, will auto-detect.')
    parser.add_argument('--preload', action='store_true',
                       help='Preload all models at startup for faster inference')
    parser.add_argument('--device', choices=['cpu', 'gpu', 'mps'], default='cpu',
                       help='Device to use for model inference (default: cpu)')
    
    args = parser.parse_args()
    
    if not args.text:
        parser.print_help()
        return
    
    try:
        # Initialize the intent processor
        processor = IntentProcessor(preload_models=args.preload, device=args.device)
        
        # Process the intent
        result = processor.process_intent(args.text, language=args.language)
        
        # Output the result as JSON
        print(processor.to_json(result))
        
    except ImportError as e:
        print(f"Error: Missing required libraries. {e}", file=sys.stderr)
        print("Please install required dependencies:", file=sys.stderr) 
        print("pip install transformers torch numpy", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
