#!/usr/bin/env python3
"""
IATA Code Prediction CLI Tool

A focused command-line interface for predicting IATA airport codes from text.
Uses the IATAPredictor library for the core prediction functionality.

Usage: 
  python iata.py "text to predict"
  python iata.py --language=id "Jakarta"
  python iata.py --language=id --gpu "Jakarta"
  python iata.py --language=id --cpu "Jakarta"
"""

import sys
import json
import argparse
from pathlib import Path

# Add the current directory to Python path for importing libs
sys.path.insert(0, str(Path(__file__).parent))

try:
    from libs.iata_predictor import IATAPredictor
except ImportError as e:
    print(json.dumps({
        "error": f"Failed to import IATAPredictor library: {e}",
        "iata_code": None,
        "confidence": 0.0
    }))
    sys.exit(1)


def create_parser():
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        description='Predict IATA airport codes from text',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python iata.py 'Jakarta'
  python iata.py --language=id 'Bandara Soekarno-Hatta'
  python iata.py --language=id --gpu 'Jakarta'
  python iata.py --language=id --cpu 'Jakarta'
  python iata.py --language=id --benchmark 'Jakarta'
  python iata.py --top-k=5 'Jakarta airport'
        """
    )
    
    # Positional arguments
    parser.add_argument('text', nargs='?', help='Text to predict IATA code for')
    
    # Model selection
    parser.add_argument('--language', '-l', type=str, 
                       help='Language-specific model (e.g., id, en, zh-CN)')
    parser.add_argument('--model-path', type=str,
                       help='Custom model file path')
    parser.add_argument('--metadata-path', type=str,
                       help='Custom metadata file path')
    
    # Device selection
    parser.add_argument('--device', type=str, default='auto', 
                       choices=['auto', 'cpu', 'gpu', 'mps'],
                       help='Device to use: auto, cpu, gpu, mps (default: auto)')
    parser.add_argument('--gpu', action='store_const', const='gpu', dest='device',
                       help='Use GPU acceleration (same as --device=gpu)')
    parser.add_argument('--cpu', action='store_const', const='cpu', dest='device', 
                       help='Force CPU usage (same as --device=cpu)')
    parser.add_argument('--mps', action='store_const', const='mps', dest='device',
                       help='Use Apple Silicon GPU (same as --device=mps)')
    
    # Output options
    parser.add_argument('--top-k', type=int, default=1,
                       help='Number of top predictions to return (default: 1)')
    parser.add_argument('--benchmark', action='store_true',
                       help='Include performance metrics in output')
    parser.add_argument('--model-info', action='store_true',
                       help='Show model information and exit')
    parser.add_argument('--check-gpu', action='store_true',
                       help='Check GPU availability and exit')
    
    return parser


def handle_model_info(predictor):
    """Handle --model-info option."""
    model_info = predictor.get_model_info()
    gpu_info = predictor.is_gpu_available()
    
    output = {
        "model_info": model_info,
        "gpu_availability": gpu_info
    }
    
    print(json.dumps(output, indent=2))


def handle_gpu_check():
    """Handle --check-gpu option."""
    try:
        # Import the library modules to check GPU availability
        from libs.iata_predictor import CUML_AVAILABLE, TORCH_AVAILABLE
        
        torch = None
        if TORCH_AVAILABLE:
            import torch
        
        gpu_info = {
            'cuml_available': CUML_AVAILABLE,
            'torch_available': TORCH_AVAILABLE,
            'cuda_available': TORCH_AVAILABLE and torch.cuda.is_available() if TORCH_AVAILABLE else False,
            'mps_available': TORCH_AVAILABLE and torch.backends.mps.is_available() if TORCH_AVAILABLE else False
        }
        
        if TORCH_AVAILABLE and torch and torch.cuda.is_available():
            gpu_info['cuda_devices'] = torch.cuda.device_count()
            gpu_info['current_device'] = torch.cuda.current_device()
        
        print(json.dumps(gpu_info, indent=2))
        
    except Exception as e:
        print(json.dumps({
            "error": f"Failed to check GPU availability: {e}",
            "gpu_available": False
        }))


def create_predictor(args):
    """Create IATAPredictor instance based on command line arguments."""
    try:
        if args.model_path and args.metadata_path:
            return IATAPredictor(
                model_path=args.model_path, 
                metadata_path=args.metadata_path, 
                device=args.device
            )
        elif args.language:
            return IATAPredictor(language=args.language, device=args.device)
        else:
            return IATAPredictor(device=args.device)
    
    except Exception as e:
        raise RuntimeError(f"Failed to initialize predictor: {e}")


def predict_and_output(predictor, text, args):
    """Perform prediction and output results."""
    try:
        # Get prediction result
        result = predictor.predict(text, top_k=args.top_k)
        
        # Prepare JSON output
        json_output = {
            "iata_code": result['top_prediction'],
            "confidence": result['confidence']
        }
        
        # Add top-k predictions if requested
        if args.top_k > 1:
            json_output["top_predictions"] = [
                {"iata_code": code, "confidence": float(prob)} 
                for code, prob in result['top_k_predictions']
            ]
        
        # Add benchmark information if requested
        if args.benchmark:
            json_output.update({
                "device": predictor.actual_device,
                "load_time": predictor.model_info['load_time'],
                "predict_time": result.get('predict_time', 0),
                "model": predictor.model_info['model'],
                "num_classes": predictor.model_info['num_classes'],
                "language": predictor.model_info.get('language'),
                "model_accuracy": predictor.model_info.get('accuracy')
            })
            
            # Add fallback indicator if present
            if result.get('fallback'):
                json_output["fallback_mode"] = True
        
        print(json.dumps(json_output))
        
    except Exception as e:
        error_output = {
            "error": str(e),
            "iata_code": None,
            "confidence": 0.0
        }
        
        if args.benchmark:
            error_output.update({
                "device": "error",
                "load_time": 0,
                "predict_time": 0
            })
            
        print(json.dumps(error_output))
        sys.exit(1)


def main():
    """Main CLI function."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Handle special modes that don't require text input
    if args.check_gpu:
        handle_gpu_check()
        return
    
    # Check if text is provided for normal prediction
    if not args.text:
        parser.print_help()
        return
    
    try:
        # Create predictor
        predictor = create_predictor(args)
        
        # Handle model info mode
        if args.model_info:
            handle_model_info(predictor)
            return
        
        # Perform prediction
        predict_and_output(predictor, args.text, args)
        
    except Exception as e:
        error_output = {
            "error": str(e),
            "iata_code": None,
            "confidence": 0.0
        }
        
        if args.benchmark:
            error_output.update({
                "device": "error",
                "load_time": 0,
                "predict_time": 0
            })
            
        print(json.dumps(error_output))
        sys.exit(1)


if __name__ == "__main__":
    main()
