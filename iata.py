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
  python iata.py --benchmark --language=id
  python iata.py --benchmark Jakarta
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
                       help='Run comprehensive benchmark tests')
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


def get_benchmark_test_cases():
    """Get predefined test cases for benchmarking."""
    return {
        'id': [
            # Indonesian test cases
            {'text': 'Jakarta', 'expected': 'JKTA', 'description': 'Jakarta city code'},
            {'text': 'Soekarno-Hatta', 'expected': 'CGK', 'description': 'Main Jakarta airport'},
            {'text': 'Halim Perdanakusuma', 'expected': 'HLP', 'description': 'Jakarta secondary airport'},
            {'text': 'Bandung', 'expected': 'BDO', 'description': 'Bandung city'},
            {'text': 'Surabaya', 'expected': 'SUB', 'description': 'Surabaya Juanda airport'},
            {'text': 'Yogyakarta', 'expected': 'JOG', 'description': 'Yogyakarta airport'},
            {'text': 'Medan', 'expected': 'MES', 'description': 'Medan Polonia airport'},
            {'text': 'Denpasar', 'expected': 'DPS', 'description': 'Bali Ngurah Rai airport'},
            {'text': 'Makassar', 'expected': 'UPG', 'description': 'Makassar Hasanuddin airport'},
            {'text': 'Balikpapan', 'expected': 'BPN', 'description': 'Balikpapan airport'},
        ],
        'ja': [
            # Japanese test cases
            {'text': 'ジャカルタ', 'expected': 'CGK', 'description': 'Jakarta in Japanese'},
            {'text': 'スラバヤ', 'expected': 'SUB', 'description': 'Surabaya in Japanese'},
            {'text': 'バリ', 'expected': 'DPS', 'description': 'Bali in Japanese'},
            {'text': 'ジョグジャカルタ', 'expected': 'JOG', 'description': 'Yogyakarta in Japanese'},
            {'text': 'メダン', 'expected': 'MES', 'description': 'Medan in Japanese'},
        ],
        'multilingual': [
            # Common international airports
            {'text': 'Jakarta International', 'expected': 'CGK', 'description': 'Jakarta international'},
            {'text': 'Surabaya Airport', 'expected': 'SUB', 'description': 'Surabaya airport'},
            {'text': 'Bali Airport', 'expected': 'DPS', 'description': 'Bali airport'},
            {'text': 'Yogya', 'expected': 'JOG', 'description': 'Yogyakarta short form'},
        ]
    }


def run_benchmark(predictor, language=None):
    """Run comprehensive benchmark tests."""
    test_cases = get_benchmark_test_cases()
    
    # Determine which test cases to use
    if language and language in test_cases:
        cases_to_run = {language: test_cases[language]}
    elif language:
        cases_to_run = {'multilingual': test_cases['multilingual']}
    else:
        cases_to_run = test_cases
    
    results = {
        'benchmark_summary': {
            'model': predictor.model_info.get('model', 'unknown'),
            'language': predictor.model_info.get('language'),
            'device': predictor.actual_device,
            'total_tests': 0,
            'passed': 0,
            'failed': 0,
            'accuracy': 0.0,
            'avg_confidence': 0.0,
            'avg_predict_time': 0.0,
            'total_time': 0.0
        },
        'test_results': [],
        'failed_tests': [],
        'model_info': predictor.model_info
    }
    
    import time
    benchmark_start = time.time()
    
    total_confidence = 0.0
    total_predict_time = 0.0
    
    for test_group, cases in cases_to_run.items():
        for case in cases:
            results['benchmark_summary']['total_tests'] += 1
            
            try:
                # Run prediction
                prediction = predictor.predict(case['text'], top_k=3)
                predicted_code = prediction['top_prediction']
                confidence = prediction['confidence']
                predict_time = prediction.get('predict_time', 0)
                
                # Check if prediction is correct
                is_correct = predicted_code == case['expected']
                
                # Check if expected is in top-3
                top_3_codes = [code for code, _ in prediction['top_k_predictions']]
                in_top_3 = case['expected'] in top_3_codes
                
                test_result = {
                    'text': case['text'],
                    'expected': case['expected'],
                    'predicted': predicted_code,
                    'confidence': confidence,
                    'predict_time': predict_time,
                    'correct': is_correct,
                    'in_top_3': in_top_3,
                    'description': case['description'],
                    'test_group': test_group,
                    'top_3_predictions': prediction['top_k_predictions']
                }
                
                results['test_results'].append(test_result)
                
                if is_correct:
                    results['benchmark_summary']['passed'] += 1
                else:
                    results['benchmark_summary']['failed'] += 1
                    results['failed_tests'].append(test_result)
                
                total_confidence += confidence
                total_predict_time += predict_time
                
            except Exception as e:
                test_result = {
                    'text': case['text'],
                    'expected': case['expected'],
                    'predicted': None,
                    'confidence': 0.0,
                    'predict_time': 0.0,
                    'correct': False,
                    'in_top_3': False,
                    'description': case['description'],
                    'test_group': test_group,
                    'error': str(e)
                }
                
                results['test_results'].append(test_result)
                results['failed_tests'].append(test_result)
                results['benchmark_summary']['failed'] += 1
    
    # Calculate summary statistics
    total_tests = results['benchmark_summary']['total_tests']
    if total_tests > 0:
        results['benchmark_summary']['accuracy'] = results['benchmark_summary']['passed'] / total_tests
        results['benchmark_summary']['avg_confidence'] = total_confidence / total_tests
        results['benchmark_summary']['avg_predict_time'] = total_predict_time / total_tests
    
    results['benchmark_summary']['total_time'] = time.time() - benchmark_start
    
    return results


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
    
    try:
        # Create predictor
        predictor = create_predictor(args)
        
        # Handle model info mode
        if args.model_info:
            handle_model_info(predictor)
            return
        
        # Handle benchmark mode
        if args.benchmark and not args.text:
            benchmark_results = run_benchmark(predictor, args.language)
            print(json.dumps(benchmark_results, indent=2, ensure_ascii=False))
            return
        
        # Check if text is provided for normal prediction
        if not args.text:
            parser.print_help()
            return
        
        # Perform normal prediction with optional metrics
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
