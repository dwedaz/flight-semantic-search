#!/usr/bin/env python3
"""
Redis Benchmark Tool

A sample Redis client that demonstrates key-value operations with benchmarking.
Includes performance metrics for GET operations and bulk operations.

Usage:
  python redis_benchmark.py --key DPS
  python redis_benchmark.py --key DPS --benchmark
  python redis_benchmark.py --benchmark --iterations 1000
"""

import redis
import time
import json
import argparse
import statistics
from typing import Dict, List, Optional, Any


class RedisBenchmark:
    """Redis client with benchmarking capabilities."""
    
    def __init__(self, host='localhost', port=6379, db=0, password=None):
        """Initialize Redis connection."""
        try:
            self.redis_client = redis.Redis(
                host=host,
                port=port,
                db=db,
                password=password,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5
            )
            # Test connection
            self.redis_client.ping()
            self.connected = True
        except (redis.ConnectionError, redis.TimeoutError) as e:
            self.connected = False
            self.error = str(e)
    
    def get_value(self, key: str) -> Dict[str, Any]:
        """Get value for a specific key with timing."""
        if not self.connected:
            return {
                "error": f"Redis connection failed: {self.error}",
                "key": key,
                "value": None,
                "get_time": 0.0,
                "exists": False
            }
        
        try:
            start_time = time.time()
            value = self.redis_client.get(key)
            get_time = time.time() - start_time
            
            return {
                "key": key,
                "value": value,
                "get_time": get_time,
                "exists": value is not None,
                "success": True
            }
        except Exception as e:
            return {
                "error": str(e),
                "key": key,
                "value": None,
                "get_time": 0.0,
                "exists": False,
                "success": False
            }
    
    def set_sample_data(self) -> Dict[str, Any]:
        """Set sample IATA code data for testing."""
        if not self.connected:
            return {"error": f"Redis connection failed: {self.error}"}
        
        sample_data = {
            "DPS": "Bali",
            "JKTA": "Jakarta",
            "CGK": "Jakarta Soekarno-Hatta",
            "HLP": "Jakarta Halim",
            "SUB": "Surabaya",
            "JOG": "Yogyakarta",
            "MES": "Medan", 
            "BDO": "Bandung",
            "UPG": "Makassar",
            "BPN": "Balikpapan",
            "PLM": "Palembang",
            "PDG": "Padang",
            "PKU": "Pekanbaru",
            "MDC": "Manado",
            "AMQ": "Ambon"
        }
        
        try:
            start_time = time.time()
            pipe = self.redis_client.pipeline()
            for key, value in sample_data.items():
                pipe.set(key, value)
            results = pipe.execute()
            total_time = time.time() - start_time
            
            return {
                "success": True,
                "keys_set": len(sample_data),
                "total_time": total_time,
                "avg_time_per_key": total_time / len(sample_data),
                "sample_data": sample_data
            }
        except Exception as e:
            return {
                "error": str(e),
                "success": False
            }
    
    def run_benchmark(self, iterations: int = 100, keys: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run comprehensive Redis GET benchmark."""
        if not self.connected:
            return {"error": f"Redis connection failed: {self.error}"}
        
        # Default test keys
        if keys is None:
            keys = ["DPS", "JKTA", "CGK", "SUB", "JOG", "NONEXISTENT"]
        
        results = {
            "benchmark_summary": {
                "iterations": iterations,
                "total_operations": iterations * len(keys),
                "keys_tested": keys,
                "total_time": 0.0,
                "avg_time_per_operation": 0.0,
                "operations_per_second": 0.0,
                "successful_operations": 0,
                "failed_operations": 0,
                "hit_rate": 0.0
            },
            "key_statistics": {},
            "performance_metrics": {
                "min_time": float('inf'),
                "max_time": 0.0,
                "median_time": 0.0,
                "p95_time": 0.0,
                "p99_time": 0.0
            },
            "detailed_results": []
        }
        
        all_times = []
        hits = 0
        
        print(f"Running Redis benchmark: {iterations} iterations × {len(keys)} keys = {iterations * len(keys)} operations")
        
        try:
            benchmark_start = time.time()
            
            for i in range(iterations):
                for key in keys:
                    result = self.get_value(key)
                    
                    # Track timing
                    get_time = result.get('get_time', 0)
                    all_times.append(get_time)
                    
                    # Track hits/misses
                    if result.get('exists', False):
                        hits += 1
                    
                    # Track success/failure
                    if result.get('success', False):
                        results["benchmark_summary"]["successful_operations"] += 1
                    else:
                        results["benchmark_summary"]["failed_operations"] += 1
                    
                    # Store detailed result (only for first iteration to avoid huge output)
                    if i == 0:
                        results["detailed_results"].append(result)
                    
                    # Update key statistics
                    if key not in results["key_statistics"]:
                        results["key_statistics"][key] = {
                            "times": [],
                            "hits": 0,
                            "misses": 0,
                            "avg_time": 0.0
                        }
                    
                    results["key_statistics"][key]["times"].append(get_time)
                    if result.get('exists', False):
                        results["key_statistics"][key]["hits"] += 1
                    else:
                        results["key_statistics"][key]["misses"] += 1
            
            total_time = time.time() - benchmark_start
            
            # Calculate summary statistics
            results["benchmark_summary"]["total_time"] = total_time
            results["benchmark_summary"]["avg_time_per_operation"] = total_time / (iterations * len(keys))
            results["benchmark_summary"]["operations_per_second"] = (iterations * len(keys)) / total_time
            results["benchmark_summary"]["hit_rate"] = hits / (iterations * len(keys))
            
            # Calculate performance percentiles
            if all_times:
                all_times.sort()
                results["performance_metrics"]["min_time"] = min(all_times)
                results["performance_metrics"]["max_time"] = max(all_times)
                results["performance_metrics"]["median_time"] = statistics.median(all_times)
                results["performance_metrics"]["p95_time"] = all_times[int(0.95 * len(all_times))]
                results["performance_metrics"]["p99_time"] = all_times[int(0.99 * len(all_times))]
            
            # Calculate per-key statistics
            for key, stats in results["key_statistics"].items():
                if stats["times"]:
                    stats["avg_time"] = statistics.mean(stats["times"])
                    stats["min_time"] = min(stats["times"])
                    stats["max_time"] = max(stats["times"])
                    # Remove detailed times to reduce output size
                    del stats["times"]
            
            return results
            
        except Exception as e:
            return {
                "error": str(e),
                "benchmark_summary": results["benchmark_summary"]
            }
    
    def info(self) -> Dict[str, Any]:
        """Get Redis server information."""
        if not self.connected:
            return {"error": f"Redis connection failed: {self.error}"}
        
        try:
            info = self.redis_client.info()
            return {
                "redis_version": info.get('redis_version'),
                "redis_mode": info.get('redis_mode'),
                "connected_clients": info.get('connected_clients'),
                "used_memory_human": info.get('used_memory_human'),
                "total_connections_received": info.get('total_connections_received'),
                "total_commands_processed": info.get('total_commands_processed'),
                "keyspace": {db: info.get(f'db{db}', {}) for db in range(16) if f'db{db}' in info}
            }
        except Exception as e:
            return {"error": str(e)}


def create_parser():
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        description='Redis client with benchmarking capabilities',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python redis_benchmark.py --key DPS
  python redis_benchmark.py --key DPS --benchmark
  python redis_benchmark.py --benchmark --iterations 1000
  python redis_benchmark.py --setup-sample-data
  python redis_benchmark.py --info
        """
    )
    
    # Redis connection options
    parser.add_argument('--host', default='localhost', help='Redis host (default: localhost)')
    parser.add_argument('--port', type=int, default=6379, help='Redis port (default: 6379)')
    parser.add_argument('--db', type=int, default=0, help='Redis database number (default: 0)')
    parser.add_argument('--password', help='Redis password')
    
    # Operation options
    parser.add_argument('--key', help='Get value for specific key')
    parser.add_argument('--benchmark', action='store_true', help='Run benchmark tests')
    parser.add_argument('--iterations', type=int, default=100, help='Number of benchmark iterations (default: 100)')
    parser.add_argument('--keys', nargs='+', help='Custom keys for benchmark (default: DPS, JKTA, CGK, SUB, JOG, NONEXISTENT)')
    
    # Utility options
    parser.add_argument('--setup-sample-data', action='store_true', help='Set up sample IATA code data')
    parser.add_argument('--info', action='store_true', help='Show Redis server information')
    
    return parser


def main():
    """Main function."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Create Redis client
    redis_bench = RedisBenchmark(
        host=args.host,
        port=args.port,
        db=args.db,
        password=args.password
    )
    
    # Handle info request
    if args.info:
        info_result = redis_bench.info()
        print(json.dumps(info_result, indent=2))
        return
    
    # Handle sample data setup
    if args.setup_sample_data:
        setup_result = redis_bench.set_sample_data()
        print(json.dumps(setup_result, indent=2))
        return
    
    # Handle single key get
    if args.key and not args.benchmark:
        result = redis_bench.get_value(args.key)
        print(json.dumps(result, indent=2))
        return
    
    # Handle benchmark mode
    if args.benchmark:
        # Use custom keys if provided, otherwise default keys
        test_keys = args.keys if args.keys else ["DPS", "JKTA", "CGK", "SUB", "JOG", "NONEXISTENT"]
        
        # If a specific key was provided, include it in benchmark
        if args.key and args.key not in test_keys:
            test_keys.append(args.key)
        
        benchmark_result = redis_bench.run_benchmark(
            iterations=args.iterations,
            keys=test_keys
        )
        print(json.dumps(benchmark_result, indent=2))
        return
    
    # Default: show help
    parser.print_help()


if __name__ == "__main__":
    main()
