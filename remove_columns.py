#!/usr/bin/env python3
"""
Script to remove columns 'text', 'language', and 'country' from all CSV files in data/airports/
"""

import pandas as pd
import os
from pathlib import Path

def remove_columns_from_csv(file_path, columns_to_remove):
    """Remove specified columns from a CSV file."""
    try:
        # Read the CSV file
        df = pd.read_csv(file_path)
        
        print(f"Processing {file_path}")
        print(f"  Original columns: {list(df.columns)}")
        
        # Remove specified columns if they exist
        columns_removed = []
        for col in columns_to_remove:
            if col in df.columns:
                df = df.drop(columns=[col])
                columns_removed.append(col)
        
        print(f"  Removed columns: {columns_removed}")
        print(f"  Remaining columns: {list(df.columns)}")
        print(f"  Rows: {len(df)}")
        
        # Save the modified CSV back to the same file
        df.to_csv(file_path, index=False)
        print(f"  ✓ Successfully updated {file_path}\n")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error processing {file_path}: {e}\n")
        return False

def main():
    # Define the directory and columns to remove
    airports_dir = Path("data/airports")
    columns_to_remove = ['text', 'language', 'country']
    
    if not airports_dir.exists():
        print(f"Error: Directory {airports_dir} not found!")
        return
    
    # Find all CSV files
    csv_files = list(airports_dir.glob("*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {airports_dir}")
        return
    
    print(f"Found {len(csv_files)} CSV files in {airports_dir}")
    print(f"Columns to remove: {columns_to_remove}\n")
    
    # Process each CSV file
    successful = 0
    failed = 0
    
    for csv_file in csv_files:
        if remove_columns_from_csv(csv_file, columns_to_remove):
            successful += 1
        else:
            failed += 1
    
    print(f"Summary:")
    print(f"  Successfully processed: {successful} files")
    print(f"  Failed to process: {failed} files")
    print(f"  Total files: {len(csv_files)}")

if __name__ == "__main__":
    main()
