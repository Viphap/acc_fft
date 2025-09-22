import pandas as pd
import os
import numpy as np
from datetime import datetime, timedelta

def split_raw_data_to_10s_segments(raw_folder_path, output_folder_path, sampling_rate=200):
    """
    Split raw data files into 10-second segments.
    
    Args:
        raw_folder_path (str): Path to folder containing raw CSV files
        output_folder_path (str): Path to folder where 10s segments will be saved
        sampling_rate (int): Sampling rate in Hz (default: 200Hz)
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder_path, exist_ok=True)
    
    # Calculate number of samples per 10-second segment
    samples_per_10s = sampling_rate * 10  # 200Hz * 10s = 2000 samples
    
    # Process each CSV file in the raw folder
    for filename in os.listdir(raw_folder_path):
        if not filename.endswith('.csv'):
            continue
            
        file_path = os.path.join(raw_folder_path, filename)
        print(f"Processing: {filename}")
        
        try:
            # Read the raw data file
            df = pd.read_csv(file_path, skiprows=[1])
            
            # Store header information (first row contains column names)
            header = df.columns.tolist()
            
            # Get total number of data rows
            total_samples = len(df)
            
            # Calculate number of complete 10-second segments
            num_segments = total_samples // samples_per_10s
            
            print(f"  Total samples: {total_samples}")
            print(f"  Samples per 10s: {samples_per_10s}")
            print(f"  Complete 10s segments: {num_segments}")
            
            # Extract base timestamp from filename (assuming format like "2025-08-04_16-14-59.csv")
            base_filename = filename.replace('.csv', '')
            try:
                # Parse timestamp from filename
                base_time = datetime.strptime(base_filename.split("Acc__0_")[-1].split("_000000")[0], "%Y-%m-%d_%H-%M-%S")
            except ValueError:
                # If filename doesn't match expected format, use current time
                print(f"  Warning: Could not parse timestamp from filename {filename}, using current time")
                base_time = datetime.now()
            
            # Split data into 10-second segments
            line_to_add = '["%F %H:%M:%S"],[ mA],[ mA],[ mA],[ mA],[ mA],[ mA],[ mA],[ mA],[ mA],[ mA],[ mA],[ mA]\n'
            for segment_idx in range(num_segments):
                # Calculate start and end indices for this segment
                start_idx = segment_idx * samples_per_10s
                end_idx = start_idx + samples_per_10s
                
                # Extract segment data
                segment_data = df.iloc[start_idx:end_idx].copy()
                
                # Calculate timestamp for this segment (10s intervals)
                segment_time = base_time + timedelta(seconds=segment_idx * 10)
                
                # Create nested folder structure: year/month/day/hour/
                year = segment_time.strftime("%Y")
                month = segment_time.strftime("%m")
                day = segment_time.strftime("%d")
                hour = segment_time.strftime("%H")
                
                nested_folder = os.path.join(output_folder_path, year, month, day, hour)
                os.makedirs(nested_folder, exist_ok=True)
                
                # Create output filename with segment timestamp
                output_filename = segment_time.strftime("logger__0_%Y-%m-%d_%H-%M-%S.csv")
                output_path = os.path.join(nested_folder, output_filename)
                
                # Save segment with original headers
                segment_data.to_csv(output_path, index=False)
                with open(output_path, 'r') as f:
                    lines = f.readlines()
                    lines.insert(1, line_to_add)
                    with open(output_path, 'w') as f:
                        f.writelines(lines)
                
                print(f"  Saved segment {segment_idx + 1}/{num_segments}: {nested_folder}/{output_filename}")
                
        except Exception as e:
            print(f"  Error processing {filename}: {str(e)}")
            continue
    
    print(f"\nProcessing complete! Segments saved to: {output_folder_path}")

# Example usage
raw_folder = r"raw\2025"  # Folder containing raw CSV files
output_folder = "raw"  # Folder to save 10-second segments
sampling_rate = 200  # Hz

split_raw_data_to_10s_segments(raw_folder, output_folder, sampling_rate)