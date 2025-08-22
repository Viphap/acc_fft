import json
import os
import re
from datetime import datetime, timedelta
import glob

import matplotlib.pyplot as plt
import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd
from scipy.interpolate import UnivariateSpline

os.environ["ACC_PROJECT_DIR"] = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/"

class FFT:
    def __init__(self, data_dir, n_files=90, n_batches=1):
        """
        Initialize FFT system for acquisition data.
        
        Args:
            data_dir (str): Root directory containing year/month/day/hour folder structure
            n_files (int): Number of files to merge into each segment (default: 90)
            n_batches (int): Number of segment batches to process per run (default: 1)
        
        Tracking System:
        - segment_tracking.txt: Tracks processed segment files
        - raw_csv_tracking.txt: Tracks the latest raw CSV file (10s data) processed
        - This allows the system to efficiently process only new data
        """
        self.data_dir = data_dir
        self.n_files = n_files
        self.n_batches = n_batches
        
        self.output_dir = os.path.dirname(data_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.segment_dir = os.path.join(self.output_dir, "segment")
        os.makedirs(self.segment_dir, exist_ok=True)
        
        self.tracking_file = os.path.join(self.output_dir, "tracking.txt")
        # Latest processed segment CSV (single-line lightweight tracking)
        self.latest_segment_processed = self._load_latest_segment_tracking()
        # Backward-compat attribute used by get_tracking_status
        self.processed_segments = [self.latest_segment_processed] if self.latest_segment_processed else []
        
        self.latest_raw_csv_processed = self._load_raw_tracking()
        
        # Tracks segment filenames created during the most recent call to process_new_segments
        self.segments_created_in_last_run = []
    
    def _round_timestamp_to_15min(self, timestamp):
        """
        Round a timestamp to the nearest 15-minute interval.
        
        Args:
            timestamp (datetime): The timestamp to round
            
        Returns:
            datetime: Timestamp rounded to 15-minute interval
        """
        # Get the minute component
        minute = timestamp.minute
        
        # Calculate which 15-minute interval this falls into
        interval = minute // 15
        
        # Calculate the rounded minute (0, 15, 30, or 45)
        rounded_minute = interval * 15
        
        # Create new timestamp with rounded minute, zero seconds and microseconds
        rounded_timestamp = timestamp.replace(
            minute=rounded_minute,
            second=0,
            microsecond=0
        )
        
        return rounded_timestamp
        
    def _load_latest_segment_tracking(self):
        """Load latest processed segment filename from single-line tracking.txt."""
        try:
            if os.path.exists(self.tracking_file):
                with open(self.tracking_file, 'r') as f:
                    line = f.readline().strip()
                if line:
                    print(f"📋 Loaded latest processed segment from tracking.txt: {line}")
                    return line
            else:
                print("📋 No tracking file found. Starting fresh.")
            return None
        except Exception as e:
            print(f"❌ Error loading tracking file: {e}")
            return None
    
    def _save_latest_segment_tracking(self, segment_name):
        """Overwrite tracking.txt with the latest processed segment CSV filename (single line)."""
        try:
            with open(self.tracking_file, 'w') as f:
                f.write(f"{segment_name}\n")
            self.latest_segment_processed = segment_name
            print(f"📝 Saved latest processed segment to tracking.txt: {segment_name}")
        except Exception as e:
            print(f"❌ Error saving latest segment tracking: {e}")
    
    def _load_raw_tracking(self):
        """Load tracking information for latest raw CSV file processed from control.json."""
        try:
            if os.path.exists("control.json"):
                with open("control.json", 'r') as f:
                    control_data = json.load(f)
                    tracking_info = control_data.get('tracking', {})
                    latest_file = tracking_info.get('latest_raw_csv_processed', None)
                    if latest_file:
                        print(f"📋 Loaded latest processed file from control.json: {latest_file}")
                    return latest_file
            else:
                print("📋 No control.json file found. Starting fresh.")
                return None
        except Exception as e:
            print(f"❌ Error loading tracking from control.json: {e}")
            return None
    
    def _save_raw_tracking(self, latest_file):
        """Save tracking information for latest raw CSV file processed to control.json."""
        try:
            # Read existing control.json
            if os.path.exists("control.json"):
                with open("control.json", 'r') as f:
                    control_data = json.load(f)
            else:
                control_data = {}
            
            # Initialize tracking section if it doesn't exist
            if 'tracking' not in control_data:
                control_data['tracking'] = {}
            
            # Update tracking information
            control_data['tracking']['latest_raw_csv_processed'] = latest_file
            control_data['tracking']['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            control_data['tracking']['description'] = 'Latest raw CSV file processed by FFT system'
            
            # Save updated control.json
            with open("control.json", 'w') as f:
                json.dump(control_data, f, indent=4)
            print(f"📝 Saved raw CSV tracking to control.json: {latest_file}")
        except Exception as e:
            print(f"❌ Error saving tracking to control.json: {e}")
    
    def reset_raw_tracking(self):
        """Reset the raw CSV tracking to start from the beginning."""
        try:
            # Read existing control.json
            if os.path.exists("control.json"):
                with open("control.json", 'r') as f:
                    control_data = json.load(f)
                
                # Remove tracking information
                if 'tracking' in control_data:
                    control_data['tracking'].pop('latest_raw_csv_processed', None)
                    control_data['tracking'].pop('last_updated', None)
                    control_data['tracking'].pop('description', None)
                
                # Save updated control.json
                with open("control.json", 'w') as f:
                    json.dump(control_data, f, indent=4)
            
            self.latest_raw_csv_processed = None
            print("🔄 Raw CSV tracking has been reset. Next run will process all available files.")
        except Exception as e:
            print(f"❌ Error resetting tracking in control.json: {e}")
    
    def get_tracking_status(self):
        """Get the current tracking status."""
        # Get additional info from control.json tracking section
        raw_tracking_info = {}
        if os.path.exists("control.json"):
            try:
                with open("control.json", 'r') as f:
                    control_data = json.load(f)
                    tracking_info = control_data.get('tracking', {})
                    raw_tracking_info = {
                        'last_updated': tracking_info.get('last_updated', 'Unknown'),
                        'description': tracking_info.get('description', 'No description')
                    }
            except Exception as e:
                raw_tracking_info = {'error': f'Failed to read control.json: {e}'}
        
        status = {
            'segment_tracking_file': self.tracking_file,
            'raw_csv_tracking_source': 'control.json',
            'processed_segments_count': len(self.processed_segments),
            'latest_segment_processed': self.latest_segment_processed,
            'latest_raw_csv_processed': self.latest_raw_csv_processed,
            'raw_tracking_info': raw_tracking_info,
            'output_directory': self.output_dir,
            'segment_directory': self.segment_dir
        }
        return status
    
    def set_raw_tracking(self, filename, description=None):
        """Set the raw CSV tracking to a specific filename."""
        if not filename:
            print("❌ Invalid filename provided.")
            return False
        
        # Verify the file exists in the data directory
        all_files = self._get_all_csv_files()
        file_exists = any(os.path.basename(f) == filename for f in all_files)
        
        if not file_exists:
            print(f"⚠️ Warning: File '{filename}' not found in data directory.")
            print("Setting tracking anyway, but this may cause issues.")
        
        # Save with custom description if provided
        if description:
            try:
                # Read existing control.json
                if os.path.exists("control.json"):
                    with open("control.json", 'r') as f:
                        control_data = json.load(f)
                else:
                    control_data = {}
                
                # Initialize tracking section if it doesn't exist
                if 'tracking' not in control_data:
                    control_data['tracking'] = {}
                
                # Update tracking information with custom description
                control_data['tracking']['latest_raw_csv_processed'] = filename
                control_data['tracking']['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                control_data['tracking']['description'] = description
                
                # Save updated control.json
                with open("control.json", 'w') as f:
                    json.dump(control_data, f, indent=4)
                print(f"📝 Saved raw CSV tracking to control.json with custom description: {filename}")
            except Exception as e:
                print(f"❌ Error saving tracking to control.json: {e}")
                return False
        else:
            self._save_raw_tracking(filename)
        
        self.latest_raw_csv_processed = filename
        print(f"✅ Raw CSV tracking set to: {filename}")
        return True
    
    def preview_processing(self):
        """Preview what files will be processed in the next run."""
        new_files = self._get_new_csv_files()
        
        if not new_files:
            print("📋 No new files to process.")
            return
        
        print(f"📋 Preview: {len(new_files)} new files will be processed:")
        print(f"   From: {os.path.basename(new_files[0])}")
        print(f"   To: {os.path.basename(new_files[-1])}")
        
        # Show time range
        if new_files:
            first_timestamp = self._extract_timestamp_from_filename(new_files[0])
            last_timestamp = self._extract_timestamp_from_filename(new_files[-1])
            if first_timestamp and last_timestamp:
                print(f"   Time range: {first_timestamp} to {last_timestamp}")
        
        # Estimate segments with validation
        print(f"   Files per segment: {self.n_files}")
        print(f"   Expected files per segment: {self.n_files}")
        
        estimated_segments = self._group_files_by_segments(new_files)
        print(f"   Valid segments: {len(estimated_segments)}")
        
        # Show segment details
        for i, segment in enumerate(estimated_segments):
            print(f"     Segment {i+1}: {len(segment['files'])} files ({segment['start_time']} to {segment['end_time']})")
        
        print()
    
    def _get_all_csv_files(self):
        """Get all CSV files from the year/month/day/hour folder structure."""
        pattern = os.path.join(self.data_dir, "*", "*", "*", "*", "*.csv")
        files = glob.glob(pattern)
        print(f"🔍 Searching for CSV files with pattern: {pattern}")
        print(f"📁 Data directory: {self.data_dir}")
        print(f"📄 Found {len(files)} CSV files")
        if files:
            print(f"   First file: {os.path.basename(files[0])}")
            print(f"   Last file: {os.path.basename(files[-1])}")
        return sorted(files)
    
    def _get_new_csv_files(self):
        """Get only new CSV files that haven't been processed yet."""
        all_files = self._get_all_csv_files()
        
        if not all_files:
            return []
        
        # If no tracking exists, start from the beginning
        if self.latest_raw_csv_processed is None:
            print("No previous tracking found. Starting from the first available file.")
            return all_files
        
        # Find the index of the last processed file
        try:
            last_processed_index = -1
            for i, file in enumerate(all_files):
                if os.path.basename(file) == self.latest_raw_csv_processed:
                    last_processed_index = i
                    break
            
            if last_processed_index == -1:
                print(f"Warning: Last processed file '{self.latest_raw_csv_processed}' not found in current file list.")
                print("Starting from the first available file.")
                return all_files
            
            # Return only files after the last processed one
            new_files = all_files[last_processed_index + 1:]
            if new_files:
                print(f"Found {len(new_files)} new CSV files to process (after {self.latest_raw_csv_processed})")
            else:
                print("No new CSV files found to process.")
            
            return new_files
            
        except Exception as e:
            print(f"Error determining new files: {e}")
            print("Starting from the first available file.")
            return all_files
    
    def _extract_timestamp_from_filename(self, filepath):
        """Extract timestamp from acquisition filename format."""
        filename = os.path.basename(filepath)
        # Format: daq_data_YYYYMMDD_HHMMSS.csv
        pattern = r'daq_data_(\d{8}_\d{6})\.csv'
        match = re.search(pattern, filename)
        if match:
            timestamp_str = match.group(1)
            timestamp = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S')
            return timestamp
        return None
    
    def _extract_timestamp_from_filename_rounded(self, filepath):
        """Extract timestamp from acquisition filename format and round to 15-minute interval."""
        filename = os.path.basename(filepath)
        # Format: daq_data_YYYYMMDD_HHMMSS.csv
        pattern = r'daq_data_(\d{8}_\d{6})\.csv'
        match = re.search(pattern, filename)
        if match:
            timestamp_str = match.group(1)
            timestamp = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S')
            # Round to 15-minute interval
            # return self._round_timestamp_to_15min(timestamp)
            return timestamp
        return None
    
    def _group_files_by_segments(self, files):
        """Group files into segments based on n_files."""
        if not files:
            return []
        
        segments = []
        current_segment = []
        current_segment_start = None
        
        # Use n_files parameter for segment validation
        expected_files_per_segment = self.n_files
        
        print(f"📊 Segment validation: expecting {expected_files_per_segment} files per segment")
        
        for file in files:
            timestamp = self._extract_timestamp_from_filename_rounded(file)
            if timestamp is None:
                continue
                
            # Start new segment if this is the first file
            if current_segment_start is None:
                current_segment_start = timestamp
                current_segment = [file]
            else:
                # Add file to current segment
                current_segment.append(file)
                
                # Check if current segment has enough files
                if len(current_segment) >= expected_files_per_segment:
                    segments.append({
                        'files': current_segment,
                        'start_time': current_segment_start,
                        'end_time': self._extract_timestamp_from_filename_rounded(current_segment[-1])
                    })
                    print(f"   ✅ Created segment with {len(current_segment)} files (expected: {expected_files_per_segment})")
                    
                    # Start new segment
                    current_segment = []
                    current_segment_start = None
        
        # Check if the last segment has enough files
        if current_segment:
            if len(current_segment) >= expected_files_per_segment:
                segments.append({
                    'files': current_segment,
                    'start_time': current_segment_start,
                    'end_time': self._extract_timestamp_from_filename_rounded(current_segment[-1])
                })
                print(f"   ✅ Created final segment with {len(current_segment)} files (expected: {expected_files_per_segment})")
            else:
                print(f"   ⚠️ Skipping incomplete final segment with {len(current_segment)} files (expected: {expected_files_per_segment})")
                print(f"      Time range: {current_segment_start} to {self._extract_timestamp_from_filename_rounded(current_segment[-1])}")
        
        print(f"📊 Segment grouping complete: {len(segments)} valid segments created")
        return segments
    
    def _get_unprocessed_segments(self):
        """Get segments that haven't been processed yet."""
        # Get only new CSV files that haven't been processed yet
        new_files = self._get_new_csv_files()
        
        if not new_files:
            return []
        
        # Group the new files into segments
        new_segments = self._group_files_by_segments(new_files)
        
        # Build the ordered list of all segment filenames (sorted as created)
        all_segment_names = []
        for segment in new_segments:
            last_file_timestamp = self._extract_timestamp_from_filename(segment['files'][-1])
            segment_name = f"{last_file_timestamp.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
            all_segment_names.append(segment_name)
        
        # If we have a latest processed segment, slice after it
        if self.latest_segment_processed and self.latest_segment_processed in all_segment_names:
            last_idx = all_segment_names.index(self.latest_segment_processed)
            new_segments = new_segments[last_idx + 1:]
            print(f"📌 Latest processed segment index: {last_idx}. Will process {len(new_segments)} newer segment(s).")
        else:
            if self.latest_segment_processed:
                print(f"⚠️ Latest processed segment '{self.latest_segment_processed}' not found among current segments. Processing all {len(new_segments)} segment(s).")
            else:
                print(f"ℹ️ No latest segment in tracking. Processing all {len(new_segments)} segment(s).")
        
        return new_segments
    
    def process_new_segments(self):
        """Process new segments from the acquisition data."""
        unprocessed_segments = self._get_unprocessed_segments()
        
        if not unprocessed_segments:
            print("No new segments to process.")
            return []
        
        print(f"Found {len(unprocessed_segments)} unprocessed segments")
        
        # Limit number of segments to process based on n_batches
        if self.n_batches > 0:
            max_segments_to_process = self.n_batches
            if len(unprocessed_segments) > max_segments_to_process:
                unprocessed_segments = unprocessed_segments[:max_segments_to_process]
                print(f"Processing {len(unprocessed_segments)} segments (limited by n_batches={self.n_batches})")
            else:
                print(f"Processing {len(unprocessed_segments)} segments (all available)")
        
        processed_segment_names = []
        latest_raw_file_processed = self.latest_raw_csv_processed
        # reset the list for this run
        self.segments_created_in_last_run = []
        
        for i, segment in enumerate(unprocessed_segments):
            print(f"\n=== Processing Segment {i+1}/{len(unprocessed_segments)} ===")
            print(f"Time range: {segment['start_time']} to {segment['end_time']}")
            print(f"Files: {len(segment['files'])}")
            
            # Create segment file - use timestamp from last merged file in the format YYYY-MM-DD_HH-MM-SS
            last_file_timestamp = self._extract_timestamp_from_filename(segment['files'][-1])
            segment_name = f"{last_file_timestamp.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
            segment_filepath = os.path.join(self.segment_dir, segment_name)
            
            # Merge files into segment
            self._merge_files_to_segment(segment['files'], segment_filepath)
            
            # Mark processed segment and update tracking
            self._save_latest_segment_tracking(segment_name)
            processed_segment_names.append(segment_name)
            
            # Track the latest raw CSV file processed across all segments
            if segment['files']:
                latest_file_in_segment = os.path.basename(segment['files'][-1])
                if latest_raw_file_processed is None or latest_file_in_segment > latest_raw_file_processed:
                    latest_raw_file_processed = latest_file_in_segment
            
            print(f"✅ Created segment: {segment_name}")
            # remember for compute_fft batching
            self.segments_created_in_last_run.append(segment_name)
        
        # Update the raw CSV tracking
        if latest_raw_file_processed and latest_raw_file_processed != self.latest_raw_csv_processed:
            self._save_raw_tracking(latest_raw_file_processed)
            self.latest_raw_csv_processed = latest_raw_file_processed
            print(f"📝 Updated raw CSV tracking to: {latest_raw_file_processed}")
        
        return processed_segment_names
    
    def _merge_files_to_segment(self, files, output_filepath):
        """Merge multiple CSV files into a single segment file."""
        segment_data_list = []
        
        print(f"   🔍 Attempting to merge {len(files)} files to: {output_filepath}")
        
        for file in files:
            try:
                # Read CSV file (acquisition format has header)
                data = pd.read_csv(file)
                segment_data_list.append(data)
                print(f"   📄 Read {len(data)} rows from {os.path.basename(file)}")
            except Exception as e:
                print(f"   ❌ Error reading {file}: {e}")
                continue
        
        if segment_data_list:
            # Concatenate all data
            concatenated_data = pd.concat(segment_data_list, ignore_index=True)
            
            # Sort by timestamp
            if 'TIMESTAMP' in concatenated_data.columns:
                concatenated_data['TIMESTAMP'] = pd.to_datetime(concatenated_data['TIMESTAMP'])
                concatenated_data = concatenated_data.sort_values('TIMESTAMP')
                concatenated_data.set_index('TIMESTAMP', inplace=True)
            
            # Save segment file
            try:
                concatenated_data.to_csv(output_filepath)
                print(f"   💾 Saved {len(concatenated_data)} rows to {os.path.basename(output_filepath)}")
                print(f"   📁 File saved at: {output_filepath}")
                
                # Verify file was created
                if os.path.exists(output_filepath):
                    file_size = os.path.getsize(output_filepath)
                    print(f"   ✅ File verified: {os.path.basename(output_filepath)} ({file_size} bytes)")
                else:
                    print(f"   ❌ File was not created: {output_filepath}")
            except Exception as e:
                print(f"   ❌ Error saving segment file: {e}")
        else:
            print(f"   ⚠️ No valid data found for segment")
    
    def fit_trend(self, y, smoothing_factor=None, outlier_sigma=1.5, return_cleaned=True, max_threshold=None):
        y = np.asarray(y)
        x = np.arange(len(y))

        if smoothing_factor is None:
            smoothing_factor = len(y) * 0.1

        # Fit trend using UnivariateSpline
        spline = UnivariateSpline(x, y, s=smoothing_factor)
        trend = spline(x)

        # Compute residuals and identify outliers
        residuals = y - trend
        std_dev = np.std(residuals)
        outliers = np.abs(residuals) > outlier_sigma * std_dev

        # Apply optional maximum threshold filter
        if max_threshold is not None:
            outliers |= y > max_threshold

        # Calculate correlation coefficient
        correlation = np.corrcoef(y, trend)[0, 1]

        y_cleaned = y.copy()
        y_cleaned[outliers] = trend[outliers]

        return y_cleaned if return_cleaned else (trend, correlation, outliers)

    def compute_fft(
        self,
        sampling_rate=100,
        freq_min=0.5,
        freq_max=1.0,
        output_a="output_a.csv",
        output_f="output_f.csv",
        save_plots=True,
        reprocess_all=False,
    ):
        """
        Compute FFT analysis on segment files.

        Args:
            sampling_rate (int): Sampling rate in Hz (default: 100)
            freq_min (float): Minimum frequency to analyze (default: 0.5 Hz)
            freq_max (float): Maximum frequency to analyze (default: 1.0 Hz)
            output_a (str): Output CSV file path for amplitudes (default: "output_a.csv")
            output_f (str): Output CSV file path for frequencies (default: "output_f.csv")
            save_plots (bool): Whether to save plots to plots folder (default: True)
            reprocess_all (bool): Whether to reprocess all data in segment folder (default: False)
        """
        if not os.path.exists(self.segment_dir):
            print("No segment directory found. Run process_new_segments() first.")
            return None

        # Get all CSV files in segment directory
        all_csv_files = [f for f in os.listdir(self.segment_dir) if f.endswith(".csv")]
        all_csv_files.sort()

        if not all_csv_files:
            print("No CSV files found in segment directory.")
            return None

        # Determine which files to process based on reprocess_all flag
        if reprocess_all:
            # Process all files
            files_to_process = all_csv_files
            print("Processing all segment files (will append to existing output files)")
        else:
            # Process all segments created in this run if available (batches)
            if getattr(self, 'segments_created_in_last_run', None):
                files_to_process = [f for f in all_csv_files if f in self.segments_created_in_last_run]
                if not files_to_process:
                    files_to_process = [all_csv_files[-1]]
                    print(f"Processing only the latest segment file: {files_to_process[0]}")
                else:
                    print(f"Processing {len(files_to_process)} segment file(s) created in this run")
            else:
                # Fallback to latest only
                files_to_process = [all_csv_files[-1]]
                print(f"Processing only the latest segment file: {files_to_process[0]}")

        # Initialize a dictionary to store the results
        fft_results = {}

        print(f"Processing {len(files_to_process)} segment file(s) for FFT analysis...")

        # Process each CSV file
        for filename in files_to_process:
            file_path = os.path.join(self.segment_dir, filename)

            print(f"Processing file: {filename}")

            try:
                data = pd.read_csv(file_path)
            except Exception as e:
                print(f"❌ Failed to read {filename}: {e}")
                continue

            # Set the first column as index (timestamp)
            if data.shape[1] < 2:
                print(f"⚠️ File {filename} has too few columns, skipping.")
                fft_results[filename] = {}
                continue

            # Set the first column as index
            data.set_index(data.columns[0], inplace=True)

            # Store results per file
            fft_results[filename] = {}
            valid_column_count = 0

            for column in data.columns:
                numeric_signal = pd.to_numeric(data[column], errors="coerce").dropna()

                if len(numeric_signal) == 0:
                    print(f"   ⛔ Skipping column '{column}' (no valid numeric data).")
                    continue

                signal = numeric_signal.values
                detrended_signal = signal - np.mean(signal)

                n = len(detrended_signal)
                fft_result = np.fft.fft(detrended_signal)
                freq = np.fft.fftfreq(n, d=1 / sampling_rate)[: n // 2]

                amplitudes = np.abs(fft_result)[: n // 2] / n

                # Skip DC component (0 Hz) for all columns
                freq_no_dc = freq[1:]  # Skip DC component (0 Hz)
                amplitudes_no_dc = amplitudes[1:]  # Skip DC component
                
                # Filter frequencies and corresponding amplitudes between freq_min and freq_max
                # Only apply frequency filtering to specific columns
                if "Current_(mA)_ai" in column:
                    mask = (freq_no_dc >= freq_min) & (freq_no_dc <= freq_max)
                    filtered_freq = freq_no_dc[mask]
                    filtered_amplitudes = amplitudes_no_dc[mask]
                    print(f"   🔍 Mode filtering for {column}: {freq_min}-{freq_max} Hz, found {len(filtered_freq)} frequencies")
                else:
                    # For other columns, find native peak frequency (already DC-free)
                    filtered_freq = freq_no_dc
                    filtered_amplitudes = amplitudes_no_dc
                    print(f"   🔍 No mode filtering for {column}: using full spectrum ({len(filtered_freq)} frequencies)")

                # Find the maximum amplitude and its corresponding frequency in the filtered range
                if len(filtered_amplitudes) > 0:
                    max_amplitude_idx = np.argmax(filtered_amplitudes)
                    max_frequency = filtered_freq[max_amplitude_idx]
                    max_amplitude = filtered_amplitudes[max_amplitude_idx]
                    print(f"   📍 Peak found for {column}: {max_frequency:.3f} Hz, Amp: {max_amplitude:.6f}")
                else:
                    print(f"   ⚠️ No valid frequencies found for {column} in range {freq_min}-{freq_max} Hz")
                    max_frequency = 0
                    max_amplitude = 0

                fft_results[filename][column + "_freq"] = max_frequency
                fft_results[filename][column + "_amp"] = max_amplitude
                valid_column_count += 1

                # Create and save frequency vs amplitude plot if requested
                if save_plots:
                    # Create plots directory if it doesn't exist (in output directory)
                    plots_dir = os.path.join(self.output_dir, "plots")
                    os.makedirs(plots_dir, exist_ok=True)

                    # Create plot filename (remove .csv extension and clean up)
                    plot_filename = (
                        filename.replace(".csv", "").replace(" ", "_").replace(":", "-")
                    )
                    plot_path = os.path.join(
                        plots_dir, f"freq_amp_{plot_filename}_{column}.png"
                    )

                    # Create frequency vs amplitude plot showing filtered range and peaks
                    plt.figure(figsize=(12, 8))
                    
                    # Find overall segment peak (from entire spectrum)
                    overall_peak_idx = np.argmax(amplitudes_no_dc)
                    overall_peak_freq = freq_no_dc[overall_peak_idx]
                    overall_peak_amp = amplitudes_no_dc[overall_peak_idx]
                    
                    # Plot complete frequency spectrum (visible gray background)
                    plt.plot(freq_no_dc, amplitudes_no_dc, color="gray", linewidth=1.5, alpha=0.8, label="Full Spectrum")
                    
                    # Highlight the frequency range for this mode
                    if "Current_(mA)_ai" in column:
                        # Show filtered range prominently
                        mask = (freq_no_dc >= freq_min) & (freq_no_dc <= freq_max)
                        plt.plot(freq_no_dc[mask], amplitudes_no_dc[mask], "b-", linewidth=3, alpha=0.8, 
                                label=f"Mode Range ({freq_min}-{freq_max} Hz)")
                        plt.scatter(freq_no_dc[mask], amplitudes_no_dc[mask], c="blue", s=30, alpha=0.8)
                        
                        # Add vertical lines to show the filter boundaries
                        plt.axvline(x=freq_min, color='blue', linestyle=':', linewidth=1, alpha=0.7, label=f'Range: {freq_min}-{freq_max} Hz')
                        plt.axvline(x=freq_max, color='blue', linestyle=':', linewidth=1, alpha=0.7)
                        
                        # Highlight the peak within the filtered range
                        plt.scatter(max_frequency, max_amplitude, c="red", s=100, zorder=5, 
                                  label=f'Peak: {max_frequency:.3f} Hz, {max_amplitude:.6f}')
                    else:
                        # For non-filtered columns, just highlight the overall peak
                        plt.scatter(overall_peak_freq, overall_peak_amp, c="red", s=100, zorder=5, 
                                  label=f'Peak: {overall_peak_freq:.3f} Hz, {overall_peak_amp:.6f}')
                    
                    plt.xlabel("Frequency (Hz)")
                    plt.ylabel("Amplitude")
                    plt.title(f"FFT Analysis: {column} - {plot_filename}")
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
                    plt.close()
                    print(f"   📊 Saved plot: {plot_path}")

            print(f"✅ Processed {valid_column_count} valid columns from {filename}")

        # Convert results to DataFrame and save to CSV files
        print(f"📊 Converting {len(fft_results)} FFT results to CSV files...")
        if fft_results:
            # Create DataFrames for frequencies and amplitudes
            freq_data = {}
            amp_data = {}

            for filename, results in fft_results.items():
                print(f"   📄 Processing results from {filename}: {len(results)} columns")
                # Extract timestamp from filename for indexing
                timestamp_str = filename.replace(".csv", "")
                try:
                    # Parse the timestamp from segment filename (new format: YYYY-MM-DD_HH-MM-SS)
                    timestamp = datetime.strptime(timestamp_str, "%Y-%m-%d_%H-%M-%S")
                    # Round to 15-minute interval
                    timestamp = self._round_timestamp_to_15min(timestamp)
                except:
                    # Fallback to old format if new format fails
                    try:
                        start_time_str = timestamp_str.split("_")[0:2]  # YYYYMMDD_HHMMSS
                        timestamp = datetime.strptime("_".join(start_time_str), "%Y%m%d_%H%M%S")
                        timestamp = self._round_timestamp_to_15min(timestamp)
                    except:
                        timestamp = datetime.now()  # Final fallback

                for key, value in results.items():
                    if key.endswith("_freq"):
                        column_name = key.replace("_freq", "")
                        if column_name not in freq_data:
                            freq_data[column_name] = {}
                        freq_data[column_name][timestamp] = value
                        print(f"      📈 Added frequency data for {column_name}: {value:.6f} Hz at {timestamp}")
                    elif key.endswith("_amp"):
                        column_name = key.replace("_amp", "")
                        if column_name not in amp_data:
                            amp_data[column_name] = {}
                        amp_data[column_name][timestamp] = value
                        print(f"      📊 Added amplitude data for {column_name}: {value:.6f} at {timestamp}")

            # Create and save frequency DataFrame
            print(f"📊 Frequency data summary: {len(freq_data)} columns")
            if freq_data:
                # Keep DateTimeIndex during combination; format only when saving
                df_freq = pd.DataFrame(freq_data)
                df_freq.index.name = "Timestamp"
                
                try:
                    if os.path.exists(output_f):
                        existing_df = pd.read_csv(output_f, index_col=0)
                        existing_df.index = pd.to_datetime(existing_df.index)
                        combined_df = pd.concat([existing_df, df_freq], axis=0)
                    else:
                        combined_df = df_freq
                    # De-duplicate by index (timestamp), keep the latest
                    combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
                    # Sort by time
                    combined_df = combined_df.sort_index()
                    # Format timestamp index to string for CSV
                    df_to_save = combined_df.copy()
                    df_to_save.index = df_to_save.index.strftime('%Y-%m-%d %H:%M:%S')
                    df_to_save.to_csv(output_f)
                    print(f"✅ Saved frequency data (append mode) to {output_f}")
                except Exception as e:
                    print(f"❌ Failed to save frequency data: {e}")

            # Create and save amplitude DataFrame
            print(f"📊 Amplitude data summary: {len(amp_data)} columns")
            if amp_data:
                # Keep DateTimeIndex during combination; format only when saving
                df_amp = pd.DataFrame(amp_data)
                df_amp.index.name = "Timestamp"
                
                try:
                    if os.path.exists(output_a):
                        existing_df = pd.read_csv(output_a, index_col=0)
                        existing_df.index = pd.to_datetime(existing_df.index)
                        combined_df = pd.concat([existing_df, df_amp], axis=0)
                    else:
                        combined_df = df_amp
                    # De-duplicate by index (timestamp), keep the latest
                    combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
                    # Sort by time
                    combined_df = combined_df.sort_index()
                    # Format timestamp index to string for CSV
                    df_to_save = combined_df.copy()
                    df_to_save.index = df_to_save.index.strftime('%Y-%m-%d %H:%M:%S')
                    df_to_save.to_csv(output_a)
                    print(f"✅ Saved amplitude data (append mode) to {output_a}")
                except Exception as e:
                    print(f"❌ Failed to save amplitude data: {e}")

            return df_amp if amp_data else None
        else:
            print("❌ No valid FFT results to save")
            return None

    def apply_timestamp_trend_fitting(self, output_a, output_f):
        """
        Apply trend fitting to the FFT output files.
        
        Args:
            output_a (str): Path to amplitude output file
            output_f (str): Path to frequency output file
            
        Returns:
            tuple: (df_freq_fitted, df_amp_fitted) - DataFrames with trend fitting applied
        """
        df_freq_fitted = None
        df_amp_fitted = None
        
        # Process frequency data
        if os.path.exists(output_f):
            print(f"📊 Applying trend fitting to frequency data: {output_f}")
            df_freq = pd.read_csv(output_f, index_col=0)
            df_freq.index = pd.to_datetime(df_freq.index)
            
            df_freq_fitted = df_freq.copy()
            for column in df_freq.columns:
                series = df_freq[column].dropna()
                if len(series) > 10:  # Need enough data points
                    cleaned_data = self.fit_trend(series)
                    # Align by index to avoid shape mismatch
                    cleaned_series = pd.Series(cleaned_data, index=series.index)
                    df_freq_fitted.loc[series.index, column] = cleaned_series.values
                    print(f"   ✅ Applied trend fitting to {column}")
                else:
                    print(f"   ⚠️ Insufficient data for trend fitting in {column}")
            
            # Save fitted frequency data
            fitted_freq_file = output_f.replace('.csv', '_fitted.csv')
            df_freq_fitted.to_csv(fitted_freq_file)
            print(f"💾 Saved fitted frequency data to {fitted_freq_file}")
        
        # Process amplitude data
        if os.path.exists(output_a):
            print(f"📊 Applying trend fitting to amplitude data: {output_a}")
            df_amp = pd.read_csv(output_a, index_col=0)
            df_amp.index = pd.to_datetime(df_amp.index)
            
            df_amp_fitted = df_amp.copy()
            for column in df_amp.columns:
                series = df_amp[column].dropna()
                if len(series) > 10:  # Need enough data points
                    cleaned_data = self.fit_trend(series)
                    # Align by index to avoid shape mismatch
                    cleaned_series = pd.Series(cleaned_data, index=series.index)
                    df_amp_fitted.loc[series.index, column] = cleaned_series.values
                    print(f"   ✅ Applied trend fitting to {column}")
                else:
                    print(f"   ⚠️ Insufficient data for trend fitting in {column}")
            
            # Save fitted amplitude data
            fitted_amp_file = output_a.replace('.csv', '_fitted.csv')
            df_amp_fitted.to_csv(fitted_amp_file)
            print(f"💾 Saved fitted amplitude data to {fitted_amp_file}")
        
        return df_freq_fitted, df_amp_fitted

    def publish_mqtt_results(self, control, output_a, output_f, mode_code):
        """
        Publish FFT results to MQTT, with the following logic:
        - Delete previous 6 hours of data via MQTT command
        - Republish all records in that 6 hour window (even if previously published)
        - Publish any new records after the latest published timestamp
        """
        if not control.get("mqtt", {}).get("enabled", False):
            print(f"MQTT publishing is disabled for mode {mode_code}")
            return

        try:
            # Check if output files exist
            output_files = []
            if os.path.exists(output_a):
                output_files.append(output_a)
            if os.path.exists(output_f):
                output_files.append(output_f)

            if not output_files:
                print(f"Output CSV files not found for mode {mode_code}, skipping MQTT publish")
                return

            print(f"Publishing data for mode {mode_code} from CSV files...")

            mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=control["mqtt"]["client_id"])
            mqtt_client.username_pw_set(control["mqtt"]["access_token"][f"acc_fft_{mode_code}"], None)
            mqtt_client.connect(control["mqtt"]["broker"], control["mqtt"]["port"])
            mqtt_client.loop_start()

            # Get latest published timestamp for this mode (do not mutate per-file)
            latest_published_key = f"latest_published_{mode_code}"
            latest_published = control.get("mqtt", {}).get(latest_published_key, None)

            # Determine the 6-hour window to delete and republish
            now = datetime.now()
            if latest_published:
                latest_published_dt = pd.to_datetime(latest_published)
                # 6 hours before the latest published timestamp, or now if not available
                window_start = latest_published_dt - timedelta(hours=6)
            else:
                # If no previous publish, use now-6h as window start
                window_start = now - timedelta(hours=6)
                latest_published_dt = None

            window_end = now

            # Send MQTT command to delete previous 6 hours of data
            # The delete command format is assumed; adjust as needed for your backend
            delete_command = {
                "command": "delete",
                "mode": mode_code,
                "from": window_start.strftime("%Y-%m-%d %H:%M:%S"),
                "to": window_end.strftime("%Y-%m-%d %H:%M:%S"),
            }
            print(f"🗑️ Sending MQTT delete command for mode {mode_code}: {delete_command}")
            result = mqtt_client.publish(control["mqtt"]["topic"], json.dumps(delete_command))
            result.wait_for_publish()
            if result.is_published():
                print(f"✅ Delete command published for {mode_code} ({delete_command['from']} to {delete_command['to']})")
            else:
                print(f"⚠️ Failed to publish delete command for {mode_code}")

            # Track the maximum timestamp published across all files this run
            global_max_published_ts = None

            for file in output_files:
                try:
                    df = pd.read_csv(file)
                    df.set_index("Timestamp", inplace=True)
                    df.index = pd.to_datetime(df.index)
                    # Ensure chronological order
                    df = df.sort_index()

                    # Republish all records in the previous 6 hours window (even if previously published)
                    mask_6h = (df.index >= window_start) & (df.index <= window_end)
                    df_6h = df[mask_6h]
                    print(f"Republishing {len(df_6h)} records from {file} in 6-hour window ({window_start} to {window_end})")

                    published_count_6h = 0
                    for index, row in df_6h.iterrows():
                        rounded_timestamp = pd.to_datetime(index)
                        message = {
                            "ts": int(((rounded_timestamp - timedelta(hours=7, minutes=0, seconds=0)).timestamp()) * 1000),
                            "values": {
                                "timestamp": rounded_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                                **{col: float(row[col]) for col in row.index},
                            },
                        }
                        result = mqtt_client.publish(control["mqtt"]["topic"], json.dumps(message))
                        result.wait_for_publish()
                        if result.is_published():
                            published_count_6h += 1
                            if global_max_published_ts is None or rounded_timestamp > global_max_published_ts:
                                global_max_published_ts = rounded_timestamp
                        else:
                            print(f"⚠️ Failed to publish record for timestamp: {index}")

                    print(f"✅ Republished {published_count_6h} records from {file} in 6-hour window")

                    # Now publish any new records after the latest published timestamp (if any)
                    if latest_published_dt is not None:
                        mask_new = df.index > latest_published_dt
                        # Exclude those already in the 6h window (to avoid double-publish)
                        mask_new = mask_new & (~mask_6h)
                        df_new = df[mask_new]
                        print(f"Publishing {len(df_new)} new records from {file} after {latest_published_dt}")

                        published_count_new = 0
                        for index, row in df_new.iterrows():
                            rounded_timestamp = pd.to_datetime(index)
                            message = {
                                "ts": int(((rounded_timestamp - timedelta(hours=7, minutes=0, seconds=0)).timestamp()) * 1000),
                                "values": {
                                    "timestamp": rounded_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                                    **{col: float(row[col]) for col in row.index},
                                },
                            }
                            result = mqtt_client.publish(control["mqtt"]["topic"], json.dumps(message))
                            result.wait_for_publish()
                            if result.is_published():
                                published_count_new += 1
                                if global_max_published_ts is None or rounded_timestamp > global_max_published_ts:
                                    global_max_published_ts = rounded_timestamp
                            else:
                                print(f"⚠️ Failed to publish record for timestamp: {index}")

                        print(f"✅ Published {published_count_new} new records from {file} after {latest_published_dt}")

                except Exception as e:
                    print(f"❌ Error publishing {file} for mode {mode_code}: {e}")

            # Update the latest published timestamp in control.json
            latest_published_timestamp = global_max_published_ts.strftime("%Y-%m-%d %H:%M:%S") if global_max_published_ts is not None else None
            print(f"🔄 Updating control.json with latest timestamp: {latest_published_timestamp}")

            # Update control dictionary in memory
            if "mqtt" not in control:
                control["mqtt"] = {}
            control["mqtt"][latest_published_key] = latest_published_timestamp if latest_published_timestamp is not None else latest_published

            # Save updated control.json
            try:
                with open("control.json", "w") as f:
                    json.dump(control, f, indent=4)
                print(f"📝 Successfully updated control.json - {latest_published_key}: {latest_published_timestamp if latest_published_timestamp != None else latest_published}")

                # Verify the update by reading the file back
                with open("control.json", "r") as f:
                    updated_control = json.load(f)
                    if updated_control.get("mqtt", {}).get(latest_published_key) == latest_published_timestamp:
                        print(f"✅ Verified: timestamp saved correctly in control.json")
                    else:
                        print(f"⚠️ Warning: timestamp verification failed")

            except Exception as e:
                print(f"❌ Failed to update control.json: {e}")
                import traceback
                traceback.print_exc()

            mqtt_client.loop_stop()
            mqtt_client.disconnect()

        except Exception as e:
            print(f"Error in MQTT publishing: {e}")


# --- MAIN ENTRY POINT ---
if __name__ == "__main__":
    # Read configuration
    with open("fetch.json", "r") as f:
        fetch_config = json.load(f)
    
    with open("control.json", "r") as f:
        control = json.load(f)
    
    # Set up data directory from fetch config
    data_dir = os.path.join(os.environ["ACC_PROJECT_DIR"], fetch_config["archive_dir"])
    
    print(f"🔍 Data directory path: {data_dir}")
    print(f"🔍 ACC_PROJECT_DIR: {os.environ.get('ACC_PROJECT_DIR', 'Not set')}")
    print(f"🔍 Fetch config archive_dir: {fetch_config.get('archive_dir', 'Not found')}")
    
    # Initialize FFT system
    n_files = control.get("n_files", 90)  # Default: 90 files per segment
    n_batches = control.get("n_batches", 1)  # Default: 1 batch per run
    
    fft = FFT(data_dir, n_files, n_batches)
    
    # Show tracking status
    print("=== Tracking Status ===")
    status = fft.get_tracking_status()
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {status['output_directory']}")
    print(f"Segment directory: {status['segment_directory']}")
    print(f"Segment tracking file: {status['segment_tracking_file']}")
    print(f"Raw CSV tracking source: {status['raw_csv_tracking_source']}")
    print(f"Processed segments count: {status['processed_segments_count']}")
    print(f"Latest raw CSV processed: {status['latest_raw_csv_processed']}")
    
    # Show tracking info if available
    if status['raw_tracking_info'] and 'error' not in status['raw_tracking_info']:
        print(f"Last updated: {status['raw_tracking_info'].get('last_updated', 'Unknown')}")
        print(f"Description: {status['raw_tracking_info'].get('description', 'No description')}")
    elif 'error' in status['raw_tracking_info']:
        print(f"⚠️ Control.json tracking error: {status['raw_tracking_info']['error']}")
    
    # Process new segments
    print("=== Processing New Segments ===")
    processed_segments = fft.process_new_segments()
    
    if not processed_segments:
        print("No new segments to process. Exiting.")
        exit(0)
    
    # Prepare modes to process from control.json
    modes_to_process_raw = control.get("mode_to_process", [])
    modes_to_process = []
    for m in modes_to_process_raw:
        try:
            modes_to_process.append(f"{int(m):02d}")
        except Exception:
            modes_to_process.append(str(m))
    
    # Compute FFT for each mode
    for mode_code in modes_to_process:
        mode_cfg = control.get("mode", {}).get(mode_code)
        if not mode_cfg:
            print(f"Skipping mode {mode_code}: no config found in control.json")
            continue

        freq_min = float(mode_cfg.get("min", 0.5))
        freq_max = float(mode_cfg.get("max", 1.0))

        output_a = f"output_a_{mode_code}.csv"
        output_f = f"output_f_{mode_code}.csv"

        print(f"\n=== Processing mode {mode_code} with band [{freq_min}, {freq_max}] Hz ===")
        reprocess_all = control.get("reprocess_all", False)
        df_raw = fft.compute_fft(
            freq_min=freq_min,
            freq_max=freq_max,
            output_a=output_a,
            output_f=output_f,
            save_plots=control.get("save_plots", False),
            reprocess_all=reprocess_all,
        )
        
        # Apply timestamp trend fitting to the generated output files
        if df_raw is not None and (os.path.exists(output_a) or os.path.exists(output_f)):
            print(f"\n=== Applying timestamp trend fitting for mode {mode_code} ===")
            df_freq_fitted, df_amp_fitted = fft.apply_timestamp_trend_fitting(output_a, output_f)
        
        # Publish results to MQTT
        fft.publish_mqtt_results(control, output_a, output_f, mode_code)
    
    print("\n=== FFT Processing Complete ===")
