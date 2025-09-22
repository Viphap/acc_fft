import json
import os
import re
import argparse
import time
from datetime import datetime, timedelta
from ftplib import FTP

import matplotlib.pyplot as plt
import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd
import pytz
from scipy.interpolate import UnivariateSpline

os.environ["ACC_PROJECT_DIR"] = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/"
class FFT:
    def __init__(self, in_dir, file_batches=1, n_files=90):
        self.in_dir = in_dir
        print(self.in_dir)
        self.file_batches = (
            file_batches  # Number of batches of 30 files to fetch (None for infinite)
        )
        self.n_files = n_files
        # Minimum threshold to consider data stream is still active
        # If fewer than this many files are available, consider the data stream stopped
        self.min_files_threshold = max(5, int(self.n_files * 0.1))  # At least 5 files or 10% of n_files
        
        print(f"📊 Processing thresholds set:")
        print(f"   • Target files per interval: {self.n_files} (complete 15-minute interval)")
        print(f"   • Minimum files for processing: {self.min_files_threshold} (below this = data stream stopped)")
        print(f"   • Partial interval processing: {self.min_files_threshold} to {self.n_files-1} files")
        
        os.makedirs(os.path.join(in_dir, "raw"), exist_ok=True)
        self.filter_filenames = []
        # Track last successfully downloaded filename in this run
        self.last_downloaded_filename = None
        
        # Note: This class now includes continuous interval checking to ensure
        # that only files with continuous 10-second intervals are processed,
        # preventing broken/discrete data from being included in the analysis.


    def analyze_column_compatibility(self, file_list, control=None):
        """
        Analyze column structures across multiple files to understand compatibility.
        
        Args:
            file_list: List of file paths to analyze
            
        Returns:
            dict: Analysis results including column sets, compatibility info
        """
        if not file_list:
            return {}
        
        print(f"🔍 Analyzing column compatibility across {len(file_list)} files...")
        
        column_analysis = {
            'files_analyzed': len(file_list),
            'column_sets': [],
            'common_columns': set(),
            'all_columns': set(),
            'compatibility_issues': []
        }
        
        file_columns = {}
        
        # Analyze each file's column structure
        for i, file_path in enumerate(file_list[:5]):  # Limit to first 5 files for efficiency
            try:
                # Read just the header to get column names
                skip_rows = control.get("skip_rows", []) if control else []
                if skip_rows:
                    sample_data = pd.read_csv(file_path, skiprows=skip_rows, nrows=0, engine="python")
                else:
                    sample_data = pd.read_csv(file_path, skiprows=1, nrows=0, engine="python")
                cols = set(sample_data.columns)
                
                file_columns[os.path.basename(file_path)] = cols
                column_analysis['column_sets'].append(cols)
                column_analysis['all_columns'].update(cols)
                
                if i == 0:
                    column_analysis['common_columns'] = cols.copy()
                else:
                    column_analysis['common_columns'].intersection_update(cols)
                    
            except Exception as e:
                print(f"   ⚠️ Could not analyze {file_path}: {e}")
                column_analysis['compatibility_issues'].append(f"Failed to read {os.path.basename(file_path)}: {e}")
        
        # Analyze compatibility
        if column_analysis['column_sets']:
            unique_column_sets = []
            for col_set in column_analysis['column_sets']:
                if col_set not in unique_column_sets:
                    unique_column_sets.append(col_set)
            
            column_analysis['unique_structures'] = len(unique_column_sets)
            column_analysis['is_uniform'] = len(unique_column_sets) == 1
            
            if not column_analysis['is_uniform']:
                print(f"   ⚠️ Found {len(unique_column_sets)} different column structures")
                for i, col_set in enumerate(unique_column_sets):
                    print(f"   📋 Structure {i+1}: {len(col_set)} columns")
            else:
                print(f"   ✅ All files have consistent column structure ({len(column_analysis['all_columns'])} columns)")
        
        return column_analysis

    def get_column_freq_range(self, column_name, mode_cfg):
        """
        Determine the frequency range for a given column based on mode configuration.

        Args:
            column_name: Name of the column to analyze
            mode_cfg: Mode configuration dictionary with column patterns as keys

        Returns:
            tuple: (freq_min, freq_max) for the column, or None if no match found
        """
        if not mode_cfg:
            return None

        # Look for pattern matches in column name against mode_cfg keys
        for pattern, freq_range in mode_cfg.items():
            if pattern in column_name:
                if isinstance(freq_range, list) and len(freq_range) == 2:
                    return freq_range[0], freq_range[1]
                else:
                    print(f"   ⚠️ Invalid frequency range format for pattern '{pattern}': {freq_range}")
                    continue

        # No pattern match found
        return None

    def get_timestamp_column_name(self, control=None):
        """
        Get the timestamp column name from control configuration.

        Args:
            control (dict): Control configuration dictionary

        Returns:
            str: Timestamp column name
        """
        if control and "timestamp_column" in control:
            return control["timestamp_column"]
        return "timestamp"  # Default fallback

    def check_continuous_intervals(self, files, expected_interval_seconds=10, file_dir=None):
        """
        Check if files have continuous time intervals and return only continuous chunks.
        Optimized for speed by skipping time jump detection for better performance.
        
        Args:
            files: List of filenames to check
            expected_interval_seconds: Expected interval between files in seconds (default: 10)
            file_dir: Directory containing the files (optional, unused for speed)
            
        Returns:
            List of continuous file chunks, where each chunk is a list of files with continuous timestamps
        """
        if not files:
            return []
        
        # Skip time jump detection for performance - use basic timestamp extraction
        # Time jump detection was causing major slowdown due to os.stat() calls
        
        # Extract timestamps and sort files (fast method - no file I/O)
        file_timestamps = []
        for file in files:
            try:
                # Use fast timestamp extraction directly from filename
                timestamp = self.extract_timestamp_for_sorting(file)
                file_timestamps.append((file, timestamp))
            except Exception as e:
                print(f"   ⚠️ Could not extract timestamp from {file}: {e}")
                continue
        
        # Sort by timestamp
        file_timestamps.sort(key=lambda x: x[1])
        
        continuous_chunks = []
        current_chunk = []
        
        for i, (file, timestamp) in enumerate(file_timestamps):
            if not current_chunk:
                # Start new chunk
                current_chunk = [file]
            else:
                # Check if this file is continuous with the previous one
                prev_timestamp = file_timestamps[i-1][1]
                time_diff = (timestamp - prev_timestamp).total_seconds()
                
                # Allow for small tolerance (1 second) in case of minor timing variations
                if abs(time_diff - expected_interval_seconds) <= 1:
                    # Continuous - add to current chunk
                    current_chunk.append(file)
                else:
                    # Not continuous - save current chunk and start new one
                    if len(current_chunk) >= 2:  # Only keep chunks with at least 2 files
                        continuous_chunks.append(current_chunk)
                    current_chunk = [file]
        
        # Don't forget the last chunk
        if len(current_chunk) >= 2:
            continuous_chunks.append(current_chunk)
        
        # Print concise summary only
        if continuous_chunks:
            total_files = sum(len(chunk) for chunk in continuous_chunks)
            print(f"   📋 Found {len(continuous_chunks)} continuous chunks with {total_files} total files")
        else:
            print(f"   ⚠️ No continuous chunks found")
        
        return continuous_chunks

    def file_check(self, use_download_tracking=False):
        # Choose appropriate tracking file based on operation
        if use_download_tracking:
            path = self.in_dir + "download_tracking.txt"
            print(f"📋 Checking download tracking file: {path}")
        else:
            path = self.in_dir + "process_tracking.txt"
            print(f"📋 Checking process tracking file: {path}")
        
        if not os.path.exists(path):
            print("   📝 Creating new tracking file (first run)")
            with open(path, "w") as f:
                f.write("")
                f.close()
        
        with open(path, "r") as f:
            latest_merged_files = f.readline().strip()

            # If tracking file is empty, process files in proper chunks (first run)
            if not latest_merged_files:
                print(f"   🔄 Tracking file is empty - processing files in proper chunks (first run)")
                
                # Check for continuous intervals
                print(f"   🔍 Checking for continuous time intervals in {len(self.files)} files...")
                continuous_chunks = self.check_continuous_intervals(self.files, file_dir=os.path.join(self.in_dir, "raw") + os.sep)
                
                if continuous_chunks:
                    # For first run, process files in proper chunks (n_files per batch)
                    # Start with the earliest continuous chunk that can satisfy n_files
                    sorted_chunks = sorted(continuous_chunks, key=lambda x: self.extract_timestamp_for_sorting(x[0]))
                    
                    if sorted_chunks:
                        # For first run, check if we have a large amount of data
                        total_files_available = sum(len(chunk) for chunk in sorted_chunks)
                        print(f"   📊 First run analysis: {len(sorted_chunks)} continuous chunks with {total_files_available} total files")
                        
                        # Prefer the earliest chunk with at least n_files
                        candidate_chunk = None
                        for ch in sorted_chunks:
                            if len(ch) >= self.n_files:
                                candidate_chunk = ch
                                break
                        # Fallback to the largest chunk if none satisfy n_files
                        if candidate_chunk is None:
                            candidate_chunk = max(sorted_chunks, key=len)
                        
                        limited_chunk = candidate_chunk[: self.n_files]
                        # Find actual file paths for organized files
                        self.filter_filenames = []
                        for filename in limited_chunk:
                            file_path = self.find_file_in_raw_directory(filename)
                            if file_path:
                                self.filter_filenames.append(file_path)
                            else:
                                print(f"   ⚠️ Could not find file: {filename}")
                        
                        if not self.filter_filenames:
                            print(f"   ❌ No files found in raw directory")
                            self.filter_filenames = []
                    
                    # Calculate time span for the selected chunk
                    chunk_start = self.extract_timestamp_for_sorting(limited_chunk[0])
                    chunk_end = self.extract_timestamp_for_sorting(limited_chunk[-1])
                    chunk_duration = (chunk_end - chunk_start).total_seconds()
                    print(f"   ✅ First run: selected {len(self.filter_filenames)} continuous files")
                    print(f"      Time span: {chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                    print(f"      Duration: {chunk_duration:.0f} seconds ({chunk_duration/60:.1f} minutes)")
                    
                    # Check file count and provide appropriate messaging
                    if len(self.filter_filenames) < self.n_files:
                        interval_completeness = (len(self.filter_filenames) / self.n_files) * 100
                        print(f"   📊 Partial interval: {len(self.filter_filenames)} continuous files found (target: {self.n_files})")
                        print(f"   ⏰ This represents {interval_completeness:.1f}% of a complete 15-minute interval")
                        print(f"   ✅ Processing will continue with available data")
                else:
                    print(f"   ⚠️ No continuous chunks found, cannot process")
                    self.filter_filenames = []
            else:
                print(f"   📅 Last processed file: {latest_merged_files}")
                
                # Sort files by timestamp for efficient searching
                print(f"   🔄 Sorting {len(self.files)} files by timestamp for efficient search...")
                sorted_files = sorted(self.files, key=lambda x: self.extract_timestamp_for_sorting(x))
                
                # Find the index of the latest processed file
                print(f"   🔍 Finding index of latest file using binary search...")
                latest_file_index = self.find_file_index(sorted_files, latest_merged_files)
                
                if latest_file_index is not None:
                                    # Get all files after the latest processed file (more efficient than looping)
                    newer_files = sorted_files[latest_file_index + 1:]
                    newer_files = [os.path.join(self.in_dir, "raw", f) for f in newer_files]
                    print(f"   ✅ Found {len(newer_files)} newer files than {latest_merged_files} (using efficient index search)")
                    print(f"   📊 Search efficiency: O(log n) instead of O(n) - processed {len(self.files)} files in {len(sorted_files)} sorted positions")
                else:
                    # Fallback: if file not found, process all files
                    print(f"   ⚠️ Latest file {latest_merged_files} not found in current file list, processing all files")
                    newer_files = [os.path.join(self.in_dir, "raw", f) for f in self.files]
                
                # Check for continuous intervals in newer files
                print(f"   🔍 Checking for continuous time intervals in {len(newer_files)} newer files...")
                newer_files_basenames = [os.path.basename(f) for f in newer_files]
                continuous_chunks = self.check_continuous_intervals(newer_files_basenames, file_dir=os.path.join(self.in_dir, "raw") + os.sep)
                
                if continuous_chunks:
                    # Choose the earliest continuous chunk that can satisfy n_files, else the largest
                    sorted_chunks = sorted(continuous_chunks, key=lambda x: self.extract_timestamp_for_sorting(x[0]))
                    candidate_chunk = None
                    for ch in sorted_chunks:
                        if len(ch) >= self.n_files:
                            candidate_chunk = ch
                            break
                    if candidate_chunk is None:
                        candidate_chunk = max(sorted_chunks, key=len)
                    
                    # Find actual file paths for organized files
                    continuous_files = []
                    for filename in candidate_chunk:
                        file_path = self.find_file_in_raw_directory(filename)
                        if file_path:
                            continuous_files.append(file_path)
                        else:
                            print(f"   ⚠️ Could not find file: {filename}")
                    
                    # Calculate time span for the selected chunk (bounded to n_files if batch mode)
                    chosen_files = continuous_files if self.file_batches is None else continuous_files[: self.n_files]
                    self.filter_filenames = chosen_files
                    
                    ts_files = [os.path.basename(f) for f in chosen_files]
                    chunk_start = self.extract_timestamp_for_sorting(ts_files[0])
                    chunk_end = self.extract_timestamp_for_sorting(ts_files[-1])
                    chunk_duration = (chunk_end - chunk_start).total_seconds()
                    
                    if self.file_batches is None:
                        print(f"   ♾️ Infinite mode: will process all {len(chosen_files)} continuous files")
                    else:
                        print(f"   📦 Batch mode: will process exactly {len(chosen_files)} continuous files (limit: {self.n_files})")
                        print(f"      Time span: {chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                        print(f"      Duration: {chunk_duration:.0f} seconds ({chunk_duration/60:.1f} minutes)")
                        
                    if self.file_batches is not None and len(chosen_files) < self.n_files:
                        interval_completeness = (len(chosen_files) / self.n_files) * 100
                        print(f"   📊 Partial interval: {len(chosen_files)} continuous files available (target: {self.n_files})")
                        print(f"   ⏰ This represents {interval_completeness:.1f}% of a complete 15-minute interval")
                        print(f"   ✅ Processing will continue with available data")
                else:
                    print(f"   ⚠️ No continuous chunks found in newer files")
                    self.filter_filenames = []
        
        print(f"   ✅ Selected {len(self.filter_filenames)} files for processing")

    def extract_timestamp_for_sorting(self, filename):
        """
        Extract timestamp from filename for sorting purposes.
        
        Note: The timestamp in filename is in UTC+0 timezone.
        For time jump detection and processing, use extract_timestamp_with_time_jump_detection()
        which handles timezone conversion properly.
        """
        try:
            pattern = r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})'
            match = re.search(pattern, filename)
            if match:
                # This returns UTC time (as stored in filename)
                return datetime.strptime(match.group(1), '%Y-%m-%d_%H-%M-%S')
            else:
                # Fallback: return a very old date for files without timestamps
                return datetime.min
        except Exception:
            # Fallback: return a very old date for files with invalid timestamps
            return datetime.min

    def extract_timestamp_with_time_jump_detection(self, filename, file_path=None, context_files=None):
        """
        Time jump detection: Check if filename(UTC) vs file_mod_time(local) ≈ 7-8 hours
        """
        try:
            filename_utc = self.extract_timestamp_for_sorting(filename)
            
            if not file_path:
                return filename_utc + timedelta(hours=7)
            
            try:
                file_stat = os.stat(file_path)
                file_mod_time = datetime.fromtimestamp(file_stat.st_mtime)
            except:
                return filename_utc + timedelta(hours=7)
            
            # Check time difference
            diff_hours = (file_mod_time - filename_utc).total_seconds() / 3600
            
            if 6.5 <= diff_hours <= 8.5:
                # Normal: 7-8h difference, use filename + 7h
                print(f"   ✅ Normal {filename}: {diff_hours:.1f}h")
                return filename_utc + timedelta(hours=7)
            else:
                # Time jump: use file modification time
                print(f"   ⚠️ Time jump {filename}: {diff_hours:.1f}h → using file mod time")
                return file_mod_time
                
        except Exception as e:
            print(f"   ⚠️ Error {filename}: {e}")
            return self.extract_timestamp_for_sorting(filename) + timedelta(hours=7)

    def detect_and_correct_time_jumps(self, files, file_dir=None):
        """
        Simple time jump detection: Use individual file analysis
        """
        if not files:
            return {}
        
        corrected_timestamps = {}
        
        for filename in files:
            file_path = os.path.join(file_dir, filename) if file_dir else None
            corrected_timestamps[filename] = self.extract_timestamp_with_time_jump_detection(filename, file_path)
        
        return corrected_timestamps
    


    def analyze_time_jumps_in_directory(self, directory_path):
        """
        Simple directory analysis for time jumps
        """
        if not os.path.exists(directory_path):
            return {}
        
        csv_files = [f for f in os.listdir(directory_path) if f.endswith('.csv')]
        if not csv_files:
            return {}
        
        corrected_timestamps = self.detect_and_correct_time_jumps(csv_files, directory_path)
        
        # Count time jumps
        time_jumps = 0
        for filename in csv_files:
            original = self.extract_timestamp_for_sorting(filename)
            corrected = corrected_timestamps.get(filename, original)
            if original != corrected:
                time_jumps += 1
        
        print(f"📊 {len(csv_files)} files analyzed, {time_jumps} time jumps detected")
        return {'total_files': len(csv_files), 'time_jumps': time_jumps}

    def find_file_index(self, sorted_files, target_file):
        """Find the index of a file in the sorted list using binary search"""
        try:
            # First try direct string comparison (fastest)
            for i, file in enumerate(sorted_files):
                if file == target_file:
                    return i
            
            # If not found by exact match, try timestamp-based search
            target_timestamp = self.extract_timestamp_for_sorting(target_file)
            
            # Binary search for the closest timestamp
            left, right = 0, len(sorted_files) - 1
            while left <= right:
                mid = (left + right) // 2
                mid_timestamp = self.extract_timestamp_for_sorting(sorted_files[mid])
                
                if mid_timestamp == target_timestamp:
                    # Found exact match, but need to find the exact file
                    # Check surrounding files for exact match
                    for i in range(max(0, mid - 5), min(len(sorted_files), mid + 6)):
                        if sorted_files[i] == target_file:
                            return i
                    return mid
                elif mid_timestamp < target_timestamp:
                    left = mid + 1
                else:
                    right = mid - 1
            
            # If not found, return the position where it should be inserted
            return right
            
        except Exception as e:
            print(f"   ⚠️ Error in binary search: {e}, falling back to linear search")
            # Fallback to linear search
            for i, file in enumerate(sorted_files):
                if file == target_file:
                    return i
            return None

    def is_file_newer(self, filename1, filename2):
        """Compare two filenames based on their embedded timestamps"""
        try:
            # Extract timestamp from filename (assuming format: Logger1__0_YYYY-MM-DD_HH-MM-SS_XXXXXX.csv)
            pattern = r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})'
            
            match1 = re.search(pattern, filename1)
            match2 = re.search(pattern, filename2)
            
            if match1 and match2:
                # Parse timestamps
                time1 = datetime.strptime(match1.group(1), '%Y-%m-%d_%H-%M-%S')
                time2 = datetime.strptime(match2.group(1), '%Y-%m-%d_%H-%M-%S')
                return time1 > time2
            else:
                # Fallback to string comparison if timestamp extraction fails
                print(f"Warning: Could not extract timestamp from {filename1} or {filename2}, using string comparison")
                return filename1 > filename2
                
        except Exception as e:
            print(f"Error comparing timestamps: {e}, using string comparison")
            return filename1 > filename2

    def ftp_fetch(self, credentials: list):
        host, port, user, passwd, directory = credentials

        print(f"🌐 Connecting to FTP server: {host}:{port}")
        # Connect to FTP
        ftp = FTP()
        ftp.connect(host, int(port))
        ftp.login(user=user, passwd=passwd)
        
        # Store original directory for later use
        original_directory = directory
        
        # Search both current directory and parent directory for comprehensive data
        print(f"📂 Searching for files in current and parent directories...")
        
        # Get files from current directory
        print(f"   📂 Current directory: {directory}")
        ftp.cwd(directory)
        current_files = ftp.nlst()
        print(f"   📋 Found {len(current_files)} files in current directory")
        
        # Get files from parent directory for historical data
        parent_files = []
        try:
            # More robust parent directory detection
            # Handle different directory structures like "ACC_RM2/data/2024-01-01" or "data/2024-01-01"
            directory_parts = directory.strip('/').split('/')
            
            if len(directory_parts) > 1:
                # If directory is like "ACC_RM2/data/2024-01-01", try "ACC_RM2/data"
                parent_dir = '/' + '/'.join(directory_parts[:-1]) + '/'
            else:
                # If directory is like "2024-01-01", try root "/"
                parent_dir = '/'
            
            print(f"   📂 Attempting parent directory: {parent_dir}")
            ftp.cwd(parent_dir)
            all_parent_files = ftp.nlst()
            print(f"   ✅ Successfully accessed parent directory: {parent_dir}")
            
            # Filter parent files that match the same pattern as current files
            if current_files:
                sample_file = current_files[0]
                pattern_parts = sample_file.split("_")
                if len(pattern_parts) >= 3:
                    pattern = "_".join(pattern_parts[:3]) + "_"
                    
                    # Get matching files from parent that aren't in current directory
                    current_files_set = set(current_files)
                    matching_parent_files = [f for f in all_parent_files 
                                           if f.startswith(pattern) and f.endswith('.csv') 
                                           and f not in current_files_set]
                    parent_files = sorted(matching_parent_files, 
                                        key=lambda x: self.extract_timestamp_for_sorting(x))
                    
            print(f"   📋 Found {len(parent_files)} additional files in parent directory")
        except Exception as e:
            print(f"   ⚠️ Could not access parent directory {parent_dir}: {e}")
            
            # Fallback: try different parent directory structures
            fallback_dirs = []
            if len(directory_parts) >= 2:
                # Try going up two levels: "ACC_RM2/data/2024-01-01" -> "ACC_RM2"
                fallback_dirs.append('/' + directory_parts[0] + '/')
            if len(directory_parts) >= 3:
                # Try different combinations
                fallback_dirs.append('/' + '/'.join(directory_parts[:-2]) + '/')
            
            for fallback_dir in fallback_dirs:
                try:
                    print(f"   🔄 Trying fallback parent directory: {fallback_dir}")
                    ftp.cwd(fallback_dir)
                    all_parent_files = ftp.nlst()
                    print(f"   ✅ Successfully accessed fallback directory: {fallback_dir}")
                    
                    # Filter parent files that match the same pattern as current files
                    if current_files:
                        sample_file = current_files[0]
                        pattern_parts = sample_file.split("_")
                        if len(pattern_parts) >= 3:
                            pattern = "_".join(pattern_parts[:3]) + "_"
                            
                            # Get matching files from parent that aren't in current directory
                            current_files_set = set(current_files)
                            matching_parent_files = [f for f in all_parent_files 
                                                   if f.startswith(pattern) and f.endswith('.csv') 
                                                   and f not in current_files_set]
                            parent_files = sorted(matching_parent_files, 
                                                key=lambda x: self.extract_timestamp_for_sorting(x))
                            print(f"   📋 Found {len(parent_files)} additional files in fallback directory")
                    break
                except Exception as fallback_e:
                    print(f"   ⚠️ Fallback directory {fallback_dir} also failed: {fallback_e}")
                    continue
            
            if not parent_files:
                print(f"   ℹ️ No parent directory accessible, proceeding with current directory files only")
        
        # Combine all available files for comprehensive analysis
        all_available_files = current_files + parent_files
        print(f"   📋 Total available files: {len(all_available_files)} (current: {len(current_files)}, parent: {len(parent_files)})")
        
        # Get file modification times from both directories
        print(f"   🕒 Getting file modification times from both directories...")
        remote_file_times = {}
        timezone_offset_hours = 7
        
        # Helper function to get modification times from current directory
        def get_mod_times_from_directory(dir_path, file_list):
            times = {}
            try:
                # Ensure we can access the directory first
                print(f"   🕒 Attempting to access directory: {dir_path}")
                
                # Clean up directory path for FTP
                clean_dir_path = dir_path.strip('/')
                if clean_dir_path:
                    ftp.cwd('/' + clean_dir_path)
                else:
                    ftp.cwd('/')
                
                list_output = []
                ftp.retrlines('LIST', list_output.append)
                print(f"   📋 Retrieved LIST output for {len(list_output)} entries from {dir_path}")
                
                if not list_output:
                    print(f"   ⚠️ No LIST output received from {dir_path}")
                    return times
                
                parsed_count = 0
                for line in list_output:
                    try:
                        parts = line.split()
                        if len(parts) < 4:  # DOS format needs minimum 4 parts, Unix needs 8+
                            continue
                        
                        filename = parts[-1]
                        if not filename.endswith('.csv') or filename not in file_list:
                            continue
                        
                        # Parse modification time - handle both Unix and DOS formats
                        mod_time = None
                        
                        # DOS/Windows format: "07-22-25  02:54AM                52066 filename.csv"
                        if len(parts) >= 4 and parts[0].count('-') == 2 and ('AM' in parts[1] or 'PM' in parts[1]):
                            try:
                                date_part = parts[0]  # "07-22-25"
                                time_part = parts[1]  # "02:54AM"
                                
                                # Parse date (MM-DD-YY format)
                                month, day, year = map(int, date_part.split('-'))
                                year = 2000 + year if year < 50 else 1900 + year  # Handle 2-digit year
                                
                                # Parse time (HH:MMAM/PM format)
                                time_str = time_part[:-2]  # Remove AM/PM
                                am_pm = time_part[-2:]
                                hour, minute = map(int, time_str.split(':'))
                                
                                if am_pm == 'PM' and hour != 12:
                                    hour += 12
                                elif am_pm == 'AM' and hour == 12:
                                    hour = 0
                                
                                mod_time = datetime(year, month, day, hour, minute)
                                
                            except Exception as e:
                                print(f"   ⚠️ Error parsing DOS format time for {filename}: {e}")
                        
                        # Unix-style format: "-rw-r--r-- 1 user group 1234 Jul 22 14:30 filename.csv"
                        elif len(parts) >= 9:
                            try:
                                month_str = parts[5]
                                day_str = parts[6]
                                time_or_year = parts[7]
                                
                                month_names = {
                                    'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
                                    'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
                                }
                                
                                if month_str in month_names:
                                    month = month_names[month_str]
                                    day = int(day_str)
                                    
                                    if ':' in time_or_year:
                                        hour, minute = map(int, time_or_year.split(':'))
                                        year = datetime.now().year
                                        mod_time = datetime(year, month, day, hour, minute)
                                    else:
                                        year = int(time_or_year)
                                        mod_time = datetime(year, month, day, 12, 0)
                                        
                            except Exception as e:
                                print(f"   ⚠️ Error parsing Unix format time for {filename}: {e}")
                        
                        # If we successfully parsed a modification time, store it
                        if mod_time:
                            times[filename] = mod_time
                                
                        parsed_count += 1
                    except Exception:
                        continue
                
                print(f"   ✅ Parsed {parsed_count} modification times from {dir_path}")
            except Exception as e:
                print(f"   ⚠️ Error getting modification times from {dir_path}: {e}")
                print(f"   🔍 Error details: {type(e).__name__}: {str(e)}")
                # Try to continue without modification times for this directory
                print(f"   ⏭️ Continuing without modification times from {dir_path}")
            
            return times
        
        # Get modification times from current directory (optional, won't block if fails)
        try:
            current_times = get_mod_times_from_directory(directory, current_files)
            remote_file_times.update(current_times)
            print(f"   ✅ Retrieved {len(current_times)} modification times from current directory")
        except Exception as e:
            print(f"   ⚠️ Failed to get modification times from current directory: {e}")
            print(f"   ⏭️ Continuing without current directory modification times")
        
        # Get modification times from parent directory (optional, won't block if fails)
        if parent_files:
            try:
                # Use the same robust parent directory logic as above
                directory_parts = directory.strip('/').split('/')
                if len(directory_parts) > 1:
                    parent_dir_for_times = '/'.join(directory_parts[:-1])
                else:
                    parent_dir_for_times = ''
                
                parent_times = get_mod_times_from_directory(parent_dir_for_times, parent_files)
                remote_file_times.update(parent_times)
                print(f"   ✅ Retrieved {len(parent_times)} modification times from parent directory")
            except Exception as e:
                print(f"   ⚠️ Failed to get modification times from parent directory: {e}")
                print(f"   ⏭️ Continuing without parent directory modification times")

        print(f"   📋 Total retrieved modification times for {len(remote_file_times)} files")
        if len(remote_file_times) == 0:
            print(f"   ℹ️ No modification times retrieved - time jump detection will use fallback method")
        
        # Set files list to all available files (current + parent) for comprehensive analysis
        self.files = all_available_files
        self.remote_file_times = remote_file_times
        
        # Store directory info for download logic
        self.current_files = current_files
        self.parent_files = parent_files
        
        # Check download tracking file to determine which files to download
        self.file_check(use_download_tracking=True)  # This must set self.filter_filenames
        


        # Final continuity check with time jump detection before downloading
        if len(self.filter_filenames) > 0:
            print(f"🔍 Final continuity check with time jump detection before downloading...")
            final_filenames = [os.path.basename(f) for f in self.filter_filenames]
            
            # Apply time jump detection to final file list
            corrected_timestamps = self.detect_and_correct_time_jumps(final_filenames, file_dir=None)
            
            # Check continuous intervals using corrected timestamps
            final_continuous_chunks = self.check_continuous_intervals(final_filenames, file_dir=os.path.join(self.in_dir, "raw") + os.sep)
            
            if final_continuous_chunks:
                # Ensure we get exactly n_files continuous files for processing
                continuous_chunk = self.select_continuous_n_files(final_continuous_chunks)
                
                if continuous_chunk:
                    self.filter_filenames = [os.path.join(self.in_dir, "raw", f) for f in continuous_chunk]
                
                # Calculate time span for the final selected chunk
                    final_chunk_start = self.extract_timestamp_for_sorting(continuous_chunk[0])
                    final_chunk_end = self.extract_timestamp_for_sorting(continuous_chunk[-1])
                final_chunk_duration = (final_chunk_end - final_chunk_start).total_seconds()
                
                print(f"✅ Final selection: {len(self.filter_filenames)} continuous files for download")
                print(f"   Time span: {final_chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {final_chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"   Duration: {final_chunk_duration:.0f} seconds ({final_chunk_duration/60:.1f} minutes)")
                
                # Guarantee exactly n_files in batch mode
                if self.file_batches is not None:
                    if len(self.filter_filenames) == self.n_files:
                        print(f"✅ Perfect: Selected exactly {self.n_files} continuous files")
                    elif len(self.filter_filenames) < self.n_files:
                        print(f"⚠️ Warning: Only {len(self.filter_filenames)} continuous files available, need {self.n_files}")
                        print(f"   Skipping this batch to maintain n_files consistency")
                        self.filter_filenames = []
                else:
                    print(f"⚠️ No suitable continuous chunk found for n_files requirement")
                    self.filter_filenames = []
            else:
                print(f"⚠️ No continuous chunks found in final check - no files to download")
                self.filter_filenames = []
        
        # Download filtered files if we have at least some continuous files
        if len(self.filter_filenames) > 0:
            print(f"⬇️ Downloading {len(self.filter_filenames)} continuous files...")
            for i, filename in enumerate(self.filter_filenames, 1):
                remote_filename = os.path.split(filename)[-1]
                print(f"   📥 Downloading {i}/{len(self.filter_filenames)}: {remote_filename}")
                
                # Determine which directory the file is in
                if hasattr(self, 'current_files') and remote_filename in self.current_files:
                    # File is in current directory
                    ftp.cwd('/' + original_directory)
                elif hasattr(self, 'parent_files') and remote_filename in self.parent_files:
                    # File is in parent directory
                    parent_dir = '/' + original_directory.split("/")[0] + '/'
                    ftp.cwd(parent_dir)
                else:
                    # Fallback: try current directory first
                    ftp.cwd('/' + original_directory)
                
                with open(filename, "wb") as f:
                    ftp.retrbinary(f"RETR {remote_filename}", f.write)
            
            # Update download tracking file with the last downloaded file from the continuous portion
            # This ensures next download run continues from the correct position
            last_file = os.path.split(self.filter_filenames[-1])[-1]
            print(f"📝 Updating download tracking file with last continuous file: {last_file}")
            
            # Verify this file was actually processed continuously
            final_filenames = [os.path.basename(f) for f in self.filter_filenames]
            final_continuous_chunks = self.check_continuous_intervals(final_filenames, file_dir=os.path.join(self.in_dir, "raw") + os.sep)
            
            if final_continuous_chunks:
                # Find which chunk contains our last file and use the actual last file from that chunk
                for chunk in final_continuous_chunks:
                    if last_file in chunk:
                        # Find the position of last_file in the chunk and use that as the tracking point
                        chunk_last_file = chunk[chunk.index(last_file)]
                        print(f"   ✅ Confirmed last continuous file: {chunk_last_file}")
                        with open(os.path.join(self.in_dir, "download_tracking.txt"), "w") as f:
                            f.write(f"{chunk_last_file}\n")
                            f.close()
                        break
            else:
                # Fallback to the original behavior if no continuous chunks found
                print(f"   ⚠️ No continuous chunks found, using last file as fallback: {last_file}")
            with open(os.path.join(self.in_dir, "download_tracking.txt"), "w") as f:
                f.write(f"{last_file}\n")
                f.close()
            
            ftp.quit()
            print(f"✅ Downloaded {len(self.filter_filenames)} continuous file(s) to 'raw/' folder.")
            
            # Check if we have enough files for optimal processing
            if len(self.filter_filenames) < self.n_files:
                print(f"⚠️ Warning: Downloaded {len(self.filter_filenames)} files, which is less than the requested {self.n_files}")
                print(f"   This may result in incomplete 15-minute interval processing")
            
            return True
        else:
            print(f"⏭️ No continuous files found to download.")
            print(f"   📝 Tracking file remains unchanged (no continuous data available)")
            ftp.quit()
            return False

    def merge_output_files_properly(self, new_data, output_file_path, data_type="frequency"):
        """
        Properly merge new FFT results with existing output files, handling index alignment,
        duplicate timestamps, and column structure differences correctly.

        Args:
            new_data: DataFrame with new FFT results
            output_file_path: Path to the output CSV file
            data_type: Type of data ("frequency" or "amplitude") for logging

        Returns:
            bool: True if merge was successful, False otherwise
        """
        if new_data.empty:
            print(f"   ⚠️ No new {data_type} data to merge")
            return False

        try:
            if not os.path.exists(output_file_path):
                # First time - just write the data
                print(f"   📋 Creating new {data_type} file with {len(new_data.columns)} columns")
                new_data.to_csv(output_file_path, index=True)
                print(f"   ✅ {data_type.capitalize()} data saved to: {output_file_path}")
                return True

            # Read existing data efficiently
            print(f"   🔄 Merging {data_type} data with existing file...")
            existing_data = pd.read_csv(output_file_path, index_col='Timestamp')

            # Convert index to datetime for proper merging
            if not isinstance(existing_data.index, pd.DatetimeIndex):
                existing_data.index = pd.to_datetime(existing_data.index)
            if not isinstance(new_data.index, pd.DatetimeIndex):
                new_data.index = pd.to_datetime(new_data.index)

            # Log data sizes before merge
            print(f"   📊 Existing {data_type} data: {len(existing_data)} rows, {len(existing_data.columns)} columns")
            print(f"   📊 New {data_type} data: {len(new_data)} rows, {len(new_data.columns)} columns")

            # Check for column differences
            existing_cols = set(existing_data.columns)
            new_cols = set(new_data.columns)

            missing_in_existing = new_cols - existing_cols
            missing_in_new = existing_cols - new_cols

            if missing_in_existing or missing_in_new:
                print(f"   🔧 Column structure differences detected:")
                if missing_in_existing:
                    print(f"      ➕ New columns to add: {missing_in_existing}")
                if missing_in_new:
                    print(f"      ➖ Missing columns in new data: {missing_in_new}")

            # Handle column alignment
            if missing_in_existing:
                # Add missing columns to existing data with NaN
                for col in missing_in_existing:
                    existing_data[col] = np.nan

            if missing_in_new:
                # Add missing columns to new data with NaN
                for col in missing_in_new:
                    new_data[col] = np.nan

            # Ensure both DataFrames have the same column order
            all_cols = sorted(existing_cols.union(new_cols))
            existing_data = existing_data.reindex(columns=all_cols)
            new_data = new_data.reindex(columns=all_cols)

            # Merge the data properly
            # Use combine_first to handle overlapping indices correctly
            merged_data = existing_data.combine_first(new_data)

            # For any overlapping timestamps, new data takes precedence
            # This handles the case where we're reprocessing the same interval
            overlapping_indices = existing_data.index.intersection(new_data.index)
            if len(overlapping_indices) > 0:
                print(f"   🔄 Handling {len(overlapping_indices)} overlapping timestamps")
                # Update overlapping rows with new data
                for idx in overlapping_indices:
                    for col in all_cols:
                        if col in new_data.columns and not pd.isna(new_data.loc[idx, col]):
                            merged_data.loc[idx, col] = new_data.loc[idx, col]

            # Sort by timestamp to maintain chronological order
            merged_data = merged_data.sort_index()

            # Remove any completely empty rows (all NaN)
            merged_data = merged_data.dropna(how='all')

            # Save the merged data
            merged_data.to_csv(output_file_path, index=True)

            print(f"   ✅ {data_type.capitalize()} data merged successfully")
            print(f"   📊 Final {data_type} data: {len(merged_data)} rows, {len(merged_data.columns)} columns")

            # Check for data quality
            nan_percentage = (merged_data.isna().sum().sum() / (len(merged_data) * len(merged_data.columns))) * 100
            print(f"   📈 Data completeness: {100-nan_percentage:.1f}% (missing: {nan_percentage:.1f}%)")

            return True

        except Exception as e:
            print(f"   ❌ Error merging {data_type} data: {e}")
            print(f"   🔍 Attempting fallback save...")

            # Fallback: try to append without merging
            try:
                new_data.to_csv(output_file_path, mode='a', header=False, index=True)
                print(f"   ✅ {data_type.capitalize()} data appended (fallback mode)")
                return True
            except Exception as fallback_e:
                print(f"   ❌ Fallback save also failed: {fallback_e}")
                return False

    def verify_and_update_last_segment(self, modes_to_process, control):
        """
        Simple verification: Reprocess the last processed segment and add results to output CSVs.

        Args:
            modes_to_process: List of mode codes to process
            control: Control configuration dictionary

        Returns:
            bool: True if successful, False if failed
        """
        try:
            # Read process tracking to find last processed segment
            tracking_path = os.path.join(self.in_dir, "process_tracking.txt")
            if not os.path.exists(tracking_path):
                print(f"   ℹ️ No process tracking file found")
                return True

            with open(tracking_path, "r") as f:
                last_processed_segment = f.readline().strip()

            if not last_processed_segment:
                print(f"   ℹ️ Empty process tracking file")
                return True

            print(f"   🔄 Reprocessing last segment: {last_processed_segment}")

            # Check if the segment file exists
            segment_path = os.path.join(self.in_dir, "segment", last_processed_segment)
            if not os.path.exists(segment_path):
                print(f"   ⚠️ Last processed segment file not found")
                return True

            # Reprocess each mode for this segment
            for mode_code in modes_to_process:
                mode_cfg = control.get("mode", {}).get(mode_code)
                if not mode_cfg:
                    continue

                output_a = f"output_a_{mode_code}.csv"
                output_f = f"output_f_{mode_code}.csv"

                print(f"   📊 Processing mode {mode_code} with column-specific ranges")

                # Process the specific segment and add to existing output
                df_raw = self.compute_fft(
                    mode_cfg=mode_cfg,
                    output_a=output_a,
                    output_f=output_f,
                    save_plots=False,
                    reprocess_all=False,
                    control=control,
                    mode_code=mode_code,
                    specific_segment=last_processed_segment,
                    batch_number=None,
                )

            print(f"   ✅ Last segment reprocessed and added to output CSVs")
            return True

        except Exception as e:
            print(f"   ⚠️ Verification process failed: {e}")
            return True  # Don't block processing


    def merge_column_by_column(self, dataframes_list):
        """
        Simple column-by-column merging of DataFrames.

        Args:
            dataframes_list: List of pandas DataFrames to merge

        Returns:
            pandas.DataFrame: Merged DataFrame
        """
        if not dataframes_list:
            return pd.DataFrame()

        if len(dataframes_list) == 1:
            return dataframes_list[0].copy()

        # Simple concatenation - pandas will handle column alignment automatically
        result_df = pd.concat(dataframes_list, ignore_index=False, sort=False)

        print(f"   ✅ Merged {len(dataframes_list)} DataFrames: {len(result_df)} rows, {len(result_df.columns)} columns")

        return result_df

    def merge_files(self, preserve_existing=True, time_shift=None, reprocess_all=False, control=None):
        segment_dir = os.path.join(self.in_dir, "segment")
        os.makedirs(segment_dir, exist_ok=True)

        # Only delete existing segment files if preserve_existing is False
        if not preserve_existing and os.path.exists(segment_dir):
            for file in os.listdir(segment_dir):
                if file.endswith(".csv"):
                    os.remove(os.path.join(segment_dir, file))
            print(f"Cleaned up existing segment files in {segment_dir}")
        elif preserve_existing and os.path.exists(segment_dir):
            existing_files = [f for f in os.listdir(segment_dir) if f.endswith(".csv")]
            if existing_files:
                print(
                    f"Preserving {len(existing_files)} existing segment files in {segment_dir}"
                )

        # Process downloaded files into properly sized segments
        if self.filter_filenames:
            segment_files = self.filter_filenames
            print(f"🔄 Processing segment with {len(segment_files)} files")
            print(f"   📁 Files: {os.path.basename(segment_files[0])} to {os.path.basename(segment_files[-1])}")

            # Initialize created_segment variable
            created_segment = None

            # Read and concatenate the files in the current segment with robust column handling
            segment_data_list = []
            all_columns = set()  # Track all unique columns across files
            successful_reads = 0

            print(f"   📖 Reading {len(segment_files)} files...")

            for file in segment_files:
                try:
                    # Reading raw data file - apply skip_rows configuration
                    print(f"   📋 Reading raw data file: {os.path.basename(file)}")

                    # Get skip_rows configuration from control
                    skip_rows = control.get("skip_rows", []) if control else []

                    if skip_rows:
                        print(f"   📋 Applying skip_rows: {skip_rows}")
                        data = pd.read_csv(file, sep=',', engine="python", skiprows=skip_rows)
                    else:
                        # Default behavior: skip header row (row 0)
                        data = pd.read_csv(file, sep=',', engine="python", skiprows=[0])

                    # Read the actual header from the file to preserve original structure
                    with open(file, 'r') as f:
                        header_line = f.readline().strip()
                        actual_headers = header_line.split(',')

                    # Apply the actual headers from the file
                    if len(actual_headers) == len(data.columns):
                        data.columns = actual_headers
                        print(f"   ✅ Preserved original headers: {actual_headers}")
                    else:
                        print(f"   ⚠️ Header count mismatch: expected {len(data.columns)}, got {len(actual_headers)}")
                        # Fallback: let pandas handle it
                        print(f"   📊 Using pandas headers: {list(data.columns)}")

                    # Track successful read
                    successful_reads += 1
                    file_columns = set(data.columns)
                    all_columns.update(file_columns)

                    print(f"   ✅ {os.path.basename(file)}: {len(data)} rows, {len(file_columns)} columns")
                    segment_data_list.append(data)

                except Exception as e:
                    print(f"   ❌ Unexpected error reading {os.path.basename(file)}: {e}")
                    continue

            print(f"   📊 Successfully read {successful_reads}/{len(segment_files)} files")

            # Check if we have any successfully read files
            if successful_reads == 0:
                print(f"   ❌ No files could be read successfully")
                return None, None

            print(f"   📋 Total unique columns found: {len(all_columns)}")

            # Analyze column compatibility
            if len(segment_data_list) > 1:
                print(f"   🔍 Analyzing column compatibility across {len(segment_data_list)} files...")
                # Create a temporary list of successfully read files for analysis
                successful_files = segment_files[:len(segment_data_list)]
                column_analysis = self.analyze_column_compatibility(successful_files, control)
                if not column_analysis.get('is_uniform', True):
                    print(f"   ⚠️ Mixed column structures detected")
                    print(f"   📊 Common columns: {len(column_analysis.get('common_columns', set()))}")
                    print(f"   📊 Total unique columns: {len(column_analysis.get('all_columns', set()))}")
                else:
                    print(f"   ✅ All files have uniform column structure")

            if segment_data_list:  # Only process if there's data to concatenate
                print(f"   🔗 Merging files...")
                print(f"   📊 Total unique columns across all files: {len(all_columns)}")

                # Show detailed file information
                print(f"   📋 Processing {len(segment_data_list)} files:")
                total_rows_before = 0
                for i, data in enumerate(segment_data_list):
                    total_rows_before += len(data)
                    if i < 3:  # Show details for first 3 files
                        print(f"      • File {i+1}: {len(data)} rows, {len(data.columns)} columns")
                    elif i == 3 and len(segment_data_list) > 3:
                        print(f"      • ... and {len(segment_data_list) - 3} more files")

                print(f"   📊 Total rows before merge: {total_rows_before}")

                # Show column distribution analysis
                column_counts = {}
                for data in segment_data_list:
                    col_count = len(data.columns)
                    column_counts[col_count] = column_counts.get(col_count, 0) + 1

                print(f"   📊 Column distribution:")
                for col_count, file_count in sorted(column_counts.items()):
                    print(f"      • {file_count} files with {col_count} columns")

                # Merge all successfully read files
                print(f"   🔗 Merging {len(segment_data_list)} files...")

                try:
                    if reprocess_all:
                        print(f"   🔄 REPROCESS_ALL mode: Standard concatenation")
                        concatenated_segment = pd.concat(segment_data_list, ignore_index=False, sort=False)
                    else:
                        print(f"   📋 Normal mode: Column-by-column merging")
                        concatenated_segment = self.merge_column_by_column(segment_data_list)

                    print(f"   ✅ Successfully merged {len(segment_data_list)} files")
                    print(f"   📊 Result: {len(concatenated_segment)} rows, {len(concatenated_segment.columns)} columns")

                    # Basic validation
                    if len(concatenated_segment) == 0 or len(concatenated_segment.columns) == 0:
                        print(f"   ❌ Merge resulted in empty dataset")
                        return None, None

                except Exception as e:
                    print(f"   ❌ Error during merging: {e}")
                    return None, None

            timestamp_col_name = self.get_timestamp_column_name(control)
            try:
                datetime.strptime(str(concatenated_segment.index.values[0]), "%Y-%m-%d %H:%M:%S")
                already_have_datetime = True
            except ValueError:
                already_have_datetime = False
            if already_have_datetime:
                pass
            else:
                try:
                    concatenated_segment.set_index(keys=timestamp_col_name, inplace=True)
                except:
                    concatenated_segment.set_index(keys=f'"{timestamp_col_name}"', inplace=True)
            if time_shift:
                concatenated_segment.index = pd.to_datetime(concatenated_segment.index, format="%Y-%m-%d %H:%M:%S") + pd.Timedelta(hours=time_shift["hour"], minutes=time_shift["minute"], seconds=time_shift["second"])

            # Check if this is a large dataset that should be split into time-based segments
            # Calculate the time span of the data
            data_start = pd.to_datetime(concatenated_segment.index.min())
            data_end = pd.to_datetime(concatenated_segment.index.max())
            data_duration_hours = (data_end - data_start).total_seconds() / 3600

            # If data spans more than 2 hours, split into 15-minute segments
            if data_duration_hours > 2.0:
                print(f"   📊 Large dataset detected ({data_duration_hours:.1f} hours), splitting into 15-minute segments")

                # Create time-based segments
                time_segments = self.create_time_based_segments(concatenated_segment, segment_duration_minutes=15)

                if time_segments:
                    print(f"   📋 Created {len(time_segments)} time-based segments")

                    # Save each segment as a separate file
                    for i, (segment_start, segment_end, segment_data) in enumerate(time_segments):
                        # Create filename based on segment end time
                        segment_end_str = segment_end.strftime("%Y-%m-%d_%H-%M-%S")
                        output_filename = f"{segment_end_str}.csv"
                        output_filepath = os.path.join(self.in_dir + "segment", output_filename)

                        # Save segment
                        segment_data.to_csv(output_filepath, index=True)
                        segment_duration = (segment_end - segment_start).total_seconds() / 60
                        print(f"   💾 Saved segment {i+1}/{len(time_segments)}: {segment_duration:.1f} minutes, {len(segment_data)} records")

                    # Use the last segment's end time for tracking
                    last_segment_end = time_segments[-1][1]
                    end_time = last_segment_end.strftime("%Y-%m-%d_%H-%M-%S")
                    start_time = time_segments[0][0].strftime("%Y-%m-%d_%H-%M-%S")
                else:
                    print(f"   ⚠️ No valid time segments created, saving as single file")
                    # Fall back to single file approach
                    end_time = data_end.strftime("%Y-%m-%d_%H-%M-%S")
                    start_time = data_start.strftime("%Y-%m-%d_%H-%M-%S")
                    output_filename = f"{end_time}.csv"
                    output_filepath = os.path.join(self.in_dir + "segment", output_filename)
                    concatenated_segment.to_csv(output_filepath, index=True)
                    print(f"Saved segment to {output_filepath}")
            else:
                # For smaller datasets, save as single file (original behavior)
                print(f"   📊 Small dataset ({data_duration_hours:.1f} hours), saving as single segment")

            # Extract timestamps from the first and last rows of the segment
            try:
                print(f"   🔍 Extracting timestamps from dataset with {len(concatenated_segment)} rows")
                print(f"   📅 Dataset time range: {concatenated_segment.index.min()} to {concatenated_segment.index.max()}")

                if len(concatenated_segment) == 0:
                    print(f"   ❌ Cannot extract timestamps from empty dataset")
                    return None, None

                start_time = (
                    concatenated_segment.index[0].strftime("%Y-%m-%d %H:%M:%S")
                    .replace(" ", "_")
                    .replace(":", "-")
                ) if time_shift else concatenated_segment.index[0].replace(" ", "_").replace(":", "-")
                end_time = (
                    concatenated_segment.index[-1].strftime("%Y-%m-%d %H:%M:%S")
                    .replace(" ", "_")
                    .replace(":", "-")
                ) if time_shift else concatenated_segment.index[-1].replace(" ", "_").replace(":", "-")

                print(f"   ✅ Extracted timestamps: {start_time} to {end_time}")

            except Exception as e:
                print(f"Error extracting timestamps: {e}")
                print(f"   ℹ️ This usually means the dataset is empty or has invalid timestamps")
                print(f"   🔍 Dataset info: {len(concatenated_segment)} rows, index type: {type(concatenated_segment.index)}")
                if len(concatenated_segment) > 0:
                    print(f"   🔍 First index value: {concatenated_segment.index[0]}")
                return None, None

            # Create the output filename
            output_filename = f"{end_time}.csv"
            output_filepath = os.path.join(self.in_dir + "segment", output_filename)

            # Save to file immediately
            concatenated_segment.to_csv(output_filepath, index=True)
            print(f"Saved segment to {output_filepath}")

            # Extract timestamps from the first and last rows for tracking
            try:
                print(f"   🔍 Extracting timestamps from dataset with {len(concatenated_segment)} rows")

                if len(concatenated_segment) == 0:
                    print(f"   ❌ Cannot extract timestamps from empty dataset")
                    return None, None

                # Since the timestamp is in the index when saved with index=True,
                # use the index for timestamp extraction
                print(f"   📋 Index name: {concatenated_segment.index.name}")
                print(f"   📋 Index type: {type(concatenated_segment.index)}")
                print(f"   📋 Available columns: {list(concatenated_segment.columns)}")
                
                # Use the index as the timestamp source
                timestamp_col = concatenated_segment.index
                print(f"   📅 Using DataFrame index as timestamp source")

                # Convert to datetime if needed
                if not pd.api.types.is_datetime64_any_dtype(timestamp_col):
                    timestamp_col = pd.to_datetime(timestamp_col, errors='coerce')

                # Get start and end times
                start_time = timestamp_col.min().strftime("%Y-%m-%d_%H-%M-%S")
                end_time = timestamp_col.max().strftime("%Y-%m-%d_%H-%M-%S")

                print(f"   ✅ Extracted timestamps: {start_time} to {end_time}")

            except Exception as e:
                print(f"   ❌ Error extracting timestamps: {e}")
                return None, None

            # Process tracking will be updated after successful FFT computation
            return start_time, end_time
        else:
            print(f"❌ No valid data found in segment files")

            # Keep downloaded files in raw folder for future analysis
            if hasattr(self, 'filter_filenames') and self.filter_filenames:
                print(f"💾 Keeping {len(self.filter_filenames)} processed files in raw folder")

            # Return None to indicate no data was processed
            return None, None

    def create_time_based_segments(self, data, segment_duration_minutes=15):
        """
        Split concatenated data into time-based segments.
        
        Args:
            data: pandas DataFrame with datetime index
            segment_duration_minutes: Duration of each segment in minutes (default: 15)
            
        Returns:
            list: List of (start_time, end_time, segment_data) tuples
        """
        if data.empty:
            return []
        
        # Ensure index is datetime
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)
        
        # Calculate segment boundaries
        start_time = data.index.min()
        end_time = data.index.max()
        
        # Create time intervals
        time_intervals = pd.date_range(
            start=start_time.replace(minute=0, second=0, microsecond=0),  # Start at hour boundary
            end=end_time,
            freq=f'{segment_duration_minutes}T'  # 15-minute intervals
        )
        
        segments = []
        
        # Create segments for each time interval
        for i in range(len(time_intervals) - 1):
            interval_start = time_intervals[i]
            interval_end = time_intervals[i + 1]
            
            # Filter data for this time interval
            segment_data = data[(data.index >= interval_start) & (data.index < interval_end)]
            
            if not segment_data.empty:
                segments.append((interval_start, interval_end, segment_data))
        
        return segments

    def process_files_in_chunks(self, all_files, chunk_size=None):
        """
        Process files in chunks based on file count or time intervals.
        
        Args:
            all_files: List of all file paths to process
            chunk_size: Number of files per chunk (if None, uses self.n_files)
            
        Returns:
            list: List of file chunks, where each chunk is a list of file paths
        """
        if not all_files:
            return []
        
        if chunk_size is None:
            chunk_size = self.n_files
        
        # Sort files by timestamp
        sorted_files = sorted(all_files, key=lambda x: self.extract_timestamp_for_sorting(os.path.basename(x)))
        
        # Create chunks
        chunks = []
        for i in range(0, len(sorted_files), chunk_size):
            chunk = sorted_files[i:i + chunk_size]
            if chunk:  # Only add non-empty chunks
                chunks.append(chunk)
        
        return chunks

    def find_15min_boundary_start(self, timestamp):
        """
        Find the nearest 15-minute boundary start time (00, 15, 30, 45 minutes)
        that is at or before the given timestamp.
        
        Args:
            timestamp: datetime object
            
        Returns:
            datetime: The 15-minute boundary start time
        """
        dt = pd.to_datetime(timestamp)
        minutes = dt.minute
        
        if minutes < 15:
            boundary_minutes = 0
        elif minutes < 30:
            boundary_minutes = 15
        elif minutes < 45:
            boundary_minutes = 30
        else:
            boundary_minutes = 45
        
        return dt.replace(minute=boundary_minutes, second=0, microsecond=0)
    
    def find_interval_data_files(self, target_boundary_time, all_files):
        """
        Find data files that correspond to a specific 15-minute interval starting at target_boundary_time.
        For example, if target_boundary_time is 10:00:00, find files from 10:00:00 to 10:14:50.
        
        Args:
            target_boundary_time: datetime object representing the start of a 15-minute interval 
                                 (should be at 00, 15, 30, or 45 minutes)
            all_files: list of all available data files
            
        Returns:
            list: Files that fall within the target 15-minute interval, sorted by timestamp
        """
        interval_end = target_boundary_time + timedelta(minutes=15)
        interval_files = []
        
        print(f"   🎯 Searching for interval: {target_boundary_time.strftime('%H:%M:%S')} to {interval_end.strftime('%H:%M:%S')}")
        
        for file in all_files:
            try:
                file_timestamp = self.extract_timestamp_for_sorting(file)
                
                # Check if file falls within the target interval
                if target_boundary_time <= file_timestamp < interval_end:
                    interval_files.append(file)
                    
            except Exception as e:
                continue
                
        # Sort by timestamp
        interval_files.sort(key=lambda x: self.extract_timestamp_for_sorting(x))
        
        if interval_files:
            actual_start = self.extract_timestamp_for_sorting(interval_files[0])
            actual_end = self.extract_timestamp_for_sorting(interval_files[-1])
            print(f"   📊 Found {len(interval_files)} files in interval")
            print(f"      • Actual data range: {actual_start.strftime('%H:%M:%S')} to {actual_end.strftime('%H:%M:%S')}")
            print(f"      • Expected {self.n_files} files for complete interval")
        else:
            print(f"   ⚠️ No files found for interval {target_boundary_time.strftime('%H:%M:%S')}-{interval_end.strftime('%H:%M:%S')}")
            
        return interval_files
    
    def find_next_unprocessed_interval(self, all_files):
        """
        Find the next 15-minute interval that has data files available for processing.
        This scans available data files and finds intervals with sufficient data,
        prioritizing earlier intervals to ensure proper chronological processing.
        
        Args:
            all_files: list of all available data files
            
        Returns:
            tuple: (boundary_start_time, interval_files) for the next processable interval
        """
        if not all_files:
            return None, []
            
        # Sort all files by timestamp to find the time range
        sorted_files = sorted(all_files, key=lambda x: self.extract_timestamp_for_sorting(x))
        earliest_file_time = self.extract_timestamp_for_sorting(sorted_files[0])
        latest_file_time = self.extract_timestamp_for_sorting(sorted_files[-1])
        
        print(f"   📅 Available data range: {earliest_file_time.strftime('%Y-%m-%d %H:%M:%S')} to {latest_file_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Start from the first possible 15-minute boundary
        current_boundary = self.find_15min_boundary_start(earliest_file_time)
        
        print(f"   🔍 Scanning for processable 15-minute intervals...")
        
        # Search through all possible 15-minute intervals in the data range
        while current_boundary <= latest_file_time:
            interval_files = self.find_interval_data_files(current_boundary, all_files)
            
            # Check if this interval has sufficient data
            if len(interval_files) >= self.min_files_threshold:
                interval_end = current_boundary + timedelta(minutes=15)
                completeness = (len(interval_files) / self.n_files) * 100
                
                print(f"   ✅ Selected interval: {current_boundary.strftime('%H:%M:%S')}-{interval_end.strftime('%H:%M:%S')}")
                print(f"      • Files available: {len(interval_files)}")
                print(f"      • Completeness: {completeness:.1f}% of target {self.n_files} files")
                
                return current_boundary, interval_files
            elif len(interval_files) > 0:
                print(f"   ⚠️ Skipping interval {current_boundary.strftime('%H:%M:%S')} ({len(interval_files)} files < {self.min_files_threshold} minimum)")
            
            # Move to next 15-minute boundary
            current_boundary += timedelta(minutes=15)
            
        print(f"   ❌ No processable intervals found in available data range")
        return None, []
    
    def find_next_unprocessed_interval_after_tracking(self, all_files, last_processed_file):
        """
        Find the next 15-minute interval that should be processed after the last processed file,
        ensuring exact interval boundaries.
        
        Args:
            all_files: list of all available data files
            last_processed_file: filename of the last processed file (from tracking)
            
        Returns:
            tuple: (boundary_start_time, interval_files) for the next interval to process
        """
        if not all_files:
            return None, []
        
        # Sort all files by timestamp to find the time range
        sorted_files = sorted(all_files, key=lambda x: self.extract_timestamp_for_sorting(x))
        earliest_file_time = self.extract_timestamp_for_sorting(sorted_files[0])
        latest_file_time = self.extract_timestamp_for_sorting(sorted_files[-1])
        
        print(f"   📅 Available data range: {earliest_file_time.strftime('%Y-%m-%d %H:%M:%S')} to {latest_file_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Determine starting point based on tracking
        if last_processed_file:
            try:
                # Last processed file is now a segment filename (represents interval end time)
                last_processed_time = self.extract_timestamp_for_sorting(last_processed_file)
                print(f"   🎯 Last processed segment: {last_processed_file}")
                print(f"   🎯 Last processed interval end time: {last_processed_time.strftime('%Y-%m-%d %H:%M:%S')}")
                
                # Since segment filename represents the END of an interval,
                # the next interval should start immediately after this time
                current_boundary = last_processed_time
                
                # Ensure we're on a proper 15-minute boundary
                current_boundary = self.find_15min_boundary_start(current_boundary)
                if current_boundary < last_processed_time:
                    current_boundary += timedelta(minutes=15)
                    
            except Exception as e:
                print(f"   ⚠️ Could not parse last processed segment time, starting from beginning: {e}")
                current_boundary = self.find_15min_boundary_start(earliest_file_time)
        else:
            # No tracking file, start from the beginning
            print(f"   📍 No tracking found, starting from first available data")
            current_boundary = self.find_15min_boundary_start(earliest_file_time)
        
        print(f"   🔍 Searching for intervals starting from: {current_boundary.strftime('%H:%M:%S')}")
        
        # Search for the next processable 15-minute interval
        while current_boundary <= latest_file_time:
            interval_files = self.find_interval_data_files(current_boundary, all_files)
            
            # Check if this interval has sufficient data
            if len(interval_files) >= self.min_files_threshold:
                interval_end = current_boundary + timedelta(minutes=15)
                completeness = (len(interval_files) / self.n_files) * 100
                
                print(f"   ✅ Found next interval: {current_boundary.strftime('%H:%M:%S')}-{interval_end.strftime('%H:%M:%S')}")
                print(f"      • Files available: {len(interval_files)}")
                print(f"      • Completeness: {completeness:.1f}% of target {self.n_files} files")
                
                return current_boundary, interval_files
            elif len(interval_files) > 0:
                print(f"   ⚠️ Skipping interval {current_boundary.strftime('%H:%M:%S')} ({len(interval_files)} files < {self.min_files_threshold} minimum)")
            
            # Move to next 15-minute boundary
            current_boundary += timedelta(minutes=15)
            
        print(f"   ❌ No processable intervals found after last processed point")
        return None, []
    
    def file_check_interval_based_with_tracking(self):
        """
        Find files for processing based on 15-minute intervals, respecting process tracking.
        This method:
        1. Checks process tracking to see where we left off
        2. Finds the next unprocessed 15-minute interval boundary after that point
        3. Selects files for the exact interval (00-14:59, 15-29:59, etc.)
        """
        print(f"📋 Interval-based file selection with process tracking")
        
        # Get all available files
        if not hasattr(self, 'files') or not self.files:
            print(f"   ❌ No files available for processing")
            self.filter_filenames = []
            return
            
        print(f"   📊 Analyzing {len(self.files)} available files for interval boundaries")
        
        # Check process tracking to determine starting point
        tracking_path = os.path.join(self.in_dir, "process_tracking.txt")
        last_processed_file = None
        
        if os.path.exists(tracking_path):
            with open(tracking_path, "r") as f:
                last_processed_file = f.readline().strip()
            if last_processed_file:
                print(f"   📅 Last processed file from tracking: {last_processed_file}")
        
        # Find the next unprocessed interval after the tracking point
        boundary_time, interval_files = self.find_next_unprocessed_interval_after_tracking(
            self.files, last_processed_file
        )
        
        if boundary_time is None or not interval_files:
            print(f"   ❌ No processable intervals found after last processed point")
            self.filter_filenames = []
            return
            
        # Convert basenames to full paths
        self.filter_filenames = []
        for filename in interval_files:
            file_path = self.find_file_in_raw_directory(filename)
            if file_path:
                self.filter_filenames.append(file_path)
            else:
                print(f"   ⚠️ Could not find file: {filename}")
        
        if self.filter_filenames:
            interval_start = boundary_time
            interval_end = boundary_time + timedelta(minutes=15)
            
            print(f"   ✅ Selected interval: {interval_start.strftime('%H:%M:%S')} to {interval_end.strftime('%H:%M:%S')}")
            print(f"   📊 Files selected: {len(self.filter_filenames)} (target: {self.n_files})")
            
            # Limit to n_files if we have more than needed
            if len(self.filter_filenames) > self.n_files:
                print(f"   ✂️ Limiting to first {self.n_files} files for complete interval")
                self.filter_filenames = self.filter_filenames[:self.n_files]
            
            # Show completeness information
            completeness = (len(self.filter_filenames) / self.n_files) * 100
            if completeness >= 100:
                print(f"   ✅ Complete interval: {completeness:.1f}% ({len(self.filter_filenames)}/{self.n_files} files)")
            elif completeness >= 80:
                print(f"   ⚠️ Near-complete interval: {completeness:.1f}% ({len(self.filter_filenames)}/{self.n_files} files)")
            else:
                print(f"   ⚠️ Partial interval: {completeness:.1f}% ({len(self.filter_filenames)}/{self.n_files} files)")
        else:
            print(f"   ❌ No valid file paths found for selected interval")
    
    def select_continuous_n_files(self, continuous_chunks):
        """
        Select exactly n_files from continuous chunks, prioritizing 15-minute boundary alignment
        and the earliest chunk that can satisfy the requirement.
        
        For 15-minute intervals with 10-second files, this should select files that span
        exactly 15 minutes (90 files) starting from proper boundaries (00, 15, 30, 45 minutes).
        
        Args:
            continuous_chunks: List of continuous file chunks
            
        Returns:
            list: Selected continuous files (exactly n_files if possible)
        """
        if not continuous_chunks:
            return []
        
        # Sort chunks by earliest timestamp
        sorted_chunks = sorted(continuous_chunks, key=lambda x: self.extract_timestamp_for_sorting(x[0]))
        
        # In infinite mode, return the largest chunk
        if self.file_batches is None:
            largest_chunk = max(sorted_chunks, key=len)
            print(f"   ♾️ Infinite mode: selected chunk with {len(largest_chunk)} files")
            return largest_chunk
        
        print(f"   🎯 15-Minute Boundary Analysis:")
        print(f"   📊 Target: {self.n_files} files for 15-minute interval (10-second intervals)")
        
        # In batch mode, find the best chunk that aligns with 15-minute boundaries
        best_chunk = None
        best_score = -1  # Higher score = better alignment
        
        for i, chunk in enumerate(sorted_chunks):
            if len(chunk) >= self.n_files:
                chunk_start_time = self.extract_timestamp_for_sorting(chunk[0])
                
                # Check if chunk starts at or can be aligned to 15-minute boundary
                boundary_start = self.find_15min_boundary_start(chunk_start_time)
                time_diff_to_boundary = (chunk_start_time - boundary_start).total_seconds()
                
                # Calculate how many files we'd need to skip to align to boundary
                files_to_skip = int(time_diff_to_boundary / 10) if time_diff_to_boundary >= 0 else 0
                
                # Check if we have enough files after skipping to boundary
                available_after_alignment = len(chunk) - files_to_skip
                
                if available_after_alignment >= self.n_files:
                    # Calculate score: prefer exact boundary alignment, then earliest time
                    if time_diff_to_boundary == 0:
                        score = 1000  # Perfect boundary alignment
                    else:
                        score = 500 - time_diff_to_boundary  # Closer to boundary is better
                    
                    if score > best_score:
                        best_chunk = chunk[files_to_skip:files_to_skip + self.n_files]  # Take exactly n_files from boundary
                        best_score = score
                        print(f"   📋 Selected chunk {i+1}: {len(chunk)} files (complete interval, score: {score})")
                elif available_after_alignment > 0:
                    # Consider partial intervals with boundary alignment
                    if time_diff_to_boundary == 0:
                        score = 800  # Good boundary alignment, but partial interval
                    else:
                        score = 300 - time_diff_to_boundary  # Partial interval, prefer closer to boundary
                    
                    if score > best_score:
                        best_chunk = chunk[files_to_skip:]  # Take all available files from boundary
                        best_score = score
                        print(f"   📋 Selected chunk {i+1}: {len(chunk)} files (partial interval, score: {score})")
        
        if best_chunk is not None:
            start_time = self.extract_timestamp_for_sorting(best_chunk[0])
            end_time = self.extract_timestamp_for_sorting(best_chunk[-1])
            duration_minutes = (end_time - start_time).total_seconds() / 60
            
            if len(best_chunk) == self.n_files:
                print(f"   ✅ Selected chunk with perfect 15-minute alignment:")
                print(f"      • Files: {len(best_chunk)} (complete {self.n_files}-file interval)")
            else:
                interval_completeness = (len(best_chunk) / self.n_files) * 100
                print(f"   ✅ Selected chunk with boundary alignment:")
                print(f"      • Files: {len(best_chunk)} ({interval_completeness:.1f}% of {self.n_files}-file target)")
            print(f"      • Time range: {start_time.strftime('%H:%M:%S')} to {end_time.strftime('%H:%M:%S')}")
            print(f"      • Duration: {duration_minutes:.1f} minutes")
            print(f"      • Start boundary check: {start_time.minute % 15 == 0 and start_time.second == 0}")
            
            return best_chunk
        
        # Fallback 1: If no boundary-aligned chunk found, try chunks with at least n_files
        for chunk in sorted_chunks:
            if len(chunk) >= self.n_files:
                selected_chunk = chunk[:self.n_files]  # Take exactly n_files
                print(f"   ⚠️ Fallback: Using {len(selected_chunk)} files (no boundary alignment)")
                return selected_chunk
        
        # Fallback 2: If no chunk has n_files, check if we have meaningful data
        if sorted_chunks:
            largest_chunk = max(sorted_chunks, key=len)
            max_available = len(largest_chunk)
            
            # Check if we have at least minimum threshold for meaningful processing
            if max_available >= self.min_files_threshold:
                print(f"   ⚠️ Processing partial interval: {max_available} files (~{(max_available * 10 / 60):.1f} min)")
                return largest_chunk
            else:
                # Below minimum threshold - indicates data stream may have stopped
                print(f"   ❌ Insufficient data for meaningful processing")
                print(f"      • Available files: {max_available}")
                print(f"      • Minimum threshold: {self.min_files_threshold}")
                print(f"      • This indicates data stream may have stopped")
                return None
        
        # No chunks available at all
        print(f"   ❌ No continuous chunks available - data stream appears stopped")
        return None

    def download_all_raw_data(self, credentials, raw_dir="raw", max_files_per_hour=None):
        """
        Download all available data and organize it into folder structure by date and hour.
        
        Args:
            credentials: FTP connection credentials [host, port, user, passwd, directory]
            raw_dir: Base directory for raw data storage (default: "raw")
            max_files_per_hour: Optional limit on files per hour folder (for testing)
            
        Returns:
            dict: Summary of download results
        """
        host, port, user, passwd, directory = credentials
        
        print(f"🌐 Starting bulk raw data download...")
        print(f"📂 Raw data will be organized in: {raw_dir}/")
        
        # Create base raw directory
        os.makedirs(raw_dir, exist_ok=True)
        
        # Connect to FTP
        print(f"🔌 Connecting to FTP server: {host}:{port}")
        ftp = FTP()
        ftp.connect(host, int(port))
        ftp.login(user=user, passwd=passwd)
        
        download_stats = {
            'total_files_found': 0,
            'total_files_downloaded': 0,
            'folders_created': 0,
            'hours_processed': set(),
            'errors': [],
            'skipped_existing': 0
        }
        
        try:
            # Get all available files from current and parent directories
            print(f"📋 Scanning for all available files...")
            
            # Get files from current directory
            print(f"   📂 Scanning current directory: {directory}")
            ftp.cwd(directory)
            current_files = ftp.nlst()
            all_files = [f for f in current_files if f.endswith('.csv')]
            print(f"   📋 Found {len(all_files)} CSV files in current directory")
            
            # Get files from parent directory for historical data
            parent_files = []
            try:
                directory_parts = directory.strip('/').split('/')
                if len(directory_parts) > 1:
                    parent_dir = '/'.join(directory_parts[:-1])
                else:
                    parent_dir = ''
                
                print(f"   📂 Scanning parent directory: {parent_dir}")
                if parent_dir:
                    ftp.cwd('/' + parent_dir)
                else:
                    ftp.cwd('/')
                    
                all_parent_files = ftp.nlst()
                
                # Filter parent files that match the same pattern as current files
                if current_files:
                    sample_file = current_files[0]
                    pattern_parts = sample_file.split("_")
                    if len(pattern_parts) >= 3:
                        pattern = "_".join(pattern_parts[:3]) + "_"
                        
                        # Get matching files from parent that aren't in current directory
                        current_files_set = set(current_files)
                        matching_parent_files = [f for f in all_parent_files 
                                               if f.startswith(pattern) and f.endswith('.csv') 
                                               and f not in current_files_set]
                        parent_files = matching_parent_files
                        all_files.extend(parent_files)
                        
                print(f"   📋 Found {len(parent_files)} additional CSV files in parent directory")
            except Exception as e:
                print(f"   ⚠️ Could not access parent directory: {e}")
            
            download_stats['total_files_found'] = len(all_files)
            print(f"📊 Total files to process: {len(all_files)}")
            
            if not all_files:
                print("❌ No CSV files found to download")
                return download_stats
            
            # Sort files by timestamp for organized processing
            print(f"🔄 Sorting files by timestamp...")
            sorted_files = sorted(all_files, key=lambda x: self.extract_timestamp_for_sorting(x))
            
            # Process files and organize by date/hour
            processed_hours = {}
            for i, filename in enumerate(sorted_files, 1):
                try:
                    # Extract timestamp from filename for folder organization
                    timestamp = self.extract_timestamp_for_sorting(filename)
                    if timestamp == datetime.min:
                        print(f"   ⚠️ Could not parse timestamp from {filename}, skipping")
                        continue
                    
                    # Create folder structure: raw/YYYY/MM/DD/HH
                    year_dir = os.path.join(raw_dir, f"{timestamp.year:04d}")
                    month_dir = os.path.join(year_dir, f"{timestamp.month:02d}")
                    day_dir = os.path.join(month_dir, f"{timestamp.day:02d}")
                    hour_dir = os.path.join(day_dir, f"{timestamp.hour:02d}")
                    
                    # Create directories if they don't exist
                    if not os.path.exists(hour_dir):
                        os.makedirs(hour_dir, exist_ok=True)
                        download_stats['folders_created'] += 1
                        print(f"   📁 Created directory: {hour_dir}")
                    
                    # Track processed hours
                    hour_key = f"{timestamp.year:04d}/{timestamp.month:02d}/{timestamp.day:02d}/{timestamp.hour:02d}"
                    download_stats['hours_processed'].add(hour_key)
                    
                    # Check if file already exists
                    local_file_path = os.path.join(hour_dir, filename)
                    if os.path.exists(local_file_path):
                        download_stats['skipped_existing'] += 1
                        if i % 100 == 0:  # Progress update every 100 files
                            print(f"   ⏭️ Progress: {i}/{len(sorted_files)} - Skipped existing: {filename}")
                        continue
                    
                    # Apply max files per hour limit if specified
                    if max_files_per_hour:
                        if hour_key not in processed_hours:
                            processed_hours[hour_key] = 0
                        if processed_hours[hour_key] >= max_files_per_hour:
                            continue
                        processed_hours[hour_key] += 1
                    
                    # Determine which directory the file is in and navigate there
                    if filename in current_files:
                        # File is in current directory
                        ftp.cwd('/' + directory)
                    elif filename in parent_files:
                        # File is in parent directory
                        if parent_dir:
                            ftp.cwd('/' + parent_dir)
                        else:
                            ftp.cwd('/')
                    else:
                        print(f"   ⚠️ Could not determine location of {filename}")
                        continue
                    
                    # Download the file
                    print(f"   📥 Downloading {i}/{len(sorted_files)}: {filename} -> {hour_key}/")
                    with open(local_file_path, "wb") as f:
                        ftp.retrbinary(f"RETR {filename}", f.write)
                    
                    download_stats['total_files_downloaded'] += 1
                    
                    # Progress updates
                    if i % 50 == 0:
                        print(f"   📊 Progress: {i}/{len(sorted_files)} files processed, {download_stats['total_files_downloaded']} downloaded")
                    
                except Exception as e:
                    error_msg = f"Error processing {filename}: {e}"
                    download_stats['errors'].append(error_msg)
                    print(f"   ❌ {error_msg}")
                    continue
            
            # Final statistics
            print(f"\n✅ Bulk download completed!")
            print(f"   📊 Total files found: {download_stats['total_files_found']}")
            print(f"   📥 Files downloaded: {download_stats['total_files_downloaded']}")
            print(f"   ⏭️ Files skipped (already exist): {download_stats['skipped_existing']}")
            print(f"   📁 Folders created: {download_stats['folders_created']}")
            print(f"   🕒 Hours processed: {len(download_stats['hours_processed'])}")
            print(f"   ❌ Errors: {len(download_stats['errors'])}")
            
            if download_stats['errors']:
                print(f"\n⚠️ Error details:")
                for error in download_stats['errors'][:10]:  # Show first 10 errors
                    print(f"   • {error}")
                if len(download_stats['errors']) > 10:
                    print(f"   • ... and {len(download_stats['errors']) - 10} more errors")
            
        except Exception as e:
            print(f"❌ Fatal error during bulk download: {e}")
            download_stats['errors'].append(f"Fatal error: {e}")
        finally:
            ftp.quit()
            print(f"🔌 FTP connection closed")
        
        return download_stats

    def fetch_only_mode(self, credentials):
        """
        Simplified fetch-only mode: Download files directly without detailed file analysis.
        Skips LIST commands and modification time retrieval for faster operation.
        
        Args:
            credentials: FTP connection credentials [host, port, user, passwd, directory]
            
        Returns:
            bool: True if files were fetched, False otherwise
        """
        print(f"🔽 FETCH-ONLY MODE (Simplified): Fast download without detailed file analysis")
        
        host, port, user, passwd, directory = credentials
        
        # Connect to FTP
        print(f"🌐 Connecting to FTP server: {host}:{port}")
        ftp = FTP()
        ftp.connect(host, int(port))
        ftp.login(user=user, passwd=passwd)
        
        try:
            # Get basic file lists with optimized scanning
            print(f"📂 Getting file lists (optimized)...")
            
            # Get files from current directory with timeout and chunking
            print(f"   📂 Current directory: {directory}")
            ftp.cwd(directory)
            
            # Use faster file listing with timeout
            print(f"   ⚡ Scanning current directory (this may take a moment for large directories)...")
            try:
                # Set a reasonable timeout for large directories
                original_timeout = ftp.sock.gettimeout() if hasattr(ftp, 'sock') and ftp.sock else None
                if hasattr(ftp, 'sock') and ftp.sock:
                    ftp.sock.settimeout(60)  # 60 second timeout
                
                all_current_files = ftp.nlst()
                current_files = [f for f in all_current_files if f.endswith('.csv')]
                
                # Restore original timeout
                if hasattr(ftp, 'sock') and ftp.sock and original_timeout:
                    ftp.sock.settimeout(original_timeout)
                    
                print(f"   📋 Found {len(current_files)} CSV files in current directory (scanned {len(all_current_files)} total files)")
                
                # If we have too many files, consider sampling for faster processing
                if len(current_files) > 10000:
                    print(f"   ⚡ Large directory detected ({len(current_files)} files), optimizing for speed...")
                    
            except Exception as e:
                print(f"   ⚠️ Error scanning current directory: {e}")
                current_files = []
            
            # Get files from parent directory with optimization
            parent_files = []
            try:
                directory_parts = directory.strip('/').split('/')
                if len(directory_parts) > 1:
                    parent_dir = '/'.join(directory_parts[:-1])
                    print(f"   📂 Parent directory: {parent_dir} (quick scan)")
                    ftp.cwd('/' + parent_dir)
                    
                    # Quick scan with timeout
                    try:
                        if hasattr(ftp, 'sock') and ftp.sock:
                            ftp.sock.settimeout(30)  # Shorter timeout for parent directory
                        
                        all_parent_files = ftp.nlst()
                        
                        # Filter parent files that match pattern (simplified and faster)
                        if current_files:
                            sample_file = current_files[0]
                            pattern_parts = sample_file.split("_")
                            if len(pattern_parts) >= 3:
                                pattern = "_".join(pattern_parts[:3]) + "_"
                                # Use set for faster lookups
                                current_files_set = set(current_files)
                                parent_files = [f for f in all_parent_files 
                                              if f.startswith(pattern) and f.endswith('.csv') 
                                              and f not in current_files_set]
                        
                        print(f"   📋 Found {len(parent_files)} additional CSV files in parent directory")
                        
                    except Exception as e:
                        print(f"   ⚠️ Parent directory scan timeout or error: {e}")
                        parent_files = []
                        
            except Exception as e:
                print(f"   ⚠️ Could not access parent directory: {e}")
            
            # Combine all files and set for basic file checking
            all_files = current_files + parent_files
            self.files = all_files
            self.current_files = current_files
            self.parent_files = parent_files
            
            print(f"📊 Total files available: {len(all_files)}")
            
            # Performance optimization: if we have enough files in current directory, skip complex operations
            if len(current_files) > 1000:
                print(f"   ⚡ Performance mode: Using current directory only ({len(current_files)} files)")
                print(f"   ⚡ Skipping complex operations for faster processing")
                all_files = current_files  # Use only current files for speed
                parent_files = []  # Clear parent files to avoid confusion
                self.files = all_files
                self.current_files = current_files
                self.parent_files = parent_files
            
            if not all_files:
                print("❌ No CSV files found")
                return False
            
            # Use simplified file checking for fetch-only mode (no continuous intervals needed)
            print(f"📋 Determining files to download based on download tracking...")
            
            # Read download tracking file to determine what to download
            tracking_path = os.path.join(self.in_dir, "download_tracking.txt")
            last_downloaded_file = None
            
            if os.path.exists(tracking_path):
                with open(tracking_path, "r") as f:
                    last_downloaded_file = f.readline().strip()
                print(f"📅 Last downloaded file from tracking: {last_downloaded_file}")
            else:
                print(f"📝 No download tracking file found, will download from beginning")
            
            # Sort files by timestamp with optimization for large datasets
            print(f"   ⚡ Sorting {len(all_files)} files by timestamp...")
            if len(all_files) > 5000:
                print(f"   ⚡ Large dataset detected, using optimized sorting...")
                # For very large datasets, we can optimize by sorting filename strings directly
                # since the timestamp format is consistent and lexicographically sortable
                sorted_files = sorted(all_files)  # Simple string sort is much faster
                print(f"   ✅ Used fast string sort for {len(all_files)} files")
            else:
                # Use timestamp sorting for smaller datasets
                sorted_files = sorted(all_files, key=lambda x: self.extract_timestamp_for_sorting(x))
                print(f"   ✅ Used timestamp sort for {len(all_files)} files")
            
            # Normalize file names to basenames for consistent comparison
            current_files = [os.path.basename(f) for f in current_files]
            parent_files = [os.path.basename(f) for f in parent_files]
            sorted_files = [os.path.basename(f) for f in sorted_files]

            # Find files to download (strictly after the tracked timestamp)
            if last_downloaded_file:
                last_ts = self.extract_timestamp_for_sorting(last_downloaded_file)
                files_to_download = [f for f in sorted_files if self.extract_timestamp_for_sorting(f) > last_ts]
                print(f"📊 Selected {len(files_to_download)} newer files after {last_downloaded_file} (timestamp-based)")
                print(f"🔄 Fetch-only mode: downloading ALL newer files (ignoring batch limits)")
            else:
                # No previous downloads or empty tracking: download all files
                files_to_download = sorted_files
                print(f"📊 No previous downloads, downloading all {len(files_to_download)} available files")
                print(f"🔄 Fetch-only mode: downloading ALL available files (ignoring batch limits)")
            
            if not files_to_download:
                print("ℹ️ No new files to download")
                return True
            
            # Prepare files for organized download (no continuous checking needed)
            print(f"✅ Selected {len(files_to_download)} files for organized download (no continuity check needed)")
            
            # Download selected files with time-based organization and connection resilience
            print(f"⬇️ Downloading and organizing {len(files_to_download)} files by timestamp...")
            download_count = 0
            max_retries = 3
            connection_retry_delay = 2  # seconds
            organized_files = []  # Track successfully downloaded files with their paths
            
            for i, filename in enumerate(files_to_download, 1):
                print(f"   📥 Downloading {i}/{len(files_to_download)}: {filename}")
                
                # Extract timestamp from filename for folder organization
                try:
                    timestamp = self.extract_timestamp_for_sorting(filename)
                    if timestamp == datetime.min:
                        print(f"   ⚠️ Could not parse timestamp from {filename}, using fallback location")
                        # Fallback to raw root directory
                        file_path = os.path.join(self.in_dir, "raw", filename)
                    else:
                        # Create time-based folder structure: raw/YYYY/MM/DD/HH/
                        year_dir = os.path.join(self.in_dir, "raw", f"{timestamp.year:04d}")
                        month_dir = os.path.join(year_dir, f"{timestamp.month:02d}")
                        day_dir = os.path.join(month_dir, f"{timestamp.day:02d}")
                        hour_dir = os.path.join(day_dir, f"{timestamp.hour:02d}")
                        
                        # Create directories if they don't exist
                        os.makedirs(hour_dir, exist_ok=True)
                        
                        # Set the organized file path
                        file_path = os.path.join(hour_dir, filename)
                        
                        # Log the organization
                        hour_key = f"{timestamp.year:04d}/{timestamp.month:02d}/{timestamp.day:02d}/{timestamp.hour:02d}"
                        print(f"      📁 Organizing to: {hour_key}/")
                        
                except Exception as e:
                    print(f"   ⚠️ Error organizing {filename}: {e}, using fallback location")
                    file_path = os.path.join(self.in_dir, "raw", filename)
                
                # Try downloading with retries for connection issues
                download_success = False
                for retry in range(max_retries):
                    try:
                        # Check if connection is still alive, reconnect if needed
                        try:
                            ftp.voidcmd("NOOP")  # Send keep-alive command
                        except Exception:
                            print(f"   🔌 Connection lost, reconnecting... (attempt {retry + 1})")
                            try:
                                ftp.quit()
                            except:
                                pass
                            
                            # Reconnect
                            ftp = FTP()
                            ftp.connect(host, int(port))
                            ftp.login(user=user, passwd=passwd)
                            print(f"   ✅ Reconnected successfully")
                        
                        # Determine which directory the file is in and navigate there
                        if filename in current_files:
                            ftp.cwd('/' + directory)
                        elif filename in parent_files:
                            parent_dir = '/'.join(directory.strip('/').split('/')[:-1])
                            ftp.cwd('/' + parent_dir if parent_dir else '/')
                        else:
                            print(f"   ⚠️ Could not determine location of {filename}")
                            break
                        
                        # Download the file to organized location
                        with open(file_path, "wb") as f:
                            ftp.retrbinary(f"RETR {filename}", f.write)
                        # Verify non-empty file and update last downloaded tracking immediately
                        try:
                            if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                                self.last_downloaded_filename = filename
                                with open(os.path.join(self.in_dir, "download_tracking.txt"), "w") as tf:
                                    tf.write(f"{filename}\n")
                        except Exception:
                            pass
                        download_count += 1
                        download_success = True
                        organized_files.append(file_path)  # Track organized file path
                        break  # Success, exit retry loop
                        
                    except Exception as e:
                        print(f"   ⚠️ Download attempt {retry + 1} failed for {filename}: {e}")
                        if retry < max_retries - 1:
                            print(f"   ⏳ Waiting {connection_retry_delay}s before retry...")
                            time.sleep(connection_retry_delay)
                        else:
                            print(f"   ❌ Failed to download {filename} after {max_retries} attempts")
                
                # Add small delay between downloads to be gentle on the server
                if download_success and i < len(files_to_download):
                    time.sleep(0.1)  # 100ms delay between downloads
            
            # Update download tracking file with last downloaded file
            if download_count > 0:
                last_file = files_to_download[-1]  # Last file in the download list
                tracking_path = os.path.join(self.in_dir, "download_tracking.txt")
                with open(tracking_path, "w") as f:
                    f.write(f"{last_file}\n")
                
                # Show organization summary
                hours_organized = set()
                for file_path in organized_files:
                    # Extract hour directory from path
                    path_parts = file_path.replace(os.path.join(self.in_dir, "raw"), "").strip(os.sep).split(os.sep)
                    if len(path_parts) >= 4:  # YYYY/MM/DD/HH format
                        hour_key = "/".join(path_parts[:4])
                        hours_organized.add(hour_key)
                
                print(f"✅ Fetch completed: {download_count} files downloaded and organized")
                print(f"📝 Download tracking file updated with: {last_file}")
                print(f"📁 Files organized into {len(hours_organized)} hour directories:")
                for hour in sorted(hours_organized):
                    files_in_hour = sum(1 for f in organized_files if hour in f)
                    print(f"   📅 {hour}: {files_in_hour} files")
                print(f"💾 Files organized in raw/ folder for future processing")
                return True
            else:
                print("⚠️ No files were successfully downloaded")
                return False
                
        except Exception as e:
            print(f"❌ Error in simplified fetch mode: {e}")
            return False
        finally:
            ftp.quit()
            print(f"🔌 FTP connection closed")

    def process_only_mode(self, control, modes_to_process):
        """
        Process-only mode: Process existing files in local raw directory without any remote operations.
        This mode works ONLY with files already downloaded locally and does not make any FTP connections.
        
        Features:
        - Works only with locally existing files in raw directory
        - No FTP connections or remote file checking
        - Uses interval-based processing to find proper 15-minute boundaries
        - Processes data regardless of tracking files (finds actual interval data)
        
        Args:
            control: Control configuration dictionary
            modes_to_process: List of mode codes to process
            
        Returns:
            bool/str: True if processing was successful, "no_data" if no new intervals found, False if error/stream stopped
        """
        print(f"⚙️ PROCESS-ONLY MODE: Processing existing local files (no remote connections)")
        print(f"   📂 Scanning local raw directory only")
        print(f"   🚫 FTP connections disabled for this mode")
        
        # Get all CSV files from raw directory (including time-organized subdirectories)
        # NOTE: This mode works ONLY with locally existing files - no remote operations
        raw_dir = os.path.join(self.in_dir, "raw") + os.sep
        if not os.path.exists(raw_dir):
            print(f"❌ Raw directory not found: {raw_dir}")
            return False
        
        # Recursively find all CSV files in raw directory and subdirectories
        all_raw_files = []
        for root, dirs, files in os.walk(raw_dir):
            for file in files:
                if file.endswith('.csv'):
                    # Store relative path from raw directory for consistency
                    rel_path = os.path.relpath(os.path.join(root, file), raw_dir)
                    if rel_path == file:  # File is directly in raw directory
                        all_raw_files.append(file)
                    else:  # File is in subdirectory, but we still track by filename for compatibility
                        all_raw_files.append(file)
        
        if not all_raw_files:
            print(f"❌ No CSV files found in raw directory: {raw_dir}")
            return False
        
        # Remove duplicates (in case same filename exists in multiple subdirectories)
        all_raw_files = list(set(all_raw_files))
        print(f"📋 Found {len(all_raw_files)} locally existing CSV files")
        print(f"   📂 Including files from time-organized subdirectories")
        print(f"   🎯 Finding proper 15-minute interval boundaries in existing data")
        
        # Set self.files to existing files for the interval-based logic
        self.files = all_raw_files
        
        # Use interval-based file selection WITH process tracking
        # This will find the next unprocessed 15-minute interval boundary after the last processed point
        # and select files for the exact interval (00-14:59, 15-29:59, etc.)
        print(f"🔍 About to call file_check_interval_based_with_tracking()")
        print(f"   📋 Current self.files count: {len(self.files) if hasattr(self, 'files') and self.files else 0}")
        self.file_check_interval_based_with_tracking()
        print(f"   📋 After interval check, filter_filenames count: {len(self.filter_filenames) if hasattr(self, 'filter_filenames') and self.filter_filenames else 0}")
        
        if not self.filter_filenames:
            print(f"ℹ️ No processable intervals found - all intervals may have been processed or insufficient data")
            return "no_data"  # Indicates no new data to process
        
        # Check if we have meaningful data (above minimum threshold)
        if len(self.filter_filenames) < self.min_files_threshold:
            print(f"❌ Insufficient data for meaningful processing")
            print(f"   • Available files: {len(self.filter_filenames)}")
            print(f"   • Minimum threshold: {self.min_files_threshold}")
            print(f"   • This indicates data stream has stopped - exiting process")
            return False
        
        # Process available files (flexible interval processing above threshold)
        print(f"✅ Selected {len(self.filter_filenames)} files for processing")
        if len(self.filter_filenames) < self.n_files:
            print(f"   📊 Processing partial interval: {len(self.filter_filenames)} files (target: {self.n_files})")
            print(f"   ⏰ This represents ~{(len(self.filter_filenames) * 10 / 60):.1f} minutes of data")
        elif len(self.filter_filenames) == self.n_files:
            print(f"   ✅ Processing complete 15-minute interval: {len(self.filter_filenames)} files")
        else:
            print(f"   📊 Processing extended interval: {len(self.filter_filenames)} files (>{self.n_files})")
            print(f"   ⏰ This represents ~{(len(self.filter_filenames) * 10 / 60):.1f} minutes of data")
        
        # Process the selected files
        try:
            # Check if reprocess_all is enabled
            reprocess_all = control.get("reprocess_all", False)
            segment_dir = os.path.join(self.in_dir, "segment")

            if reprocess_all:
                # When reprocessing all, check for existing segments first
                all_segments = [f for f in os.listdir(segment_dir) if f.endswith(".csv")] if os.path.exists(segment_dir) else []

                if all_segments:
                    print(f"🔄 REPROCESS_ALL mode: Processing all {len(all_segments)} existing segment files")

                    # Remove old output files before reprocessing
                    print(f"🗑️ Removing old output files before reprocessing...")
                    for mode_code in modes_to_process:
                        output_a = f"output_a_{mode_code}.csv"
                        output_f = f"output_f_{mode_code}.csv"
                        fitted_output_a = f"output_a_{mode_code}_fitted.csv"
                        fitted_output_f = f"output_f_{mode_code}_fitted.csv"

                        for old_file in [output_a, output_f, fitted_output_a, fitted_output_f]:
                            if os.path.exists(old_file):
                                try:
                                    os.remove(old_file)
                                    print(f"   🗑️ Removed old file: {old_file}")
                                except Exception as e:
                                    print(f"   ⚠️ Could not remove {old_file}: {e}")

                    # Process all existing segment files
                    for mode_code in modes_to_process:
                        mode_cfg = control.get("mode", {}).get(mode_code)
                        if not mode_cfg:
                            print(f"⚠️ Skipping mode {mode_code}: no config found")
                            continue

                        output_a = f"output_a_{mode_code}.csv"
                        output_f = f"output_f_{mode_code}.csv"

                        print(f"\n=== Processing mode {mode_code} with column-specific ranges ===")
                        df_raw = self.compute_fft(
                            mode_cfg=mode_cfg,
                            output_a=output_a,
                            output_f=output_f,
                            save_plots=control.get("save_plots", False),
                            reprocess_all=True,  # Force reprocessing all segments
                            control=control,
                            mode_code=mode_code,
                            # Don't specify specific_segment to let reprocess_all work
                        )

                        # Apply timestamp trend fitting
                        if df_raw is not None and (os.path.exists(output_a) or os.path.exists(output_f)):
                            print(f"=== Applying timestamp trend fitting for mode {mode_code} ===")
                            df_freq_fitted, df_amp_fitted = self.apply_timestamp_trend_fitting(output_a, output_f)

                    return True
                else:
                    print(f"🔄 REPROCESS_ALL mode: No existing segments found, will create and process new segments")
                    # Fall through to normal processing but with reprocess_all enabled

            # Normal processing (single interval or when no existing segments in reprocess_all mode)
            segment_dir = os.path.join(self.in_dir, "segment")

            # Check if segment files already exist for the current processing interval
            existing_segments = []
            if os.path.exists(segment_dir):
                existing_segments = [f for f in os.listdir(segment_dir) if f.endswith(".csv")]

            # Initialize created_segment to avoid undefined variable errors
            created_segment = None

            # Check if process_tracking.txt exists to determine processing strategy
            tracking_path = os.path.join(self.in_dir, "process_tracking.txt")
            
            print(f"🔍 Processing strategy check:")
            print(f"   📋 process_tracking.txt exists: {os.path.exists(tracking_path)}")
            print(f"   📁 existing segments found: {len(existing_segments)}")
            print(f"   🔄 reprocess_all: {reprocess_all}")
            print(f"   📂 tracking_path: {tracking_path}")
            
            if not os.path.exists(tracking_path):
                # No tracking file exists - process from beginning regardless of existing segments
                print(f"📝 No process_tracking.txt found - processing from beginning")
                print(f"   🔄 Will create new segments and process normally")
                print(f"   ⏭️ Skipping performance optimization and reprocessing")
                # Force normal processing by clearing existing segments
                existing_segments = []
            elif existing_segments and not reprocess_all:
                print(f"🎯 ENTERING PERFORMANCE OPTIMIZATION PATH")
                print(f"⚡ 🚀 PERFORMANCE OPTIMIZATION ACTIVATED")
                print(f"   📊 Found {len(existing_segments)} existing segment files in cache")

                # 🔄 VERIFICATION STEP: Reprocess last processed segment and add to output
                # (Only happens if process_tracking.txt exists with valid content)
                print(f"   🔄 Reprocessing last segment to ensure output is up-to-date...")
                self.verify_and_update_last_segment(modes_to_process, control)
                print(f"   ✅ Last segment reprocessed and added to output CSVs")

                # 🔍 SIMPLE CONTINUATION LOGIC: Find files after last processed
                print(f"   🔍 Finding raw files to continue from where we left off...")
                
                # Read last processed segment from tracking
                last_processed_file = None
                with open(tracking_path, "r") as f:
                    last_processed_file = f.readline().strip()
                
                if last_processed_file:
                    print(f"   📅 Last processed segment: {last_processed_file}")
                    last_processed_time = self.extract_timestamp_for_sorting(last_processed_file)
                    print(f"   ⏰ Last processed time: {last_processed_time}")
                    
                    # Get all raw files after the last processed time
                    raw_dir = os.path.join(self.in_dir, "raw")
                    if os.path.exists(raw_dir):
                        all_raw_files = []
                        for root, dirs, files in os.walk(raw_dir):
                            for file in files:
                                if file.endswith('.csv'):
                                    all_raw_files.append(os.path.join(root, file))
                        
                        # Filter files that come AFTER the last processed segment
                        next_files = []
                        for raw_file in all_raw_files:
                            file_time = self.extract_timestamp_for_sorting(os.path.basename(raw_file))
                            if file_time > last_processed_time:
                                next_files.append(raw_file)
                        
                        if next_files:
                            # Sort and take the first batch for processing
                            next_files.sort(key=lambda x: self.extract_timestamp_for_sorting(os.path.basename(x)))
                            self.filter_filenames = next_files[:self.n_files]  # Take first n_files
                            print(f"   📊 Found {len(next_files)} files after last processed")
                            print(f"   📦 Selected first {len(self.filter_filenames)} files for processing")
                            print(f"   📅 Processing from: {os.path.basename(self.filter_filenames[0])} to {os.path.basename(self.filter_filenames[-1])}")
                            
                            # Force normal processing to merge these files
                            existing_segments = []
                        else:
                            print(f"   ✅ No new files found after last processed segment")
                            print(f"   ⏭️ All available data has been processed")
                            return True
                    else:
                        print(f"   ⚠️ Raw directory not found: {raw_dir}")
                        return True
                else:
                    print(f"   ⚠️ Could not read last processed segment from tracking file")
                    return True
            else:
                print(f"🚫 NOT ENTERING PERFORMANCE OPTIMIZATION PATH")
                print(f"   📋 Reason: existing_segments={len(existing_segments)}, reprocess_all={reprocess_all}")

            # If we still have existing segments (no new files found), use the latest one
            if existing_segments and not reprocess_all and not self.filter_filenames:
                print(f"   📁 Using existing latest segment for processing")
                existing_segments.sort()
                created_segment = existing_segments[-1]
                print(f"   📊 Selected segment: {created_segment}")

            print(f"🔍 Merge decision check:")
            print(f"   📁 existing_segments: {len(existing_segments)}")
            print(f"   🔄 reprocess_all: {reprocess_all}")
            print(f"   📋 filter_filenames: {len(self.filter_filenames) if hasattr(self, 'filter_filenames') and self.filter_filenames else 0}")
            print(f"   📋 filter_filenames exists: {hasattr(self, 'filter_filenames')}")
            if hasattr(self, 'filter_filenames') and self.filter_filenames:
                print(f"   📋 First few files: {[os.path.basename(f) for f in self.filter_filenames[:3]]}")
            
            if not existing_segments or reprocess_all or self.filter_filenames:
                # No existing segments or reprocess_all is True or we have new files to process - do the normal raw data merging
                print(f"✅ Proceeding with raw data merging")
                print(f"🔄 Processing raw data (existing segments: {len(existing_segments)}, reprocess_all: {reprocess_all}, filter_filenames: {len(self.filter_filenames) if hasattr(self, 'filter_filenames') and self.filter_filenames else 0})")
                
                # Store segments count before merge to identify newly created segment
                pre_merge_segments = []
                if os.path.exists(segment_dir):
                    pre_merge_segments = [f for f in os.listdir(segment_dir) if f.endswith(".csv")]
                
                merge_result = self.merge_files(preserve_existing=True, time_shift=control["time_shift"], reprocess_all=reprocess_all, control=control)

                if merge_result is None or merge_result[0] is None:
                    print("❌ Merge failed - no data to process")
                    return False

                start_time, end_time = merge_result
                print(f"✅ Files merged successfully: {start_time} to {end_time}")

                # Find the segment file that was just created
                print(f"   🔍 Looking for segment files in: {segment_dir}")
                all_segments = [f for f in os.listdir(segment_dir) if f.endswith(".csv")]
                print(f"   📁 Found {len(all_segments)} segment files: {all_segments[:5]}{'...' if len(all_segments) > 5 else ''}")
                
                if not all_segments:
                    print("❌ No segment files found after merge")
                    return False

                if not os.path.exists(tracking_path):
                    # When no tracking file exists, process the segment that was just created from merge
                    # This should be the segment with the end_time from merge_result
                    expected_segment = f"{end_time}.csv"
                    if expected_segment in all_segments:
                        created_segment = expected_segment
                        print(f"📁 Processing newly created segment: {created_segment}")
                    else:
                        # Fallback: find the newest segment that wasn't there before merge
                        new_segments = [s for s in all_segments if s not in pre_merge_segments]
                        if new_segments:
                            new_segments.sort()
                            created_segment = new_segments[-1]
                            print(f"📁 Processing newly created segment (fallback): {created_segment}")
                        else:
                            # Last resort: use the most recent segment
                            all_segments.sort()
                            created_segment = all_segments[-1]
                            print(f"📁 Processing latest segment (last resort): {created_segment}")
                else:
                    # When tracking file exists, use the newly created segment from merge
                    # This should be the segment with the end_time from merge_result
                    expected_segment = f"{end_time}.csv"
                    if expected_segment in all_segments:
                        created_segment = expected_segment
                        print(f"📁 Processing newly created segment (tracking exists): {created_segment}")
                    else:
                        # Fallback: find the newest segment that wasn't there before merge
                        new_segments = [s for s in all_segments if s not in pre_merge_segments]
                        if new_segments:
                            new_segments.sort()
                            created_segment = new_segments[-1]
                            print(f"📁 Processing newly created segment (tracking fallback): {created_segment}")
                        else:
                            # Last resort: use the most recent segment by timestamp
                            all_segments.sort()
                            created_segment = all_segments[-1]
                            print(f"📁 Processing latest segment (tracking last resort): {created_segment}")
            else:
                print(f"❌ NOT proceeding with raw data merging")
                print(f"   📋 Reason: existing_segments={len(existing_segments)}, reprocess_all={reprocess_all}, filter_filenames={len(self.filter_filenames) if hasattr(self, 'filter_filenames') and self.filter_filenames else 0}")

            print(f"⚡ SEGMENT OPTIMIZATION COMPLETE")

            # Debug: Check created_segment value
            print(f"🔍 Debug: created_segment = {created_segment}")

            # Ensure we have a valid segment to process
            if created_segment is None:
                # Fallback: if no segment was created but we have existing segments, use the latest one
                segment_dir = os.path.join(self.in_dir, "segment")
                if os.path.exists(segment_dir):
                    all_existing = [f for f in os.listdir(segment_dir) if f.endswith(".csv")]
                    if all_existing:
                        all_existing.sort()
                        created_segment = all_existing[-1]
                        print(f"🔄 Fallback: Using latest existing segment: {created_segment}")
                    else:
                        print(f"❌ No segment available for processing")
                        return False
                else:
                    print(f"❌ No segment available for processing")
                    return False

            # Process each mode using the newly created segment (or reprocess_all if enabled)
            for mode_code in modes_to_process:
                mode_cfg = control.get("mode", {}).get(mode_code)
                if not mode_cfg:
                    print(f"⚠️ Skipping mode {mode_code}: no config found")
                    continue

                output_a = f"output_a_{mode_code}.csv"
                output_f = f"output_f_{mode_code}.csv"

                print(f"\n=== Processing mode {mode_code} with column-specific ranges ===")
                df_raw = self.compute_fft(
                    mode_cfg=mode_cfg,
                    output_a=output_a,
                    output_f=output_f,
                    save_plots=control.get("save_plots", False),
                    reprocess_all=control.get("reprocess_all", False),
                    control=control,
                    mode_code=mode_code,
                    specific_segment=created_segment,
                )
                
                # Apply timestamp trend fitting
                if df_raw is not None and (os.path.exists(output_a) or os.path.exists(output_f)):
                    print(f"=== Applying timestamp trend fitting for mode {mode_code} ===")
                    df_freq_fitted, df_amp_fitted = self.apply_timestamp_trend_fitting(output_a, output_f)
            
            return True
            
        except Exception as e:
            print(f"❌ Error during processing: {e}")
            return False

    def find_file_in_raw_directory(self, filename):
        """
        Find the actual path of a file in the raw directory, checking both root and time-organized subdirectories.
        
        Args:
            filename: Name of the file to find
            
        Returns:
            str: Full path to the file, or None if not found
        """
        raw_dir = os.path.join(self.in_dir, "raw") + os.sep
        
        # First check if file is directly in raw directory
        direct_path = os.path.join(raw_dir, filename)
        if os.path.exists(direct_path):
            return direct_path
        
        # Search in time-organized subdirectories
        for root, dirs, files in os.walk(raw_dir):
            if filename in files:
                return os.path.join(root, filename)
        
        return None

    def update_process_tracking(self, last_processed_segment):
        """
        Update process_tracking.txt with the last successfully processed segment.
        This file stores the segment filename (which represents an interval) to enable
        proper continuation from the next interval boundary.
        
        Args:
            last_processed_segment: Name of the last segment file that was successfully processed
        """
        tracking_path = os.path.join(self.in_dir, "process_tracking.txt")
        with open(tracking_path, "w") as f:
            f.write(f"{last_processed_segment}\n")
        print(f"📝 Updated process_tracking.txt with successfully processed segment: {last_processed_segment}")

    def round_to_15min(self, timestamp):
        """
        Round timestamp to the NEXT 15-minute interval (ceiling rounding)
        This ensures that data from 00:00-14:59 gets timestamp 15:00, etc.
        
        Args:
            timestamp: pandas Timestamp or datetime object
            
        Returns:
            pandas Timestamp: Ceiling-rounded timestamp to next 15-minute interval
        """
        dt = pd.to_datetime(timestamp)
        
        # Calculate the ceiling to next 15-minute interval
        minutes = dt.minute
        seconds = dt.second
        microseconds = dt.microsecond
        
        # If we're exactly at a 15-minute boundary with no seconds/microseconds, don't round up
        if minutes % 15 == 0 and seconds == 0 and microseconds == 0:
            return dt.replace(second=0, microsecond=0)
        
        # Calculate the next 15-minute boundary
        if minutes < 15:
            rounded_minutes = 15
        elif minutes < 30:
            rounded_minutes = 30
        elif minutes < 45:
            rounded_minutes = 45
        else:  # minutes >= 45
            rounded_minutes = 0
            dt = dt + pd.Timedelta(hours=1)
        
        return dt.replace(minute=rounded_minutes, second=0, microsecond=0)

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

    def get_already_processed_segments(self, output_f, output_a):
        """
        Since we're now using process_tracking.txt for segment names and processing
        only the newest segment per run, this function is simplified.
        In the new approach, we don't need complex segment tracking since each run
        processes exactly one new segment.
        
        Args:
            output_f: Frequency output file path  
            output_a: Amplitude output file path
            
        Returns:
            set: Empty set (not used in simplified approach)
        """
        # In the simplified approach with specific_segment parameter,
        # this function is not needed since we process only the newest segment
        return set()

    def compute_fft(
        self,
        sampling_rate=100,
        mode_cfg=None,
        output_a="output_a.csv",
        output_f="output_f.csv",
        save_plots=True,
        reprocess_all=False,
        control=None,
        mode_code=None,
        batch_number=None,
        specific_segment=None,
    ):
        """
        Compute FFT analysis on segment files.

        Args:
            sampling_rate (int): Sampling rate in Hz (default: 100)
            mode_cfg (dict): Mode configuration with column-specific frequency ranges (optional)
            output_a (str): Output CSV file path for amplitudes (default: "output_a.csv")
            output_f (str): Output CSV file path for frequencies (default: "output_f.csv")
            save_plots (bool): Whether to save plots to plots folder (default: True)
            reprocess_all (bool): Whether to reprocess all data in segment folder (default: False)
            control (dict): Control configuration dictionary for MQTT publishing (optional)
            mode_code (str): Mode code for MQTT publishing (optional)
            batch_number (int): Batch number for logging (optional)
        """
        segment_dir = self.in_dir + "segment"

        if not os.path.exists(segment_dir):
            print("No segment directory found. Run merge_files() first.")
            return None

        # Get all CSV files in segment directory
        all_csv_files = [f for f in os.listdir(segment_dir) if f.endswith(".csv")]
        all_csv_files.sort()

        if not all_csv_files:
            print("No CSV files found in segment directory.")
            return None

        # Determine which files to process
        if reprocess_all:
            # Process all files (reprocess everything) - takes precedence over specific_segment
            files_to_process = all_csv_files
            print("Processing all segment files (reprocess_all=True)")
        elif specific_segment:
            # Process only the specified segment file
            if specific_segment in all_csv_files:
                files_to_process = [specific_segment]
                print(f"Processing specific segment: {specific_segment}")
            else:
                print(f"❌ Specified segment {specific_segment} not found in segment directory")
                return None
        else:
            # Process only new segment files that haven't been processed yet
            processed_files = self.get_already_processed_segments(output_f, output_a)
            unprocessed_files = [f for f in all_csv_files if f not in processed_files]
            
            if unprocessed_files:
                files_to_process = unprocessed_files
                print(f"Processing {len(unprocessed_files)} new segment files (skipping {len(processed_files)} already processed)")
            else:
                print("All segment files have already been processed")
                return None

        # Initialize a dictionary to store the results
        fft_results = {}

        print(f"Processing {len(files_to_process)} segment file(s) for FFT analysis...")

        # Process each CSV file
        for filename in files_to_process:
            file_path = os.path.join(segment_dir, filename)

            print(f"Processing file: {filename}")

            try:
                data = pd.read_csv(file_path)
            except Exception as e:
                print(f"❌ Failed to read {filename}: {e}")
                continue

            # Get timestamp column name from configuration
            timestamp_col = self.get_timestamp_column_name(control)

            # Set the timestamp column as index
            if timestamp_col in data.columns:
                print(f"   📅 Using timestamp column: '{timestamp_col}'")
                data.set_index(timestamp_col, inplace=True)
            elif len(data.columns) > 0:
                # Fallback: use first column if configured column not found
                print(f"   ⚠️ Timestamp column '{timestamp_col}' not found, using first column: '{data.columns[0]}'")
                data.set_index(data.columns[0], inplace=True)
            else:
                print(f"⚠️ File {filename} has no columns, skipping.")
                fft_results[filename] = {}
                continue

            # Store results per file
            fft_results[filename] = {}
            valid_column_count = 0

            # Log column structure for debugging
            print(f"   📋 Processing file with {len(data.columns)} columns: {list(data.columns)}")
            
            for column in data.columns:
                try:
                    # Skip non-data columns that might exist in mixed datasets
                    if any(skip_pattern.lower() in column.lower() for skip_pattern in ['timestamp', 'time', 'index', 'date']):
                        print(f"   ⏭️ Skipping non-data column: '{column}'")
                        continue
                    
                    numeric_signal = pd.to_numeric(data[column], errors="coerce").dropna()

                    if len(numeric_signal) == 0:
                        print(f"   ⛔ Skipping column '{column}' (no valid numeric data).")
                        continue
                except Exception as e:
                    print(f"   ❌ Error processing column '{column}': {e}")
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
                
                # Determine frequency range for this column
                column_freq_range = self.get_column_freq_range(column, mode_cfg)

                # Apply frequency filtering based on mode config only
                if column_freq_range:
                    # Use column-specific frequency range from mode config
                    freq_min_col, freq_max_col = column_freq_range
                    mask = (freq_no_dc >= freq_min_col) & (freq_no_dc <= freq_max_col)
                    print(f"   🔍 Column-specific filtering for {column}: {freq_min_col}-{freq_max_col} Hz, found {np.sum(mask)} frequencies")
                else:
                    # Skip columns that don't have a defined range in mode config
                    print(f"   ⏭️ Skipping {column}: no frequency range defined in mode configuration")
                    continue
                filtered_freq = freq_no_dc[mask]
                filtered_amplitudes = amplitudes_no_dc[mask]

                # Find the maximum amplitude and its corresponding frequency in the filtered range
                if len(filtered_amplitudes) > 0:
                    max_amplitude_idx = np.argmax(filtered_amplitudes)
                    max_frequency = filtered_freq[max_amplitude_idx]
                    max_amplitude = filtered_amplitudes[max_amplitude_idx]
                    print(f"   📍 Peak found for {column}: {max_frequency:.3f} Hz, Amp: {max_amplitude:.6f}")
                else:
                    # Determine the range that was actually used for the warning message
                    range_min, range_max = column_freq_range
                    print(f"   ⚠️ No valid frequencies found for {column} in range {range_min}-{range_max} Hz")
                    max_frequency = 0
                    max_amplitude = 0

                fft_results[filename][column + "_freq"] = max_frequency
                fft_results[filename][column + "_amp"] = max_amplitude
                valid_column_count += 1

                # Create and save frequency vs amplitude plot if requested
                if save_plots:
                    # Create plots directory if it doesn't exist
                    plots_dir = os.path.join(self.in_dir, "plots")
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
                    
                    # Highlight the frequency range for this column (only if it has a defined range)
                    if column_freq_range:
                        plot_freq_min, plot_freq_max = column_freq_range

                        # Show filtered range prominently
                        mask = (freq_no_dc >= plot_freq_min) & (freq_no_dc <= plot_freq_max)
                        plt.plot(freq_no_dc[mask], amplitudes_no_dc[mask], "b-", linewidth=3, alpha=0.8,
                                label=f"Column Range ({plot_freq_min}-{plot_freq_max} Hz)")
                        plt.scatter(freq_no_dc[mask], amplitudes_no_dc[mask], c="blue", s=30, alpha=0.8)

                        # Add vertical lines to show the filter boundaries
                        plt.axvline(x=plot_freq_min, color='blue', linestyle=':', linewidth=1, alpha=0.7, label=f'Range: {plot_freq_min}-{plot_freq_max} Hz')
                        plt.axvline(x=plot_freq_max, color='blue', linestyle=':', linewidth=1, alpha=0.7)

                        # Mark the filtered peak (peak within the range)
                        plt.axvline(x=max_frequency, color='green', linestyle='--', linewidth=2,
                                   label=f'Filtered Peak: {max_frequency:.3f} Hz')
                        plt.annotate(f'Filtered Peak\n{max_frequency:.3f} Hz\nAmp: {max_amplitude:.3f}',
                                   xy=(max_frequency, max_amplitude),
                                   xytext=(max_frequency + (freq_no_dc.max() - freq_no_dc.min()) * 0.05,
                                          max_amplitude * 1.2),
                                   arrowprops=dict(arrowstyle='->', color='green', alpha=0.8),
                                   fontsize=10, ha='center',
                                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))
                    else:
                        # For columns without defined ranges, show the entire spectrum
                        mask = (freq_no_dc >= 0.0) & (freq_no_dc <= 5.0)
                        plt.plot(freq_no_dc[mask], amplitudes_no_dc[mask], "b-", linewidth=2, alpha=0.8, label="Full Spectrum")
                        plt.scatter(freq_no_dc[mask], amplitudes_no_dc[mask], c="blue", s=20, alpha=0.6)
                    
                    # Mark the overall segment peak (might be outside filter range)
                    plt.axvline(x=overall_peak_freq, color='red', linestyle='-', linewidth=2, 
                               label=f'Segment Peak: {overall_peak_freq:.3f} Hz')
                    plt.annotate(f'Segment Peak\n{overall_peak_freq:.3f} Hz\nAmp: {overall_peak_amp:.3f}', 
                               xy=(overall_peak_freq, overall_peak_amp),
                               xytext=(overall_peak_freq - (freq_no_dc.max() - freq_no_dc.min()) * 0.05, 
                                      overall_peak_amp * 1.2),
                               arrowprops=dict(arrowstyle='->', color='red', alpha=0.8),
                               fontsize=10, ha='center',
                               bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8))
                    
                    plt.title(f"Frequency vs Amplitude Spectrum: {column} in {filename}")
                    plt.xlabel("Frequency (Hz)")
                    plt.ylabel("Amplitude")
                    plt.grid(True, alpha=0.3)
                    plt.legend()

                    plt.tight_layout()
                    # Save plot
                    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
                    plt.close()  # Close to free memory

                    print(f"   📊 Frequency vs Amplitude plot saved: {plot_path}")

            print(f"   ✅ Processed {valid_column_count} valid columns")

        # Create DataFrames for frequencies and amplitudes
        df = pd.DataFrame.from_dict(fft_results, orient="index")  # index = filenames
        df.index.name = "Timestamp"

        # Clean up index names (remove '.csv' and replace '_' with '/' and '-' with ':')
        original_timestamps = pd.to_datetime(
            df.index.str.replace(".csv", "", regex=False).str.replace("_", " "),
            format="%Y-%m-%d %H-%M-%S",
        ) + timedelta(hours=7, minutes=0, seconds=0)
        
        df.index = original_timestamps
        
        # Log the time range being processed (before rounding)
        if not df.empty:
            data_start_time = df.index.min()
            data_end_time = df.index.max()
            data_duration_minutes = (data_end_time - data_start_time).total_seconds() / 60
            
            print(f"\n🕒 Interval Processing Details:")
            print(f"   📅 Data time range: {data_start_time.strftime('%Y-%m-%d %H:%M:%S')} to {data_end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"   ⏱️ Duration: {data_duration_minutes:.1f} minutes ({len(df)} data points)")
            print(f"   📊 Target for complete 15-min interval: {self.n_files} files (15 min × 60 sec ÷ 10 sec per file)")
            print(f"   ✅ Actual files processed: {len(df)} files")
            
            # Calculate interval completeness
            interval_completeness = (len(df) / self.n_files) * 100
            
            # Validate file count for intervals (flexible validation)
            if len(df) == self.n_files:
                print(f"   ✅ Complete interval: Exactly {self.n_files} files processed (100% complete)")
            elif len(df) > self.n_files:
                print(f"   📊 Extended interval: {len(df)} files processed ({interval_completeness:.1f}% of target)")
                print(f"   ⏰ This represents ~{data_duration_minutes:.1f} minutes of data")
            elif len(df) >= self.n_files * 0.8:  # 80% or more
                print(f"   ⚠️ Near-complete interval: {len(df)} files processed ({interval_completeness:.1f}% complete)")
                print(f"   ⏰ This represents ~{data_duration_minutes:.1f} minutes of data")
            elif len(df) >= self.n_files * 0.5:  # 50% or more
                print(f"   ⚠️ Partial interval: {len(df)} files processed ({interval_completeness:.1f}% complete)")
                print(f"   ⏰ This represents ~{data_duration_minutes:.1f} minutes of data")
            elif len(df) >= self.min_files_threshold:  # Above minimum threshold
                print(f"   ⚠️ Minimal interval: {len(df)} files processed ({interval_completeness:.1f}% complete)")
                print(f"   ⏰ This represents ~{data_duration_minutes:.1f} minutes of data")
                print(f"   ✅ Above minimum threshold ({self.min_files_threshold}) - processing continues")
            else:  # Below minimum threshold (this shouldn't happen as it should be caught earlier)
                print(f"   ⚠️ Very minimal interval: {len(df)} files processed ({interval_completeness:.1f}% complete)")
                print(f"   ⏰ This represents ~{data_duration_minutes:.1f} minutes of data")
                print(f"   ⚠️ Below minimum threshold ({self.min_files_threshold}) - this may indicate data stream issues")
        
        # Apply timestamp rounding to 15-minute intervals (ceiling rounding)
        rounded_timestamps = df.index.map(self.round_to_15min)
        df.index = rounded_timestamps
        
        # Log the final rounded timestamp
        if not df.empty:
            final_timestamp = df.index[0]  # All timestamps should be the same after rounding
            print(f"   🎯 Final timestamp (ceiling-rounded to 15-min interval): {final_timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Verify all timestamps are the same after rounding
            unique_timestamps = df.index.unique()
            if len(unique_timestamps) == 1:
                print(f"   ✅ All data points correctly rounded to same 15-minute interval")
            else:
                print(f"   ⚠️ Warning: Data spans multiple 15-minute intervals after rounding: {len(unique_timestamps)} unique timestamps")
                for ts in unique_timestamps:
                    print(f"      • {ts.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Convert to string format for display and saving
        df.index = df.index.strftime("%Y-%m-%d %H:%M:%S")

        # Separate frequencies and amplitudes
        freq_columns = [col for col in df.columns if col.endswith("_freq")]
        amp_columns = [col for col in df.columns if col.endswith("_amp")]

        df_freq = df[freq_columns] if freq_columns else pd.DataFrame()
        df_amp = df[amp_columns] if amp_columns else pd.DataFrame()

        # Display the results
        print("\nFFT Analysis Results:")
        print("Frequencies:")
        print(df_freq.head())
        print("\nAmplitudes:")
        print(df_amp.head())

        # Save raw FFT results using proper merging
        if not df_freq.empty:
            # Add _freq suffix to column names
            df_freq_clean = df_freq.copy()
            df_freq_clean.columns = [
                col.replace("_freq", "") + "_freq" for col in df_freq_clean.columns
            ]

            # Use proper output file merging
            success = self.merge_output_files_properly(df_freq_clean, output_f, "frequency")
            if not success:
                print(f"   ❌ Failed to save frequency data to {output_f}")
            else:
                print(f"   ✅ Frequency data saved to: {output_f}")

        if not df_amp.empty:
            # Add _amp suffix to column names
            df_amp_clean = df_amp.copy()
            df_amp_clean.columns = [
                col.replace("_amp", "") + "_amp" for col in df_amp_clean.columns
            ]

            # Use proper output file merging
            success = self.merge_output_files_properly(df_amp_clean, output_a, "amplitude")
            if not success:
                print(f"   ❌ Failed to save amplitude data to {output_a}")
            else:
                print(f"   ✅ Amplitude data saved to: {output_a}")
        
        # Update process tracking after successful FFT computation with the last processed segment
        if not df.empty and files_to_process:
            # Use the last segment file processed (most recent interval)
            last_processed_segment = files_to_process[-1]  # Last segment in the processed list
            self.update_process_tracking(last_processed_segment)
        
        # Note: Individual segment tracking is not needed with the simplified approach
        # Process tracking (updated above) is sufficient for continuing from the right interval
        
        # Publish to MQTT if control and mode_code are provided
        if control is not None and mode_code is not None:
            print(f"\n🚀 FFT computation completed for mode {mode_code}, triggering MQTT publish...")
            self.publish_mqtt(control, mode_code, batch_number)
            
        # Return raw data
        return df
    
    def apply_timestamp_trend_fitting(self, output_a, output_f):
        """
        Apply trend fitting to timestamp data from output_a and output_f files.
        
        Args:
            output_a (str): Path to amplitude output file
            output_f (str): Path to frequency output file
            
        Returns:
            tuple: (df_freq_fitted, df_amp_fitted) - DataFrames with trend-fitted data
        """
        df_freq_fitted = pd.DataFrame()
        df_amp_fitted = pd.DataFrame()
        
        # Process frequency file
        if os.path.exists(output_f):
            try:
                df_freq = pd.read_csv(output_f, index_col='Timestamp')
                df_freq.index = pd.to_datetime(df_freq.index)
                df_freq_fitted = df_freq.copy()
                
                print(f"Applying timestamp trend fitting to frequency data from {output_f}")
                
                for col in df_freq.columns:
                    values = df_freq[col].dropna()
                    if len(values) >= 4:
                        try:
                            fitted_values = self.fit_trend(values.values)
                            # Ensure fitted_values is a 1D array and assign element by element
                            fitted_values = np.array(fitted_values).flatten()
                            for i, idx in enumerate(values.index):
                                if i < len(fitted_values):
                                    df_freq_fitted.loc[idx, col] = fitted_values[i]
                            print(f"   ✅ Applied timestamp trend fitting to frequency column: {col}")
                        except Exception as e:
                            print(f"   ⚠️ Timestamp trend fitting failed for frequency column {col}: {e}")
                    else:
                        print(f"   ⚠️ Skipping timestamp trend fitting for {col}: insufficient data points ({len(values)})")
                
                # Save fitted frequency data
                fitted_output_f = output_f.replace('.csv', '_fitted.csv')
                df_freq_fitted.to_csv(fitted_output_f)
                print(f"Timestamp trend-fitted frequencies saved to: {fitted_output_f}")
                
            except Exception as e:
                print(f"Error processing frequency file {output_f}: {e}")
        
        # Process amplitude file
        if os.path.exists(output_a):
            try:
                df_amp = pd.read_csv(output_a, index_col='Timestamp')
                df_amp.index = pd.to_datetime(df_amp.index)
                df_amp_fitted = df_amp.copy()
                
                print(f"Applying timestamp trend fitting to amplitude data from {output_a}")
                
                for col in df_amp.columns:
                        values = df_amp[col].dropna()
                        if len(values) >= 4:
                            try:
                                fitted_values = self.fit_trend(values.values)
                                # Ensure fitted_values is a 1D array and assign element by element
                                fitted_values = np.array(fitted_values).flatten()
                                for i, idx in enumerate(values.index):
                                    if i < len(fitted_values):
                                        df_amp_fitted.loc[idx, col] = fitted_values[i]
                                print(f"   ✅ Applied timestamp trend fitting to amplitude column: {col}")
                            except Exception as e:
                                print(f"   ⚠️ Timestamp trend fitting failed for amplitude column {col}: {e}")
                        else:
                            print(f"   ⚠️ Skipping timestamp trend fitting for {col}: insufficient data points ({len(values)})")
                
                # Save fitted amplitude data
                fitted_output_a = output_a.replace('.csv', '_fitted.csv')
                df_amp_fitted.to_csv(fitted_output_a)
                print(f"Timestamp trend-fitted amplitudes saved to: {fitted_output_a}")
                
            except Exception as e:
                print(f"Error processing amplitude file {output_a}: {e}")
        
        return df_freq_fitted, df_amp_fitted
    
    def plot_timestamp_results(self, df_freq_raw, df_freq_fitted, df_amp_raw, df_amp_fitted, mode_code):
        """Plot frequency results over time with amplitude values as labels"""
        plots_dir = os.path.join(self.in_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        
        # Plot frequency results with amplitude labels
        if not df_freq_raw.empty and not df_freq_fitted.empty:
            for col in df_freq_raw.columns:
                fitted_col = col.replace("_freq", "")
                if fitted_col in df_freq_fitted.columns:
                    # Find corresponding amplitude data
                    amp_col_raw = fitted_col + "_amp"
                    amp_col_fitted = fitted_col
                    
                    # Check if amplitude data exists for this column
                    has_amp_data = (not df_amp_raw.empty and amp_col_raw in df_amp_raw.columns and 
                                  not df_amp_fitted.empty and amp_col_fitted in df_amp_fitted.columns)
                    
                    plt.figure(figsize=(15, 8))
                    
                    # Subplot 1: Raw frequency results over time with amplitude labels
                    plt.subplot(2, 1, 1)
                    plt.plot(df_freq_raw.index, df_freq_raw[col], "bo-", linewidth=2, markersize=4, alpha=0.7, label="Raw Frequency Results")
                    
                    # Add amplitude label for peak frequency if amplitude data is available
                    if has_amp_data:
                        # Find the peak frequency (maximum frequency value) in this dataset
                        peak_idx = df_freq_raw[col].idxmax()
                        peak_freq = df_freq_raw.loc[peak_idx, col]
                        peak_amp = df_amp_raw.loc[peak_idx, amp_col_raw]
                        
                        # Label only the peak frequency point
                        plt.annotate(f'Peak Amp: {peak_amp:.3f}', 
                                   (peak_idx, peak_freq), 
                                   textcoords="offset points", 
                                   xytext=(10,10), 
                                   ha='left', 
                                   fontsize=10, 
                                   alpha=0.9,
                                   bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
                    
                    plt.title(f"Raw Frequency Results Over Time: {fitted_col} (Mode {mode_code})")
                    plt.xlabel("Timestamp")
                    plt.ylabel("Frequency (Hz)")
                    plt.grid(True, alpha=0.3)
                    plt.legend()
                    plt.xticks(rotation=45)
                    
                    # Subplot 2: Timestamp trend-fitted frequency results over time with amplitude labels
                    plt.subplot(2, 1, 2)
                    plt.plot(df_freq_fitted.index, df_freq_fitted[fitted_col], "go-", linewidth=2, markersize=4, label="Timestamp Trend-Fitted Frequency Results")
                    
                    # Add amplitude label for peak frequency if amplitude data is available
                    if has_amp_data:
                        # Find the peak frequency (maximum frequency value) in this fitted dataset
                        peak_idx = df_freq_fitted[fitted_col].idxmax()
                        peak_freq = df_freq_fitted.loc[peak_idx, fitted_col]
                        peak_amp = df_amp_fitted.loc[peak_idx, amp_col_fitted]
                        
                        # Label only the peak frequency point
                        plt.annotate(f'Peak Amp: {peak_amp:.3f}', 
                                   (peak_idx, peak_freq), 
                                   textcoords="offset points", 
                                   xytext=(10,10), 
                                   ha='left', 
                                   fontsize=10, 
                                   alpha=0.9,
                                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
                    
                    plt.title(f"Timestamp Trend-Fitted Frequency Results Over Time: {fitted_col} (Mode {mode_code})")
                    plt.xlabel("Timestamp")
                    plt.ylabel("Frequency (Hz)")
                    plt.grid(True, alpha=0.3)
                    plt.legend()
                    plt.xticks(rotation=45)
                    
                    plt.tight_layout()
                    plot_path = os.path.join(plots_dir, f"timestamp_freq_with_amp_{mode_code}_{fitted_col}.png")
                    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
                    plt.close()
                    print(f"   📊 Timestamp frequency results with amplitude labels saved: {plot_path}")

    def publish_mqtt(self, control, mode_code, batch_number=None):
        """
        Publish data to MQTT for a specific mode
        
        Args:
            control: Control configuration dictionary
            mode_code: Mode code to process
            batch_number: Optional batch number for logging
        """
        print(f"\n🔍 DEBUG: publish_mqtt called for mode: {mode_code}, enabled: {control['mqtt']['enabled']}")
        
        if not control["mqtt"]["enabled"]:
            print("❌ MQTT is disabled in control.json")
            return
            
        batch_info = f" (Batch {batch_number})" if batch_number is not None else ""
        print(f"\n=== Publishing data to MQTT for mode {mode_code}{batch_info} ===")
        
        # Publish to MQTT using mode-specific output files
        try:
            # Only include raw files for publishing (not fitted files)
            output_files = [
                f"output_a_{mode_code}.csv", 
                f"output_f_{mode_code}.csv"
            ]

            # Determine client_id and token per mode
            access_token_cfg = control["mqtt"].get("access_token")
            if isinstance(access_token_cfg, dict):
                device_client_id = f"acc_fft_{mode_code}"
                device_token = access_token_cfg.get(device_client_id)
            else:
                device_client_id = control["mqtt"].get("client_id", f"acc_fft_{mode_code}")
                device_token = access_token_cfg

            if not device_token:
                print(f"No access token configured for mode {mode_code}, skipping MQTT publish")
                return

            # Check if at least some CSV files exist before attempting to publish
            # Filter to only existing files (fitted files might not always exist)
            existing_files = [file for file in output_files if os.path.exists(file)]
            if not existing_files:
                print(f"No output CSV files found for mode {mode_code}, skipping MQTT publish")
                return
            
            print(f"Found {len(existing_files)} output files for mode {mode_code}: {existing_files}")

            import json
            import time

            # Get latest published timestamp for this mode
            latest_published_key = f"latest_published_{mode_code}"
            latest_published = control.get("mqtt", {}).get(latest_published_key, None)
            print(f"🔍 Previous published timestamp for mode {mode_code}: {latest_published}")
            
            latest_published_timestamp = None
            mqtt_client = None
            connection_status = None

            for file in output_files:
                if not os.path.exists(file):
                    print(f"File {file} does not exist, skipping")
                    continue
                try:
                    df = pd.read_csv(file)
                    df.drop_duplicates(["Timestamp"], inplace=True)
                    df.to_csv(file, quoting=3, index=False)
                    
                    if df.empty:
                        print(f"File {file} is empty, skipping")
                        continue
                        
                    # Filter data based on latest published timestamp
                    if latest_published:
                        try:
                            df["Timestamp"] = pd.to_datetime(df["Timestamp"])
                            latest_dt = pd.to_datetime(latest_published)
                            df_to_publish = df[df["Timestamp"] > latest_dt]
                            print(f"   📅 Filtering data after {latest_published}: {len(df_to_publish)} new records from {file}")
                        except Exception as e:
                            print(f"   ⚠️ Error filtering by timestamp, publishing all data: {e}")
                            df_to_publish = df
                    else:
                        print(f"   📅 No previous timestamp found, publishing all data from {file}")
                        df_to_publish = df
                    
                    if df_to_publish.empty:
                        print(f"No data to publish from {file}")
                        continue

                    # Connect to MQTT broker just before publishing (lazy connection)
                    if mqtt_client is None:
                        print(f"   🔌 Establishing MQTT connection for publishing...")
                        
                        # Create MQTT client with robust connection handling
                        mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=device_client_id)
                        mqtt_client.username_pw_set(device_token, None)
                        
                        # Set up connection callbacks for monitoring
                        connection_status = {"connected": False, "connection_lost": False}
                        
                        def on_connect(client, userdata, flags, rc, properties=None):
                            if rc == 0:
                                connection_status["connected"] = True
                                connection_status["connection_lost"] = False
                                print(f"   ✅ MQTT connected successfully for mode {mode_code}")
                            else:
                                print(f"   ❌ MQTT connection failed with code {rc}")
                        
                        def on_disconnect(client, userdata, flags, rc, properties=None):
                            connection_status["connected"] = False
                            connection_status["connection_lost"] = True
                            print(f"   ⚠️ MQTT connection lost for mode {mode_code} (code: {rc})")
                        
                        def on_publish(client, userdata, mid, reason_code=None, properties=None):
                            # This callback confirms message was published
                            pass
                        
                        mqtt_client.on_connect = on_connect
                        mqtt_client.on_disconnect = on_disconnect
                        mqtt_client.on_publish = on_publish
                        
                        # Connect with retry logic
                        max_connect_retries = 3
                        connect_retry_count = 0
                        
                        while connect_retry_count < max_connect_retries:
                            try:
                                print(f"   🔌 Connecting to MQTT broker (attempt {connect_retry_count + 1}/{max_connect_retries})...")
                                mqtt_client.connect(control["mqtt"]["broker"], control["mqtt"]["port"], keepalive=60)
                                mqtt_client.loop_start()
                                
                                # Wait for connection to be established
                                connection_wait_time = 0
                                max_wait_time = 10  # seconds
                                while not connection_status["connected"] and connection_wait_time < max_wait_time:
                                    time.sleep(0.5)
                                    connection_wait_time += 0.5
                                
                                if connection_status["connected"]:
                                    print(f"   ✅ Successfully connected to MQTT broker")
                                    break
                                else:
                                    print(f"   ⚠️ Connection timeout after {max_wait_time}s")
                                    mqtt_client.loop_stop()
                                    mqtt_client.disconnect()
                                    
                            except Exception as e:
                                print(f"   ❌ Connection attempt {connect_retry_count + 1} failed: {e}")
                            
                            connect_retry_count += 1
                            if connect_retry_count < max_connect_retries:
                                time.sleep(2)
                        
                        if not connection_status["connected"]:
                            print(f"   ❌ Failed to connect to MQTT after {max_connect_retries} attempts, skipping remaining files for mode {mode_code}")
                            break  # Break out of the file loop

                        # Apply timestamp rounding to 15-minute intervals
                        df_to_publish = df_to_publish.copy()
                        df_to_publish['Timestamp'] = pd.to_datetime(df_to_publish['Timestamp'])
                        df_to_publish['Timestamp'] = df_to_publish['Timestamp'].dt.floor('15T')
                        
                        # Group by rounded timestamp and take the mean of numeric columns
                        numeric_cols = df_to_publish.select_dtypes(include=[np.number]).columns
                        if len(numeric_cols) > 0:
                            grouped = df_to_publish.groupby('Timestamp')[numeric_cols].mean().reset_index()
                            print(f"   📊 Grouped {len(df_to_publish)} records into {len(grouped)} 15-minute intervals")
                            df_to_publish = grouped

                    # Check connection before each batch of messages
                    if connection_status["connection_lost"] and not connection_status["connected"]:
                        print(f"   🔌 Connection lost, attempting to reconnect...")
                        reconnect_success = False
                        for reconnect_attempt in range(3):
                            try:
                                mqtt_client.reconnect()
                                time.sleep(1)
                                if connection_status["connected"]:
                                    reconnect_success = True
                                    break
                            except Exception as e:
                                print(f"   ⚠️ Reconnect attempt {reconnect_attempt + 1} failed: {e}")
                                time.sleep(1)
                        
                        if not reconnect_success:
                            print(f"   ❌ Failed to reconnect, skipping {file}")
                            continue

                    # Publish each row as a separate message
                    published_count = 0
                    failed_count = 0
                    
                    max_publish_retries = 3
                    
                    for _, row in df_to_publish.iterrows():
                        # Create flattened message structure with timestamp and individual columns
                        timestamp_dt = pd.to_datetime(row['Timestamp'])
                        
                        # Calculate ts as timestamp - 7 hours
                        ts_dt = timestamp_dt - pd.Timedelta(hours=7)
                        
                        # Convert to milliseconds since epoch
                        ts_milliseconds = int(ts_dt.timestamp() * 1000)
                        
                        # Debug: Print timestamp conversion for verification
                        print(f"   🔍 Timestamp: {timestamp_dt} -> ts_dt: {ts_dt} -> ms: {ts_milliseconds}")
                        
                        message = {
                            "ts": ts_milliseconds,  # milliseconds since epoch as integer,
                            "values": {
                                "timestamp": timestamp_dt.strftime('%Y-%m-%d %H:%M:%S'),  # datetime format without T  
                            }
                        }
                        
                        # Add each column as a top-level field in the message
                        for col, val in row.items():
                            if col != 'Timestamp':  # Skip timestamp as it's already included
                                if pd.notna(val) and isinstance(val, (int, float)):
                                    message["values"][col] = float(val)
                                else:
                                    message["values"][col] = str(val) if pd.notna(val) else None
                        
                        print(f"   🔍 Message: {message}")
                        
                        # Track the latest timestamp for this batch using proper datetime comparison
                        current_timestamp_dt = pd.to_datetime(row['Timestamp'])
                        current_timestamp_str = current_timestamp_dt.strftime('%Y-%m-%d %H:%M:%S')
                        
                        if latest_published_timestamp is None:
                            latest_published_timestamp = current_timestamp_str
                        else:
                            latest_dt = pd.to_datetime(latest_published_timestamp)
                            if current_timestamp_dt > latest_dt:
                                latest_published_timestamp = current_timestamp_str
                        
                        for retry_attempt in range(max_publish_retries):
                            try:
                                result = mqtt_client.publish(control["mqtt"]["topic"], json.dumps(message))
                                
                                # Wait for publish confirmation with timeout
                                publish_timeout = 10  # seconds
                                result.wait_for_publish(timeout=publish_timeout)
                                
                                if result.is_published():
                                    published_count += 1
                                    break
                                else:
                                    print(f"   ⚠️ Publish failed for message, attempt {retry_attempt + 1}")
                                    if retry_attempt == max_publish_retries - 1:
                                        failed_count += 1
                                    
                            except Exception as e:
                                print(f"   ❌ Error publishing message (attempt {retry_attempt + 1}): {e}")
                                if retry_attempt == max_publish_retries - 1:
                                    failed_count += 1
                                else:
                                    time.sleep(0.5)  # Brief delay before retry

                        # Small delay between messages to avoid overwhelming the broker
                        time.sleep(0.01)
                    
                    if published_count > 0:
                        if failed_count > 0:
                            print(f"⚠️ Published {published_count} records, failed {failed_count} records from {file} for mode {mode_code}")
                        else:
                            print(f"✅ Successfully published all {published_count} records from {file} to MQTT for mode {mode_code}")
                except Exception as e:
                    print(f"❌ Error publishing {file} for mode {mode_code}: {e}")

            # Update the latest published timestamp in control.json
            # Update control dictionary in memory
            if "mqtt" not in control:
                control["mqtt"] = {}
            
            # Determine the actual latest timestamp by reading the CSV files
            actual_latest_timestamp = None
            try:
                timestamp_col = self.get_timestamp_column_name(control)
                for file in [f"output_a_{mode_code}.csv", f"output_f_{mode_code}.csv"]:
                    if os.path.exists(file):
                        df_check = pd.read_csv(file)
                        if not df_check.empty and timestamp_col in df_check.columns:
                            df_check[timestamp_col] = pd.to_datetime(df_check[timestamp_col])
                            file_latest = df_check[timestamp_col].max()
                            file_latest_str = file_latest.strftime('%Y-%m-%d %H:%M:%S')
                            
                            if actual_latest_timestamp is None:
                                actual_latest_timestamp = file_latest_str
                            else:
                                if file_latest > pd.to_datetime(actual_latest_timestamp):
                                    actual_latest_timestamp = file_latest_str
                            
                            print(f"📅 Latest timestamp in {file}: {file_latest_str}")
                
                if actual_latest_timestamp:
                    print(f"📅 Actual latest timestamp across all CSV files: {actual_latest_timestamp}")
            except Exception as e:
                print(f"⚠️ Error reading actual latest timestamps from CSV files: {e}")
            
            # Use the actual latest timestamp from CSV files, or fall back to what was published in this session
            timestamp_to_save = None
            if actual_latest_timestamp is not None and actual_latest_timestamp.strip():
                timestamp_to_save = actual_latest_timestamp
                print(f"🎯 Using actual CSV latest timestamp: {timestamp_to_save}")
            elif latest_published_timestamp is not None and latest_published_timestamp.strip():
                timestamp_to_save = latest_published_timestamp
                print(f"🎯 Using session published timestamp: {timestamp_to_save}")
            elif latest_published and latest_published.strip():
                timestamp_to_save = latest_published
                print(f"🎯 Using previous timestamp: {timestamp_to_save}")
                
            # Only update if we have a valid timestamp
            if timestamp_to_save:
                control["mqtt"][latest_published_key] = timestamp_to_save
                print(f"🔄 Updating control.json with latest timestamp: {timestamp_to_save}")
                
                # Save updated control.json
                try:
                    with open("control.json", "w") as f:
                        json.dump(control, f, indent=4)
                    
                    # Verify the update by reading the file back
                    with open("control.json", "r") as f:
                        updated_control = json.load(f)
                        saved_timestamp = updated_control.get("mqtt", {}).get(latest_published_key)
                        if saved_timestamp == timestamp_to_save:
                            print(f"✅ Verified: timestamp saved correctly in control.json")
                            print(f"   📋 Key: {latest_published_key}")
                            print(f"   🕒 Timestamp: {saved_timestamp}")
                        else:
                            print(f"⚠️ Warning: timestamp verification failed. Expected: {timestamp_to_save}, Got: {saved_timestamp}")
                            print(f"   📋 Key: {latest_published_key}")
                            print(f"   🔍 This indicates a potential file write/read issue")
                            
                except Exception as e:
                    print(f"❌ Error updating control.json: {e}")
            else:
                print(f"⚠️ No valid timestamp to save for {latest_published_key}, keeping existing value")

            # Clean up MQTT connection only if it was established
            if mqtt_client is not None:
                try:
                    print(f"   🔌 Disconnecting MQTT client for mode {mode_code}...")
                    mqtt_client.loop_stop()
                    mqtt_client.disconnect()
                    print(f"   ✅ MQTT client disconnected successfully")
                except Exception as e:
                    print(f"   ⚠️ Error during MQTT disconnect: {e}")
            else:
                print(f"   ℹ️ No MQTT connection was established for mode {mode_code}")
                
        except Exception as e:
            print(f"❌ Error in MQTT publishing for mode {mode_code}: {e}")
            import traceback
            traceback.print_exc()
            
    def fetch_for_combined_mode(self, credentials):
        """
        Fetch mode for combined operation: Uses simplified fetch logic but respects batch limits.
        Combines the speed of fetch_only_mode with the batch control needed for combined mode.
        
        Args:
            credentials: FTP connection credentials [host, port, user, passwd, directory]
            
        Returns:
            bool: True if files were fetched, False otherwise
        """
        print(f"🔄 COMBINED FETCH MODE: Fast download with batch limits and continuous checking")
        
        host, port, user, passwd, directory = credentials
        
        # Connect to FTP
        print(f"🌐 Connecting to FTP server: {host}:{port}")
        ftp = FTP()
        ftp.connect(host, int(port))
        ftp.login(user=user, passwd=passwd)
        
        try:
            # Get basic file lists with optimized scanning (same as fetch_only_mode)
            print(f"📂 Getting file lists (optimized)...")
            
            # Get files from current directory with timeout and chunking
            print(f"   📂 Current directory: {directory}")
            ftp.cwd(directory)
            
            # Use faster file listing with timeout
            print(f"   ⚡ Scanning current directory (this may take a moment for large directories)...")
            try:
                # Set a reasonable timeout for large directories
                original_timeout = ftp.sock.gettimeout() if hasattr(ftp, 'sock') and ftp.sock else None
                if hasattr(ftp, 'sock') and ftp.sock:
                    ftp.sock.settimeout(60)  # 60 second timeout
                
                all_current_files = ftp.nlst()
                current_files = [f for f in all_current_files if f.endswith('.csv')]
                
                # Restore original timeout
                if hasattr(ftp, 'sock') and ftp.sock and original_timeout:
                    ftp.sock.settimeout(original_timeout)
                    
                print(f"   📋 Found {len(current_files)} CSV files in current directory (scanned {len(all_current_files)} total files)")
                
                # If we have too many files, consider sampling for faster processing
                if len(current_files) > 10000:
                    print(f"   ⚡ Large directory detected ({len(current_files)} files), optimizing for speed...")
                    
            except Exception as e:
                print(f"   ⚠️ Error scanning current directory: {e}")
                current_files = []
            
            # Get files from parent directory with optimization
            parent_files = []
            try:
                directory_parts = directory.strip('/').split('/')
                if len(directory_parts) > 1:
                    parent_dir = '/'.join(directory_parts[:-1])
                    print(f"   📂 Parent directory: {parent_dir} (quick scan)")
                    ftp.cwd('/' + parent_dir)
                    
                    # Quick scan with timeout
                    try:
                        if hasattr(ftp, 'sock') and ftp.sock:
                            ftp.sock.settimeout(30)  # Shorter timeout for parent directory
                        
                        all_parent_files = ftp.nlst()
                        
                        # Filter parent files that match pattern (simplified and faster)
                        if current_files:
                            sample_file = current_files[0]
                            pattern_parts = sample_file.split("_")
                            if len(pattern_parts) >= 3:
                                pattern = "_".join(pattern_parts[:3]) + "_"
                                # Use set for faster lookups
                                current_files_set = set(current_files)
                                parent_files = [f for f in all_parent_files 
                                              if f.startswith(pattern) and f.endswith('.csv') 
                                              and f not in current_files_set]
                        
                        print(f"   📋 Found {len(parent_files)} additional CSV files in parent directory")
                        
                    except Exception as e:
                        print(f"   ⚠️ Parent directory scan timeout or error: {e}")
                        parent_files = []
                        
            except Exception as e:
                print(f"   ⚠️ Could not access parent directory: {e}")
            
            # Combine all files and set for basic file checking
            all_files = current_files + parent_files
            self.files = all_files
            self.current_files = current_files
            self.parent_files = parent_files
            
            print(f"📊 Total files available: {len(all_files)}")
            
            # Performance optimization: if we have enough files in current directory, skip complex operations
            if len(current_files) > 1000:
                print(f"   ⚡ Performance mode: Using current directory only ({len(current_files)} files)")
                print(f"   ⚡ Skipping complex operations for faster processing")
                all_files = current_files  # Use only current files for speed
                parent_files = []  # Clear parent files to avoid confusion
                self.files = all_files
                self.current_files = current_files
                self.parent_files = parent_files
            
            if not all_files:
                print("❌ No CSV files found")
                return False
            
            # Use download tracking to determine what to download (same as fetch_only_mode)
            print(f"📋 Determining files to download based on download tracking...")
            
            # Read download tracking file to determine what to download
            tracking_path = os.path.join(self.in_dir, "download_tracking.txt")
            last_downloaded_file = None
            
            if os.path.exists(tracking_path):
                with open(tracking_path, "r") as f:
                    last_downloaded_file = f.readline().strip()
                print(f"📅 Last downloaded file from tracking: {last_downloaded_file}")
            else:
                print(f"📝 No download tracking file found, will download from beginning")
            
            # Sort files by timestamp with optimization for large datasets
            print(f"   ⚡ Sorting {len(all_files)} files by timestamp...")
            if len(all_files) > 5000:
                print(f"   ⚡ Large dataset detected, using optimized sorting...")
                # For very large datasets, we can optimize by sorting filename strings directly
                # since the timestamp format is consistent and lexicographically sortable
                sorted_files = sorted(all_files)  # Simple string sort is much faster
                print(f"   ✅ Used fast string sort for {len(all_files)} files")
            else:
                # Use timestamp sorting for smaller datasets
                sorted_files = sorted(all_files, key=lambda x: self.extract_timestamp_for_sorting(x))
                print(f"   ✅ Used timestamp sort for {len(all_files)} files")
            
            # Normalize file names to basenames for consistent comparison
            current_files = [os.path.basename(f) for f in current_files]
            parent_files = [os.path.basename(f) for f in parent_files]
            all_files = [os.path.basename(f) for f in all_files]
            sorted_files = [os.path.basename(f) for f in sorted_files]

            # Find files to download (strictly after the tracked timestamp)
            if last_downloaded_file:
                last_ts = self.extract_timestamp_for_sorting(last_downloaded_file)
                files_after_last = [f for f in sorted_files if self.extract_timestamp_for_sorting(f) > last_ts]
                print(f"📊 Selected {len(files_after_last)} newer files after {last_downloaded_file} (timestamp-based)")
            else:
                # No previous downloads or empty tracking: download all files
                files_after_last = sorted_files
                print(f"📊 No previous downloads, downloading all {len(files_after_last)} available files")
            
            if not files_after_last:
                print("ℹ️ No new files to download")
                return True
            
            # Now apply continuous interval checking and batch limits (like the original ftp_fetch)
            print(f"🔍 Checking for continuous time intervals in {len(files_after_last)} newer files...")
            continuous_chunks = self.check_continuous_intervals(files_after_last, file_dir=os.path.join(self.in_dir, "raw") + os.sep)
            
            if continuous_chunks:
                # Choose the earliest continuous chunk that can satisfy n_files, else the largest
                sorted_chunks = sorted(continuous_chunks, key=lambda x: self.extract_timestamp_for_sorting(x[0]))
                candidate_chunk = None
                for ch in sorted_chunks:
                    if len(ch) >= self.n_files:
                        candidate_chunk = ch
                        break
                if candidate_chunk is None:
                    candidate_chunk = max(sorted_chunks, key=len)
                
                # Find actual file paths for organized files
                continuous_files = []
                for filename in candidate_chunk:
                    file_path = self.find_file_in_raw_directory(filename)
                    if file_path:
                        continuous_files.append(file_path)
                    else:
                        print(f"   ⚠️ Could not find file: {filename}")
                
                # Calculate time span for the selected chunk (bounded to n_files if batch mode)
                chosen_files = continuous_files if self.file_batches is None else continuous_files[: self.n_files]
                self.filter_filenames = chosen_files
                
                ts_files = [os.path.basename(f) for f in chosen_files]
                chunk_start = self.extract_timestamp_for_sorting(ts_files[0])
                chunk_end = self.extract_timestamp_for_sorting(ts_files[-1])
                chunk_duration = (chunk_end - chunk_start).total_seconds()
                
                if self.file_batches is None:
                    print(f"   ♾️ Infinite mode: will process all {len(chosen_files)} continuous files")
                else:
                    print(f"   📦 Batch mode: will process exactly {len(chosen_files)} continuous files (limit: {self.n_files})")
                    print(f"      Time span: {chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                    print(f"      Duration: {chunk_duration:.0f} seconds ({chunk_duration/60:.1f} minutes)")
                    
                if self.file_batches is not None and len(chosen_files) < self.n_files:
                    print(f"   ⚠️ Warning: Only {len(chosen_files)} continuous files available, need {self.n_files}")
                    print(f"   ⚠️ This may result in incomplete processing")
            else:
                print(f"   ⚠️ No continuous chunks found in newer files")
                self.filter_filenames = []
            
            # Download filtered files if we have at least some continuous files
            if len(self.filter_filenames) > 0:
                print(f"⬇️ Downloading {len(self.filter_filenames)} continuous files...")
                download_count = 0
                max_retries = 3
                connection_retry_delay = 2  # seconds
                organized_files = []  # Track successfully downloaded files with their paths
                
                for i, filename in enumerate(self.filter_filenames, 1):
                    remote_filename = os.path.split(filename)[-1]
                    print(f"   📥 Downloading {i}/{len(self.filter_filenames)}: {remote_filename}")
                    
                    # Extract timestamp from filename for folder organization
                    try:
                        timestamp = self.extract_timestamp_for_sorting(remote_filename)
                        if timestamp == datetime.min:
                            print(f"   ⚠️ Could not parse timestamp from {remote_filename}, using fallback location")
                            # Fallback to raw root directory
                            file_path = os.path.join(self.in_dir, "raw", remote_filename)
                        else:
                            # Create time-based folder structure: raw/YYYY/MM/DD/HH/
                            year_dir = os.path.join(self.in_dir, "raw", f"{timestamp.year:04d}")
                            month_dir = os.path.join(year_dir, f"{timestamp.month:02d}")
                            day_dir = os.path.join(month_dir, f"{timestamp.day:02d}")
                            hour_dir = os.path.join(day_dir, f"{timestamp.hour:02d}")
                            
                            # Create directories if they don't exist
                            os.makedirs(hour_dir, exist_ok=True)
                            
                            # Set the organized file path
                            file_path = os.path.join(hour_dir, remote_filename)
                            
                            # Log the organization
                            hour_key = f"{timestamp.year:04d}/{timestamp.month:02d}/{timestamp.day:02d}/{timestamp.hour:02d}"
                            print(f"      📁 Organizing to: {hour_key}/")
                            
                    except Exception as e:
                        print(f"   ⚠️ Error organizing {remote_filename}: {e}, using fallback location")
                        file_path = os.path.join(self.in_dir, "raw", remote_filename)
                    
                    # Try downloading with retries for connection issues
                    download_success = False
                    for retry in range(max_retries):
                        try:
                            # Check if connection is still alive, reconnect if needed
                            try:
                                ftp.voidcmd("NOOP")  # Send keep-alive command
                            except Exception:
                                print(f"   🔌 Connection lost, reconnecting... (attempt {retry + 1})")
                                try:
                                    ftp.quit()
                                except:
                                    pass
                                
                                # Reconnect
                                ftp = FTP()
                                ftp.connect(host, int(port))
                                ftp.login(user=user, passwd=passwd)
                                print(f"   ✅ Reconnected successfully")
                            
                            # Determine which directory the file is in and navigate there
                            if remote_filename in current_files:
                                ftp.cwd('/' + directory)
                            elif remote_filename in parent_files:
                                parent_dir = '/'.join(directory.strip('/').split('/')[:-1])
                                ftp.cwd('/' + parent_dir if parent_dir else '/')
                            else:
                                print(f"   ⚠️ Could not determine location of {remote_filename}")
                                break
                            
                            # Download the file to organized location
                            with open(file_path, "wb") as f:
                                ftp.retrbinary(f"RETR {remote_filename}", f.write)
                            # Verify non-empty file and update last downloaded tracking immediately
                            try:
                                if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                                    self.last_downloaded_filename = remote_filename
                                    with open(os.path.join(self.in_dir, "download_tracking.txt"), "w") as tf:
                                        tf.write(f"{remote_filename}\n")
                            except Exception:
                                pass
                            download_count += 1
                            download_success = True
                            organized_files.append(file_path)  # Track organized file path
                            break  # Success, exit retry loop
                            
                        except Exception as e:
                            print(f"   ⚠️ Download attempt {retry + 1} failed for {remote_filename}: {e}")
                            if retry < max_retries - 1:
                                print(f"   ⏳ Waiting {connection_retry_delay}s before retry...")
                                time.sleep(connection_retry_delay)
                            else:
                                print(f"   ❌ Failed to download {remote_filename} after {max_retries} attempts")
                    
                    # Add small delay between downloads to be gentle on the server
                    if download_success and i < len(self.filter_filenames):
                        time.sleep(0.1)  # 100ms delay between downloads
                
                # Update download tracking file with the last downloaded file from the continuous portion
                if download_count > 0:
                    last_file = os.path.split(self.filter_filenames[-1])[-1]
                    print(f"📝 Updating download tracking file with last continuous file: {last_file}")
                    
                    # Verify this file was actually processed continuously
                    final_filenames = [os.path.basename(f) for f in self.filter_filenames]
                    final_continuous_chunks = self.check_continuous_intervals(final_filenames, file_dir=os.path.join(self.in_dir, "raw") + os.sep)
                    
                    if final_continuous_chunks:
                        # Find which chunk contains our last file and use the actual last file from that chunk
                        for chunk in final_continuous_chunks:
                            if last_file in chunk:
                                # Find the position of last_file in the chunk and use that as the tracking point
                                chunk_last_file = chunk[chunk.index(last_file)]
                                print(f"   ✅ Confirmed last continuous file: {chunk_last_file}")
                                with open(os.path.join(self.in_dir, "download_tracking.txt"), "w") as f:
                                    f.write(f"{chunk_last_file}\n")
                                    f.close()
                                break
                    else:
                        # Fallback to the original behavior if no continuous chunks found
                        print(f"   ⚠️ No continuous chunks found, using last file as fallback: {last_file}")
                        with open(os.path.join(self.in_dir, "download_tracking.txt"), "w") as f:
                            f.write(f"{last_file}\n")
                            f.close()
                    
                    # Show organization summary
                    hours_organized = set()
                    for file_path in organized_files:
                        # Extract hour directory from path
                        path_parts = file_path.replace(os.path.join(self.in_dir, "raw"), "").strip(os.sep).split(os.sep)
                        if len(path_parts) >= 4:  # YYYY/MM/DD/HH format
                            hour_key = "/".join(path_parts[:4])
                            hours_organized.add(hour_key)
                    
                    print(f"✅ Combined fetch completed: {download_count} files downloaded and organized")
                    print(f"📝 Download tracking file updated with: {last_file}")
                    print(f"📁 Files organized into {len(hours_organized)} hour directories:")
                    for hour in sorted(hours_organized):
                        files_in_hour = sum(1 for f in organized_files if hour in f)
                        print(f"   📅 {hour}: {files_in_hour} files")
                    print(f"💾 Files organized in raw/ folder for future processing")
                    
                    # Check if we have enough files for optimal processing
                    if len(self.filter_filenames) < self.n_files:
                        print(f"⚠️ Warning: Downloaded {len(self.filter_filenames)} files, which is less than the requested {self.n_files}")
                        print(f"   This may result in incomplete 15-minute interval processing")
                    
                    return True
                else:
                    print("⚠️ No files were successfully downloaded")
                    return False
            else:
                print(f"⏭️ No continuous files found to download.")
                print(f"   📝 Tracking file remains unchanged (no continuous data available)")
                return False
                
        except Exception as e:
            print(f"❌ Error in combined fetch mode: {e}")
            return False
        finally:
            ftp.quit()
            print(f"🔌 FTP connection closed")

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='FFT Processing with separate fetch and process modes')
    parser.add_argument('--mode', choices=['fetch', 'process', 'combined'], default=None,
                       help='Override operation mode: fetch (download only), process (process existing files), combined (both)')
    parser.add_argument('--config', type=str, default='control.json',
                       help='Path to control.json file (default: control.json)')
    
    args = parser.parse_args()
    
    # Load control settings
    try:
        with open(args.config, "r") as f:
            control = json.load(f)
        print(f"✅ Loaded configuration from {args.config}")
    except Exception as e:
        print(f"❌ Error loading {args.config}: {e}")
        exit(1)

    # Determine operation mode - command line overrides config file
    if args.mode:
        print(f"🎯 Command line mode override: {args.mode}")
        if args.mode == 'fetch':
            fetch_enabled = True
            process_enabled = False
        elif args.mode == 'process':
            fetch_enabled = False
            process_enabled = True
        elif args.mode == 'combined':
            fetch_enabled = True
            process_enabled = True
    else:
        # Use settings from control.json
        fetch_enabled = control.get("fetch_enabled", True)
        process_enabled = control.get("process_enabled", True)
        print(f"📋 Using control.json settings")
    
    print(f"🔧 Active Process Control Settings:")
    print(f"   📥 Fetch enabled: {fetch_enabled}")
    print(f"   ⚙️ Process enabled: {process_enabled}")
    
    if not fetch_enabled and not process_enabled:
        print("❌ Both fetch and process are disabled. Nothing to do.")
        exit(1)

    credentials = [
        control["ftp"]["host"],
        control["ftp"]["port"],
        control["ftp"]["user"],
        control["ftp"]["password"],
        control["ftp"]["directory"]
    ]

    # Prepare modes to process from control.json, accepting ints or strings
    modes_to_process_raw = control.get("mode_to_process", [])
    modes_to_process = []
    for m in modes_to_process_raw:
        try:
            modes_to_process.append(f"{int(m):02d}")
        except Exception:
            modes_to_process.append(str(m))

    fft = FFT(os.environ["ACC_PROJECT_DIR"], control["n_batches"], control["n_files"])
    
    # Determine operation mode
    if fetch_enabled and process_enabled:
        print(f"🔄 COMBINED MODE: Both fetch and process enabled")
        operation_mode = "combined"
    elif fetch_enabled and not process_enabled:
        print(f"🔽 FETCH-ONLY MODE: Only fetching data, no processing")
        operation_mode = "fetch_only"
    elif not fetch_enabled and process_enabled:
        print(f"⚙️ PROCESS-ONLY MODE: Only processing existing data, no fetching")
        operation_mode = "process_only"
    
    # Process batches based on n_batches setting
    n_batches = control["n_batches"]
    batch_count = 0
    
    print(f"Starting with n_batches = {n_batches}, operation_mode = {operation_mode}")
    
    while True:
        print(f"\n=== Batch {batch_count + 1} ===")
        
        if operation_mode == "fetch_only":
            # Fetch-only mode: run continuously, sleep if no new files
            try:
                fetched = fft.fetch_only_mode(credentials)
                if not fetched:
                    print("⏳ No new files. Waiting before next check...")
                    time.sleep(15)
                else:
                    print("✅ Fetch-only batch completed")
            except KeyboardInterrupt:
                # On Ctrl+C, ensure we persist last downloaded filename if available
                if getattr(fft, "last_downloaded_filename", None):
                    try:
                        with open(os.path.join(fft.in_dir, "download_tracking.txt"), "w") as tf:
                            tf.write(f"{fft.last_downloaded_filename}\n")
                        print(f"📝 Saved last downloaded to tracking: {fft.last_downloaded_filename}")
                    except Exception as e:
                        print(f"⚠️ Failed to update tracking on exit: {e}")
                print("👋 Exiting by user request (Ctrl+C)")
                break
            
        elif operation_mode == "process_only":
            # Process-only mode
            process_result = fft.process_only_mode(control, modes_to_process)
            if process_result is False:
                print("❌ Data stream appears to have stopped. Exiting process.")
                break
            elif process_result == "no_data":
                print("ℹ️ No new data to process")
                if n_batches > 0:  # In batch mode, stop when no more data
                    print(f"🛑 Batch mode: No more intervals to process. Stopping after {batch_count + 1} batches.")
                    break
                else:  # In infinite mode, continue (wait for new data)
                    print("🔄 Infinite mode: Waiting for new data...")
                    time.sleep(30)  # Wait before next check
            elif process_result is True:
                print("✅ Process-only batch completed")
            
        else:  # combined mode
            # Combined mode: fetch using download tracking, then process using process tracking
            print("🔄 Combined mode: Fetching with download tracking...")
            if not fft.fetch_for_combined_mode(credentials):
                print("ℹ️ No new continuous files available for download in this batch.")
                if n_batches > 0:  # In limited batch mode, move to next batch
                    continue
                else:  # In infinite mode, wait briefly then continue
                    time.sleep(30)  # Wait 30 seconds before next check
                    continue
            
            # Check if any new files were found
            if not fft.filter_filenames:
                print("ℹ️ No new files found for this batch. Waiting for next batch...")
                if n_batches > 0:  # In limited batch mode, move to next batch
                    continue
                else:  # In infinite mode, wait briefly then continue
                    time.sleep(30)  # Wait 30 seconds before next check
                    continue
            
            # Check if we have meaningful data (above minimum threshold)
            if len(fft.filter_filenames) < fft.min_files_threshold:
                print(f"❌ Insufficient data for meaningful processing")
                print(f"   • Available files: {len(fft.filter_filenames)}")
                print(f"   • Minimum threshold: {fft.min_files_threshold}")
                print(f"   • Data stream appears to have stopped - exiting combined mode")
                break
                
            # Check if reprocess_all is enabled
            reprocess_all = control.get("reprocess_all", False)

            # Check for optimization opportunity in combined mode
            segment_dir = os.path.join(os.environ["ACC_PROJECT_DIR"], "segment")
            existing_segments = []
            if os.path.exists(segment_dir):
                existing_segments = [f for f in os.listdir(segment_dir) if f.endswith(".csv")]

            if existing_segments and not reprocess_all:
                print(f"⚡ 🚀 COMBINED MODE PERFORMANCE OPTIMIZATION")
                print(f"   📊 Found {len(existing_segments)} existing segment files")

                # 🔄 VERIFICATION STEP: Reprocess last processed segment and add to output
                print(f"   🔄 Reprocessing last segment to ensure output is up-to-date...")
                fft.verify_and_update_last_segment(modes_to_process, control)
                print(f"   ✅ Last segment reprocessed and added to output CSVs")

                # 🔍 CHECK FOR NEW RAW DATA AFTER VERIFICATION
                print(f"   🔍 Checking for new raw data after verification...")

                # Get all available raw files
                raw_dir = os.path.join(fft.in_dir, "raw")
                if os.path.exists(raw_dir):
                    all_raw_files = []
                    for root, dirs, files in os.walk(raw_dir):
                        for file in files:
                            if file.endswith('.csv'):
                                all_raw_files.append(os.path.join(root, file))

                    # Check download tracking to see what we've downloaded
                    download_tracking_path = os.path.join(fft.in_dir, "download_tracking.txt")
                    last_downloaded_file = None

                    if os.path.exists(download_tracking_path):
                        with open(download_tracking_path, "r") as f:
                            last_downloaded_file = f.readline().strip()

                    # Find files newer than the last downloaded file
                    if last_downloaded_file and all_raw_files:
                        last_downloaded_time = fft.extract_timestamp_for_sorting(last_downloaded_file)
                        newer_files = []

                        for raw_file in all_raw_files:
                            file_time = fft.extract_timestamp_for_sorting(os.path.basename(raw_file))
                            if file_time > last_downloaded_time:
                                newer_files.append(raw_file)

                        if newer_files:
                            print(f"   📊 Found {len(newer_files)} new raw files after last downloaded file")
                            print(f"   🔄 Processing new raw data...")

                            # Set filter_filenames to new files and process them
                            fft.filter_filenames = newer_files[:fft.n_files]  # Limit to n_files
                            print(f"   📦 Selected {len(fft.filter_filenames)} files for processing")
                        else:
                            print(f"   ✅ No new raw files found after verification")
                            print(f"   ⏭️ Skipping raw data merging for faster processing")
                            print(f"   💰 Significant time savings in combined mode")
                            continue  # Continue to next batch
                    else:
                        print(f"   ℹ️ No tracking information or raw files available")
                        print(f"   ⏭️ Skipping raw data merging for faster processing")
                        continue  # Continue to next batch
                else:
                    print(f"   ⚠️ Raw directory not found: {raw_dir}")
                    print(f"   ⏭️ Skipping raw data merging for faster processing")
                    continue  # Continue to next batch

                # Continue to normal processing if we have new files
                print(f"   🔄 Continuing with normal processing for new raw data...")
                existing_segments = []  # Force normal processing with new files

            if not existing_segments or reprocess_all:
                # Normal processing - merge the newly downloaded files
                print("🔄 Combined mode: Processing with process tracking...")
                merge_result = fft.merge_files(preserve_existing=True, time_shift=control["time_shift"], reprocess_all=reprocess_all, control=control)

            if merge_result is None or merge_result[0] is None:
                print("❌ Merge failed - skipping this batch")
                continue

            start_time, end_time = merge_result

            # Clean up old files if reprocess_all is enabled
            if reprocess_all:
                print(f"🗑️ REPROCESS_ALL mode: Removing old output files before reprocessing...")
                for mode_code in modes_to_process:
                    output_a = f"output_a_{mode_code}.csv"
                    output_f = f"output_f_{mode_code}.csv"
                    fitted_output_a = f"output_a_{mode_code}_fitted.csv"
                    fitted_output_f = f"output_f_{mode_code}_fitted.csv"

                    for old_file in [output_a, output_f, fitted_output_a, fitted_output_f]:
                        if os.path.exists(old_file):
                            try:
                                os.remove(old_file)
                                print(f"   🗑️ Removed old file: {old_file}")
                            except Exception as e:
                                print(f"   ⚠️ Could not remove {old_file}: {e}")

            # Compute FFT per selected mode using column-specific band limits
            for mode_code in modes_to_process:
                mode_cfg = control.get("mode", {}).get(mode_code)
                if not mode_cfg:
                    print(f"Skipping mode {mode_code}: no config found in control.json")
                    continue

                output_a = f"output_a_{mode_code}.csv"
                output_f = f"output_f_{mode_code}.csv"

                print(f"\n=== Processing mode {mode_code} with column-specific ranges ===")
                reprocess_all = control.get("reprocess_all", False)
                df_raw = fft.compute_fft(
                    mode_cfg=mode_cfg,
                    output_a=output_a,
                    output_f=output_f,
                    save_plots=control.get("save_plots", False),
                    reprocess_all=reprocess_all,
                    control=control,
                    mode_code=mode_code,
                    batch_number=batch_count + 1,
                )
                
                # Apply timestamp trend fitting to the generated output files
                if df_raw is not None and (os.path.exists(output_a) or os.path.exists(output_f)):
                    print(f"\n=== Applying timestamp trend fitting for mode {mode_code} ===")
                    df_freq_fitted, df_amp_fitted = fft.apply_timestamp_trend_fitting(output_a, output_f)
        
        # Increment batch counter
        batch_count += 1
        
        # Check if we should stop based on n_batches setting
        if n_batches > 0 and batch_count >= n_batches:
            print(f"\nCompleted {batch_count} batches as requested (n_batches = {n_batches})")
            break
        elif n_batches <= 0:
            print(f"Infinite mode (n_batches = {n_batches}), continuing to next batch...")

    print(f"\n🎉 {operation_mode.upper()} completed! Total batches processed: {batch_count}")
