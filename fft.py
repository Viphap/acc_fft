import json
import os
import re
from datetime import datetime, timedelta
import glob
import threading
import time
import argparse

import matplotlib.pyplot as plt
import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.signal import welch, find_peaks, butter, filtfilt, detrend

os.environ["ACC_PROJECT_DIR"] = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/"

class FFT:
    def __init__(self, data_dir, n_files=15, n_batches=1):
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

        # PSD parameters
        self.min_freq = 0.1                 # Ignore very low freq
        self.welch_nperseg = 2000           # Smaller -> smoother PSD
        self.welch_overlap = 0.75           # High overlap for smoothing
        self.snr_band_hz = 1.5              # Hz half band for noise estimation
        self.smooth_psd_window = 1          # Moving-average smoothing over PSD
        
        print(f"🚀 FFT/PSD System initialized. Output: {self.output_dir}")
    
    def _atomic_write_json(self, target_path, data):
        """Safely write JSON to disk without truncating the original on failure.
        Writes to a temp file, fsyncs, then atomically replaces the target file.
        """
        try:
            dir_name = os.path.dirname(os.path.abspath(target_path)) or "."
            tmp_path = target_path + ".tmp"
            # Write to temp
            with open(tmp_path, 'w') as f:
                json.dump(data, f, indent=4)
                f.flush()
                os.fsync(f.fileno())
            # Replace atomically
            os.replace(tmp_path, target_path)
            return True
        except Exception as e:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            print(f"❌ Atomic JSON write failed for {target_path}: {e}")
            return False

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
            # Save updated control.json safely
            if not self._atomic_write_json("control.json", control_data):
                print("⚠️ Skipped updating control.json due to write failure; old content preserved.")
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
                
                # Save updated control.json safely
                if not self._atomic_write_json("control.json", control_data):
                    print("⚠️ Skipped updating control.json due to write failure; old content preserved.")
            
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
                
                # Save updated control.json safely
                if not self._atomic_write_json("control.json", control_data):
                    print("⚠️ Skipped updating control.json due to write failure; old content preserved.")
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
        
        # Check 15-minute boundary alignment
        start_file = self._find_15min_boundary_start(new_files)
        if start_file:
            start_timestamp = self._extract_timestamp_from_filename(start_file)
            if start_timestamp:
                print(f"   🎯 15-minute boundary start: {os.path.basename(start_file)} ({start_timestamp.strftime('%Y-%m-%d %H:%M:%S')})")
                print(f"   ✅ Using 15-minute boundary alignment")
        
        # Estimate intervals with validation
        print(f"   Processing 15-minute intervals regardless of file count (4 points/hour)")
        
        estimated_segments = self._group_files_by_segments(new_files)
        print(f"   Valid intervals: {len(estimated_segments)}")
        
        # Show interval details
        for i, segment in enumerate(estimated_segments):
            print(f"     Interval {i+1}: {len(segment['files'])} files ({segment['start_time'].strftime('%H:%M:%S')} to {segment['end_time'].strftime('%H:%M:%S')})")
        
        print()
    
    def _get_all_csv_files(self):
        """Get all CSV files from the year/month/day/hour folder structure efficiently."""
        print(f"🔍 Searching for CSV files in: {self.data_dir}")
        all_files = []
        if not os.path.exists(self.data_dir):
            return []
            
        # Determine starting year from tracking to optimize search
        start_year = None
        if self.latest_raw_csv_processed:
            # daq_data_YYYYMMDD_HHMMSS.csv
            match = re.search(r'daq_data_(\d{4})', self.latest_raw_csv_processed)
            if match:
                start_year = int(match.group(1))
                print(f"   (Optimizing search to start from year {start_year})")

        # Use os.scandir for better performance on large directories
        try:
            # Sort years to process them in order
            years = sorted([d for d in os.scandir(self.data_dir) if d.is_dir() and d.name.isdigit()], key=lambda x: x.name)
            for year_entry in years:
                if start_year and int(year_entry.name) < start_year:
                    continue
                
                months = sorted([d for d in os.scandir(year_entry.path) if d.is_dir() and d.name.isdigit()], key=lambda x: x.name)
                for month_entry in months:
                    days = sorted([d for d in os.scandir(month_entry.path) if d.is_dir() and d.name.isdigit()], key=lambda x: x.name)
                    for day_entry in days:
                        hours = sorted([d for d in os.scandir(day_entry.path) if d.is_dir() and d.name.isdigit()], key=lambda x: x.name)
                        for hour_entry in hours:
                            for file_entry in os.scandir(hour_entry.path):
                                if file_entry.is_file() and file_entry.name.endswith(".csv") and file_entry.name.startswith("daq_data_"):
                                    all_files.append(file_entry.path)
        except Exception as e:
            print(f"❌ Error during efficient file search: {e}")
            # Fallback to glob if scandir fails
            pattern = os.path.join(self.data_dir, "*", "*", "*", "*", "*.csv")
            all_files = glob.glob(pattern)

        print(f"📄 Found {len(all_files)} CSV files")
        if all_files:
            all_files.sort()
            print(f"   First file: {os.path.basename(all_files[0])}")
            print(f"   Last file: {os.path.basename(all_files[-1])}")
        return all_files
    
    def _get_new_csv_files(self):
        """Get only new CSV files that haven't been processed yet."""
        all_files = self._get_all_csv_files()
        
        if not all_files:
            return []
        
        # Prefer fast cutoff by latest processed segment from tracking.txt
        if self.latest_segment_processed:
            try:
                # Segment name format: YYYY-MM-DD_HH-MM-SS.csv
                cutoff_dt = datetime.strptime(self.latest_segment_processed.replace('.csv', ''), "%Y-%m-%d_%H-%M-%S")
                print(f"Using segment tracking cutoff (tracking.txt): {self.latest_segment_processed} -> {cutoff_dt}")
                
                # Use binary search to find the cutoff if all_files is very large
                # For now, a linear scan after optimization is okay, but let's be smart
                filtered = []
                for f in reversed(all_files):
                    ts = self._extract_timestamp_from_filename(f)
                    if ts and ts > cutoff_dt:
                        filtered.append(f)
                    else:
                        break # Since all_files is sorted
                filtered.reverse()
                
                print(f"Found {len(filtered)} new CSV files after segment cutoff")
                if filtered:
                    return filtered
                # If none found after cutoff, fall through to raw tracking as safety
            except Exception as e:
                print(f"⚠️ Failed to parse latest segment in tracking.txt: {e}. Falling back to raw tracking.")
        
        # If no raw tracking exists, start from the beginning
        if self.latest_raw_csv_processed is None:
            print("No previous raw tracking found. Starting from the first available file.")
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
    
    def _find_15min_boundary_start(self, files):
        """
        Find the starting file that aligns with 15-minute boundaries (00, 15, 30, 45 minutes).
        This ensures consistent 4 data points per hour.
        """
        if not files:
            return None
        
        # Find the first file that starts at a 15-minute boundary
        for file in files:
            timestamp = self._extract_timestamp_from_filename(file)
            if timestamp is None:
                continue
            
            # Check if this file starts at a 15-minute boundary (00, 15, 30, 45 minutes)
            if timestamp.minute in [0, 15, 30, 45] and timestamp.second == 0:
                print(f"   🎯 Found 15-minute boundary start file: {os.path.basename(file)} ({timestamp.strftime('%Y-%m-%d %H:%M:%S')})")
                return file
        
        # If no perfect boundary found, find the closest one
        print(f"   ⚠️ No perfect 15-minute boundary found, using first available file: {os.path.basename(files[0])}")
        return files[0]
    
    def _predict_interval_end_file(self, start_file, n_files):
        """
        Predict the end file for a 15-minute interval based on the start file and n_files.
        Returns the predicted end filename.
        """
        start_timestamp = self._extract_timestamp_from_filename(start_file)
        if not start_timestamp:
            return None
        
        # Calculate the predicted end timestamp 
        # User expect 15 files per 15 min -> 1 minute per file (60 seconds)
        predicted_end_timestamp = start_timestamp + timedelta(seconds=n_files * 60)
        
        # Format as filename
        predicted_end_filename = f"daq_data_{predicted_end_timestamp.strftime('%Y%m%d_%H%M%S')}.csv"
        return predicted_end_filename
    
    def _find_interval_files(self, start_file, all_files):
        """
        Find all files that belong to a 15-minute interval starting from start_file.
        Returns the list of files for this interval.
        """
        start_timestamp = self._extract_timestamp_from_filename(start_file)
        if not start_timestamp:
            return []
        
        # Calculate the end of this 15-minute interval
        interval_end = start_timestamp + timedelta(minutes=15)
        
        interval_files = []
        for file in all_files:
            file_timestamp = self._extract_timestamp_from_filename(file)
            if file_timestamp and start_timestamp <= file_timestamp < interval_end:
                interval_files.append(file)
        
        return interval_files
    
    def _group_files_by_segments(self, files):
        """Group files into 15-minute intervals (4 points/hour) with a single linear pass."""
        if not files:
            return []
        
        print(f"📊 Processing files in 15-minute intervals for consistent 4 points per hour")
        print(f"📊 Each interval will be processed regardless of file count")
        
        # Find the proper starting file that aligns with 15-minute boundaries
        start_file = self._find_15min_boundary_start(files)
        if not start_file:
            print("   ❌ No valid starting file found")
            return []
        
        # Start from the first boundary-aligned file
        start_index = files.index(start_file)
        aligned_files = files[start_index:]
        print(f"   📍 Starting from file {os.path.basename(start_file)} (index {start_index})")
        print(f"   📄 Processing {len(aligned_files)} aligned files")
        
        segments = []
        i = 0
        while i < len(aligned_files):
            # Require segment to start exactly at 00/15/30/45
            start_ts = self._extract_timestamp_from_filename(aligned_files[i])
            if not start_ts:
                i += 1
                continue
            if not (start_ts.minute in [0, 15, 30, 45] and start_ts.second == 0):
                i += 1
                continue
            
            # Collect files up to < start_ts + 15 minutes
            j = i
            end_boundary = start_ts + timedelta(minutes=15)
            interval_files = []
            while j < len(aligned_files):
                ts_j = self._extract_timestamp_from_filename(aligned_files[j])
                if ts_j is None or ts_j >= end_boundary:
                    break
                interval_files.append(aligned_files[j])
                j += 1
            
            if interval_files:
                end_ts = self._extract_timestamp_from_filename(interval_files[-1])
                segments.append({
                    'files': interval_files,
                    'start_time': start_ts,
                    'end_time': end_ts,
                })
                print(f"   ✅ Created interval segment: {len(interval_files)} files")
                print(f"      Time range: {start_ts.strftime('%H:%M:%S')} to {end_ts.strftime('%H:%M:%S')}")
            
            # Move to next interval (start at j, which is the first file at/after boundary)
            i = j
        
        print(f"📊 Interval grouping complete: {len(segments)} 15-minute intervals created")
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

    def _check_timestamp_exists(self, timestamp, output_f, output_a):
        """Check if a timestamp already exists in the output CSV files."""
        try:
            # Check frequency file
            if os.path.exists(output_f):
                existing_df = pd.read_csv(output_f, index_col=0)
                existing_df.index = pd.to_datetime(existing_df.index)
                if timestamp in existing_df.index:
                    return True
            
            # Check amplitude file
            if os.path.exists(output_a):
                existing_df = pd.read_csv(output_a, index_col=0)
                existing_df.index = pd.to_datetime(existing_df.index)
                if timestamp in existing_df.index:
                    return True
            
            return False
        except Exception as e:
            print(f"   ⚠️ Error checking timestamp existence: {e}")
            return False

    def _smooth_psd(self, Pxx, window=1):
        if window <= 1:
            return Pxx
        kernel = np.ones(window) / window
        return np.convolve(Pxx, kernel, mode="same")

    def _compute_snr(self, f, Pxx, idx, band_hz=1.5):
        f0 = f[idx]
        mask = (f >= f0 - band_hz) & (f <= f0 + band_hz)
        if np.sum(mask) < 5:
            return np.nan
        noise_floor = np.median(Pxx[mask])
        if noise_floor <= 0:
            return np.nan
        return 10 * np.log10(Pxx[idx] / noise_floor)


    def _save_psd_plot(self, column_name, f, Pxx, chosen_peak, peaks, filename, min_freq, max_freq, vsi_rms):
        """Save an enhanced PSD plot with candidates and target mode."""
        try:
            plots_dir = os.path.join(self.output_dir, "plots")
            os.makedirs(plots_dir, exist_ok=True)
            
            timestamp_str = filename.replace('.csv', '').replace(' ', '_').replace(':', '-')
            out_name = f"psd_{column_name}_{timestamp_str}.png"
            filepath = os.path.join(plots_dir, out_name)

            plt.figure(figsize=(10, 5))
            plt.semilogy(f, Pxx, label="PSD (Welch)", color='black', alpha=0.7)
            
            if peaks:
                pf = [p[0] for p in peaks]
                pa = [p[1] for p in peaks]
                plt.scatter(pf, pa, marker='x', color='orange', label='Candidates', alpha=0.8)
            
            if chosen_peak:
                plt.scatter(chosen_peak[0], chosen_peak[1], color='red', s=100, edgecolors='black', label='Target Mode', zorder=5)
                plt.annotate(f"{chosen_peak[0]:.3f}Hz", (chosen_peak[0], chosen_peak[1]), 
                             textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold',
                             bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.5))
            
            plt.title(f"PSD Analysis: {column_name}\nVSI: {vsi_rms:.3f} mm/s | Time: {timestamp_str}")
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("PSD (m/s2)^2/Hz")
            plt.grid(True, which='both', alpha=0.3)
            plt.legend()
            plt.xlim(min_freq, max_freq)
            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"   ⚠️ Failed to save PSD plot for {column_name}: {e}")

    def _compute_psd(self, sampling_rate, column_data, min_freq, max_freq, filename, column_name, save_plots=True):
        """Compute PSD analysis using Welch method."""
        try:
            sig_raw = column_data.to_numpy(dtype=float)
            
            # --- BƯỚC 1: PRE-PROCESSING (Detrend & Bandpass) ---
            lowcut = 0.2
            highcut = 20.0
            sig_detrended = detrend(sig_raw)
            nyq = 0.5 * sampling_rate
            
            # Ensure filtering frequencies are valid
            actual_lowcut = max(0.01, lowcut)
            actual_highcut = min(highcut, nyq * 0.95)
            
            # Filter if possible
            if len(sig_detrended) > 31: # Minimum length for filtfilt with butter(4)
                b, a = butter(4, [actual_lowcut/nyq, actual_highcut/nyq], btype='band')
                sig_clean = filtfilt(b, a, sig_detrended)
            else:
                sig_clean = sig_detrended

            # --- BƯỚC 2: TÍNH VSI (Vibration Severity Index - RMS Velocity) ---
            n = len(sig_clean)
            freqs_fft = np.fft.rfftfreq(n, d=1/sampling_rate)
            fft_vals = np.fft.rfft(sig_clean)
            with np.errstate(divide='ignore', invalid='ignore'):
                vel_fft = fft_vals / (2j * np.pi * freqs_fft)
            vel_fft[0] = 0
            vel_sig = np.fft.irfft(vel_fft, n=n) * 1000 # To mm/s
            vsi_rms = np.sqrt(np.mean(vel_sig**2))

            # --- BƯỚC 3: PSD via Welch ---
            # 20s segments for high resolution
            nperseg = min(int(sampling_rate * 20), len(sig_clean))
            f, Pxx = welch(sig_clean, fs=sampling_rate, nperseg=nperseg, noverlap=int(nperseg * 0.75),
                           window="hann", scaling="density")

            # Use min_freq from argument and fixed highcut for PSD analysis range
            valid = (f >= min_freq) & (f <= actual_highcut)
            f_v = f[valid]
            Pxx_v = Pxx[valid]

            if len(f_v) == 0:
                return 0.0, 0.0

            # --- BƯỚC 4: Peak Detection ---
            noise_floor = np.median(Pxx_v)
            pidx, _ = find_peaks(
                Pxx_v,
                prominence=noise_floor * 0.5, 
                height=np.max(Pxx_v) * 0.01
            )

            # --- BƯỚC 5: Compute SNR & Filter Peaks ---
            snr_threshold_db = 5.0 # default threshold
            peaks = []
            for i in pidx:
                current_f = f_v[i]
                mask_noise = (f_v >= current_f - 0.5) & (f_v <= current_f + 0.5)
                local_noise = np.median(Pxx_v[mask_noise])
                if local_noise > 0:
                    snr_db = 10 * np.log10(Pxx_v[i] / local_noise)
                    if snr_db >= snr_threshold_db:
                        peaks.append((current_f, Pxx_v[i], snr_db))

            # --- BƯỚC 6: Selection Logic ---
            chosen_peak = None
            peaks.sort(key=lambda x: x[0])  # Sort by frequency

            if peaks:
                # 1. HL_var3 and SK5
                if any(k in column_name for k in ['HL_var3', 'SK5']):
                    chosen_peak = peaks[0] 
                # 2. TT (Tower)
                elif any(k in column_name for k in ['TT']): 
                    chosen_peak = peaks[0]
                # 3. Main Girder / SC
                else:
                    if len(peaks) >= 3:
                        chosen_peak = peaks[2] # Mode 3
                    else:
                        chosen_peak = peaks[0]
            
            if chosen_peak:
                chosen_freq = float(chosen_peak[0])
                chosen_amp = float(chosen_peak[1])
                
                if save_plots:
                    self._save_psd_plot(column_name, f_v, Pxx_v, chosen_peak, peaks, filename, min_freq, actual_highcut, vsi_rms)
                
                print(f"   🎯 PSD Peak for {column_name}: {chosen_freq:.3f} Hz (VSI: {vsi_rms:.3f} mm/s)")
                return chosen_freq, chosen_amp
            
            return 0.0, 0.0
        except Exception as e:
            print(f"   ⚠️ PSD computation failed for {column_name}: {e}")
            return 0.0, 0.0

    def _append_segment_results_to_csv(self, segment_freq_data, segment_amp_data, timestamp, output_f, output_a):
        """Append a single segment's FFT results to the output CSV files immediately."""
        try:
            # Proceed regardless of whether timestamp exists, existing deduplication (keep='last') will handle updates
            
            # Append frequency data
            if segment_freq_data:
                # Create a single-row DataFrame for this segment
                freq_row = pd.DataFrame([segment_freq_data], index=[timestamp])
                freq_row.index.name = "Timestamp"
                
                if os.path.exists(output_f):
                    # Read existing and append
                    existing_df = pd.read_csv(output_f, index_col=0)
                    existing_df.index = pd.to_datetime(existing_df.index)
                    combined_df = pd.concat([existing_df, freq_row], axis=0)
                    # Remove duplicates and sort
                    combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
                    combined_df = combined_df.sort_index()
                else:
                    combined_df = freq_row
                
                # Save with formatted timestamp
                df_to_save = combined_df.copy()
                df_to_save.index = df_to_save.index.strftime('%Y-%m-%d %H:%M:%S')
                df_to_save.to_csv(output_f)
                print(f"   💾 Appended frequency data to {output_f}")
            
            # Append amplitude data
            if segment_amp_data:
                # Create a single-row DataFrame for this segment
                amp_row = pd.DataFrame([segment_amp_data], index=[timestamp])
                amp_row.index.name = "Timestamp"
                
                if os.path.exists(output_a):
                    # Read existing and append
                    existing_df = pd.read_csv(output_a, index_col=0)
                    existing_df.index = pd.to_datetime(existing_df.index)
                    combined_df = pd.concat([existing_df, amp_row], axis=0)
                    # Remove duplicates and sort
                    combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
                    combined_df = combined_df.sort_index()
                else:
                    combined_df = amp_row
                
                # Save with formatted timestamp
                df_to_save = combined_df.copy()
                df_to_save.index = df_to_save.index.strftime('%Y-%m-%d %H:%M:%S')
                df_to_save.to_csv(output_a)
                print(f"   💾 Appended amplitude data to {output_a}")
            
            return True
                
        except Exception as e:
            print(f"   ❌ Error appending segment results to CSV: {e}")
            return False

    def compute_fft(
        self,
        sampling_rate=100,
        mode_config=None,
        freq_min=None,
        freq_max=None,
        output_a="output_a.csv",
        output_f="output_f.csv",
        save_plots=True,
        reprocess_all=False,
        attention_list=None,
    ):
        """
        Compute FFT analysis on segment files.

        Args:
            sampling_rate (int): Sampling rate in Hz (default: 100)
            mode_config (dict): Dictionary mapping column patterns to [min, max] frequency ranges.
            freq_min (float): Default minimum frequency (used if no pattern matches).
            freq_max (float): Default maximum frequency (used if no pattern matches).
            output_a (str): Output CSV file path for amplitudes (default: "output_a.csv")
            output_f (str): Output CSV file path for frequencies (default: "output_f.csv")
            save_plots (bool): Whether to save plots to plots folder (default: True)
            reprocess_all (bool): Whether to reprocess all data in segment folder (default: False)
            attention_list (list): List of column patterns that should use PSD instead of FFT.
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
            print(f"Processing all {len(files_to_process)} segment files (reprocess_all=True)")
            
            # Clear existing output files when reprocessing all
            if os.path.exists(output_f):
                os.remove(output_f)
                print(f"   🗑️ Cleared existing frequency output file: {output_f}")
            if os.path.exists(output_a):
                os.remove(output_a)
                print(f"   🗑️ Cleared existing amplitude output file: {output_a}")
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

        # Process each CSV file and append results immediately
        print(f"Processing {len(files_to_process)} segment file(s) for FFT analysis...")
        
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
                continue
            
            # Set the first column as index
            data.set_index(data.columns[0], inplace=True)
            
            # Extract timestamp from filename for indexing
            timestamp_str = filename.replace(".csv", "")
            try:
                # Parse the timestamp from segment filename (new format: YYYY-MM-DD_HH-MM-SS)
                timestamp = datetime.strptime(timestamp_str, "%Y-%m-%d_%H-%M-%S") + timedelta(hours=0, minutes=15, seconds=0)
                # Round to 15-minute interval
                timestamp = self._round_timestamp_to_15min(timestamp)
            except:
                # Fallback to old format if new format fails
                try:
                    start_time_str = timestamp_str.split("_")[0:2]  # YYYYMMDD_HHMMSS
                    timestamp = datetime.strptime("_".join(start_time_str), "%Y%m%d_%H%M%S") + timedelta(hours=0, minutes=15, seconds=0)
                    timestamp = self._round_timestamp_to_15min(timestamp)
                except:
                    timestamp = datetime.now()  # Final fallback
            
            # Process each column and collect results for this segment
            valid_column_count = 0
            segment_freq_data = {}
            segment_amp_data = {}
            
            for column in data.columns:
                numeric_signal = pd.to_numeric(data[column], errors="coerce").dropna()
                numeric_signal = numeric_signal[(numeric_signal >= 4.0) & (numeric_signal <= 20.0)]

                if len(numeric_signal) == 0:
                    print(f"   ⛔ Skipping column '{column}' (no valid numeric data).")
                    continue
                
                # Determine frequency range for this column
                c_freq_min = freq_min
                c_freq_max = freq_max
                
                # If mode_config is provided, check for pattern matches in column name
                if mode_config:
                    for pattern, range_vals in mode_config.items():
                        if pattern in column:
                            try:
                                c_freq_min = float(range_vals[0])
                                c_freq_max = float(range_vals[1])
                                print(f"   🔍 Pattern match '{pattern}' for {column}: using range {c_freq_min}-{c_freq_max} Hz")
                            except (ValueError, TypeError, IndexError) as e:
                                print(f"   ⚠️ Invalid range for pattern '{pattern}': {e}. Using defaults.")
                            break

                # Determine if we should use PSD or FFT based on attention_list
                use_psd = False
                if attention_list:
                    for p in attention_list:
                        if p.lower() in column.lower():
                            use_psd = True
                            print(f"   🎯 Pattern match '{p}' in attention_list for {column}: using PSD")
                            break

                if use_psd:
                    # Use PSD
                    max_frequency, max_amplitude = self._compute_psd(
                        sampling_rate, numeric_signal, 
                        c_freq_min if c_freq_min is not None else 0.1, 
                        c_freq_max if c_freq_max is not None else sampling_rate/2,
                        filename, column, save_plots
                    )
                else:
                    # Use FFT (Existing Logic)
                    signal = numeric_signal.values
                    detrended_signal = signal - np.mean(signal)
                    
                    n = len(detrended_signal)
                    fft_result = np.fft.fft(detrended_signal)
                    freq = np.fft.fftfreq(n, d=1 / sampling_rate)[: n // 2]
                    freq_no_dc = freq[1:]
                    
                    amplitudes = np.abs(fft_result)[: n // 2] / n
                    
                    # Skip DC component (0 Hz) for all columns
                    amplitudes_no_dc = amplitudes[1:]  # Skip DC component
                    
                    # Filter frequencies and corresponding amplitudes if ranges are defined
                    if c_freq_min is not None and c_freq_max is not None:
                        mask = (freq_no_dc >= c_freq_min) & (freq_no_dc <= c_freq_max)
                        filtered_freq = freq_no_dc[mask]
                        filtered_amplitudes = amplitudes_no_dc[mask]
                        print(f"   🔍 Mode filtering for {column}: {c_freq_min}-{c_freq_max} Hz, found {len(filtered_freq)} frequencies")
                    else:
                        # No filtering
                        filtered_freq = freq_no_dc
                        filtered_amplitudes = amplitudes_no_dc
                        print(f"   🔍 No filtering for {column}: using full spectrum ({len(filtered_freq)} frequencies)")
                    
                    # Find the maximum amplitude and its corresponding frequency in the filtered range
                    if len(filtered_amplitudes) > 0:
                        max_amplitude_idx = np.argmax(filtered_amplitudes)
                        max_frequency = filtered_freq[max_amplitude_idx]
                        max_amplitude = filtered_amplitudes[max_amplitude_idx]
                        print(f"   📍 Peak found for {column}: {max_frequency:.3f} Hz, Amp: {max_amplitude:.6f}")
                    else:
                        print(f"   ⚠️ No valid frequencies found for {column} in range {c_freq_min}-{c_freq_max} Hz")
                        max_frequency = 0
                        max_amplitude = 0
                    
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
                        if c_freq_min is not None and c_freq_max is not None:
                            # Show filtered range prominently
                            mask = (freq_no_dc >= c_freq_min) & (freq_no_dc <= c_freq_max)
                            plt.plot(freq_no_dc[mask], amplitudes_no_dc[mask], "b-", linewidth=3, alpha=0.8, 
                                    label=f"Mode Range ({c_freq_min}-{c_freq_max} Hz)")
                            plt.scatter(freq_no_dc[mask], amplitudes_no_dc[mask], c="blue", s=30, alpha=0.8)
                            
                            # Add vertical lines to show the filter boundaries
                            plt.axvline(x=c_freq_min, color='blue', linestyle=':', linewidth=1, alpha=0.7, label=f'Range: {c_freq_min}-{c_freq_max} Hz')
                            plt.axvline(x=c_freq_max, color='blue', linestyle=':', linewidth=1, alpha=0.7)
                            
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
                
                segment_freq_data[column + "_freq"] = max_frequency
                segment_amp_data[column + "_amp"] = max_amplitude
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
                    
                    # Highlight the frequency range for this mode
                    if c_freq_min is not None and c_freq_max is not None:
                        # Show filtered range prominently
                        mask = (freq_no_dc >= c_freq_min) & (freq_no_dc <= c_freq_max)
                        plt.plot(freq_no_dc[mask], amplitudes_no_dc[mask], "b-", linewidth=3, alpha=0.8, 
                                label=f"Mode Range ({c_freq_min}-{c_freq_max} Hz)")
                        plt.scatter(freq_no_dc[mask], amplitudes_no_dc[mask], c="blue", s=30, alpha=0.8)
                        
                        # Add vertical lines to show the filter boundaries
                        plt.axvline(x=c_freq_min, color='blue', linestyle=':', linewidth=1, alpha=0.7, label=f'Range: {c_freq_min}-{c_freq_max} Hz')
                        plt.axvline(x=c_freq_max, color='blue', linestyle=':', linewidth=1, alpha=0.7)
                        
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
            
            # Immediately append this segment's results to the output CSVs
            if segment_freq_data or segment_amp_data:
                data_appended = self._append_segment_results_to_csv(segment_freq_data, segment_amp_data, timestamp, output_f, output_a)
                if data_appended:
                    print(f"   ✅ Data for {filename} handled successfully (new or updated)")
                else:
                    print(f"   ❌ Failed to handle data for {filename}")
            else:
                print(f"   ⚠️ No valid data to append for {filename}")
        
        # Return summary of what was processed
        return True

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

    def publish_mqtt_results(self, control, output_a, output_f, mode_code, republish=False):
        """
        Publish FFT results to MQTT.
        
        Args:
            control (dict): Control configuration
            output_a (str): Amplitude output file path
            output_f (str): Frequency output file path
            mode_code (str): Mode code for this analysis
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

            # Set up connection events and basic reconnect policy
            connected_event = threading.Event()

            def _on_connect(client, userdata, flags, reason_code, properties):
                if reason_code == 0:
                    connected_event.set()
                    print("✅ MQTT connected")
                else:
                    print(f"⚠️ MQTT connect returned non-zero code: {reason_code}")

            def _on_disconnect(client, userdata, flags, reason_code, properties):
                print(f"⚠️ MQTT disconnected: {reason_code}")

            mqtt_client.on_connect = _on_connect
            mqtt_client.on_disconnect = _on_disconnect
            mqtt_client.reconnect_delay_set(min_delay=1, max_delay=30)

            # Increase keepalive to reduce broker idle disconnects
            mqtt_client.connect(control["mqtt"]["broker"], control["mqtt"]["port"], keepalive=120)
            mqtt_client.loop_start()
            # Wait for connection (up to 10s)
            if not connected_event.wait(timeout=10):
                print("❌ MQTT failed to establish connection within timeout. Aborting publish.")
                mqtt_client.loop_stop()
                mqtt_client.disconnect()
                return

            # Get latest published timestamp for this mode
            latest_published_key = f"latest_published_{mode_code}"
            latest_published = control.get("mqtt", {}).get(latest_published_key, None)
            
            latest_published_timestamp = None

            for file in output_files:
                try:
                    df = pd.read_csv(file)
                    df.set_index("Timestamp", inplace=True)
                    df.index = pd.to_datetime(df.index)
                    
                    # Round timestamps to 15-minute intervals for comparison
                    df.index = df.index.map(self._round_timestamp_to_15min)

                    # Filter data based on latest_published and mode
                    if latest_published:
                        latest_published_dt = pd.to_datetime(latest_published)
                        latest_published_dt = self._round_timestamp_to_15min(latest_published_dt)
                        if republish:
                            # Republish mode: include data from the stored latest_published timestamp onward
                            df = df[df.index >= latest_published_dt]
                            print(f"[Republish] Filtering {file}: found {len(df)} records from and after {latest_published}")
                        else:
                            # Normal mode: only publish data strictly newer than latest_published
                            df = df[df.index > latest_published_dt]
                            print(f"Filtering {file}: found {len(df)} new records after {latest_published}")
                    else:
                        print(f"No previous latest publish timestamp found for mode {mode_code}, publishing all {len(df)} records from {file}")
                    
                    if df.empty:
                        print(f"No new data to publish from {file}")
                        continue

                    # Convert index back to string format for publishing
                    df.index = df.index.strftime("%Y-%m-%d %H:%M:%S")

                    # Columns already have _amp or _freq suffixes from the file
                    print(f"Publishing {len(df)} new records from {file}")

                    published_count = 0
                    for index, row in df.iterrows():
                        # Ensure connection is alive before each publish
                        if not mqtt_client.is_connected():
                            print("🔁 MQTT not connected. Attempting to reconnect...")
                            try:
                                mqtt_client.reconnect()
                                time.sleep(0.05)
                            except Exception as reconnect_err:
                                print(f"❌ MQTT reconnect failed: {reconnect_err}")
                                break
                        # Round the timestamp to 15-minute interval for MQTT publishing
                        rounded_timestamp = self._round_timestamp_to_15min(pd.to_datetime(index))
                        message = {
                            "ts": int(((rounded_timestamp - timedelta(hours=7, minutes=0, seconds=0)).timestamp()) * 1000),
                            "values": {
                                "timestamp": rounded_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                                **{col: float(row[col]) for col in row.index},
                            },
                        }
                        try:
                            result = mqtt_client.publish(control["mqtt"]["topic"], json.dumps(message), qos=1)
                            # For QoS 1, this waits until PUBACK is received
                            result.wait_for_publish()
                        except Exception as pub_err:
                            print(f"⚠️ Publish error for timestamp {index}: {pub_err}")
                            # Attempt a single reconnect and retry
                            try:
                                if not mqtt_client.is_connected():
                                    mqtt_client.reconnect()
                                    time.sleep(0.05)
                                    result = mqtt_client.publish(control["mqtt"]["topic"], json.dumps(message), qos=1)
                                    result.wait_for_publish()
                                else:
                                    raise
                            except Exception as retry_err:
                                print(f"❌ Retry publish failed for timestamp {index}: {retry_err}")
                                continue

                        if result.is_published():
                            published_count += 1
                            # Track the latest timestamp that was successfully published (using rounded timestamp)
                            if latest_published_timestamp is None or rounded_timestamp > pd.to_datetime(latest_published_timestamp):
                                latest_published_timestamp = rounded_timestamp.strftime("%Y-%m-%d %H:%M:%S")
                                print(f"🔄 Updated latest_published_timestamp to: {latest_published_timestamp}")
                        else:
                            print(f"⚠️ Failed to publish record for timestamp: {index}")
                        
                    print(f"✅ Successfully published {published_count} new records from {file} to MQTT for mode {mode_code}")
                except Exception as e:
                    print(f"❌ Error publishing {file} for mode {mode_code}: {e}")

            # Update the latest published timestamp in control.json
            print(f"🔄 Updating control.json with latest timestamp: {latest_published_timestamp}")
            
            # Update control dictionary in memory
            if "mqtt" not in control:
                control["mqtt"] = {}
            control["mqtt"][latest_published_key] = latest_published_timestamp if latest_published_timestamp != None else latest_published
            
            # Save updated control.json safely
            try:
                if not self._atomic_write_json("control.json", control):
                    print("⚠️ Skipped updating control.json due to write failure; old content preserved.")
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

            # Small drain to ensure network flush
            time.sleep(0.2)
            mqtt_client.loop_stop()
            mqtt_client.disconnect()
            
        except Exception as e:
            print(f"Error in MQTT publishing: {e}")


def _parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="FFT processing and MQTT publishing")
    parser.add_argument(
        "--republish",
        action="store_true",
        help="Run in republish-only mode: read existing FFT CSVs and publish from the stored latest_published_* timestamp (inclusive)",
    )
    return parser.parse_args()


# --- MAIN ENTRY POINT ---
if __name__ == "__main__":
    args = _parse_args()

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
    
    # Prepare modes to process from control.json
    modes_to_process_raw = control.get("mode_to_process", [])
    modes_to_process = []
    for m in modes_to_process_raw:
        try:
            modes_to_process.append(f"{int(m):02d}")
        except Exception:
            modes_to_process.append(str(m))
    
    # Branch between normal processing mode and republish-only mode
    if args.republish:
        print("\n=== REPUBLISH-ONLY MODE ===")
        print("Skipping segment detection and FFT computation; will publish directly from existing FFT CSVs.")

        # In republish-only mode we do NOT touch segments or raw tracking; we only
        # read the existing FFT outputs and publish from latest_published_* onward.
        for mode_code in modes_to_process:
            mode_cfg = control.get("mode", {}).get(mode_code)
            if not mode_cfg:
                print(f"Skipping mode {mode_code}: no config found in control.json")
                continue

            output_a = f"output_a_{mode_code}.csv"
            output_f = f"output_f_{mode_code}.csv"

            fft.publish_mqtt_results(control, output_a, output_f, mode_code, republish=True)
    else:
        # === NORMAL PROCESSING MODE ===
        # Check if we should reprocess all existing segments
        reprocess_all = control.get("reprocess_all", False)
        
        if reprocess_all:
            print("=== Reprocessing All Existing Segments ===")
            # When reprocessing all, we don't need to process new segments first
            # The compute_fft method will handle processing all existing segment files
            processed_segments = []  # Empty list since we're not processing new segments
            has_new_segments = True  # treat as work to do
        else:
            # Process new segments
            print("=== Processing New Segments ===")
            processed_segments = fft.process_new_segments()
            has_new_segments = len(processed_segments) > 0
            if not has_new_segments:
                print("No new segments to process. Will skip FFT computation and proceed to publishing.")

        # Compute FFT for each mode
        for mode_code in modes_to_process:
            mode_cfg = control.get("mode", {}).get(mode_code)
            if not mode_cfg:
                print(f"Skipping mode {mode_code}: no config found in control.json")
                continue

            # Fallback for old style config or general defaults
            default_min = float(mode_cfg.get("min", 0.5)) if "min" in mode_cfg else None
            default_max = float(mode_cfg.get("max", 1.0)) if "max" in mode_cfg else None

            output_a = f"output_a_{mode_code}.csv"
            output_f = f"output_f_{mode_code}.csv"

            df_raw = None
            if has_new_segments or reprocess_all:
                print(f"\n=== Processing mode {mode_code} ===")
                df_raw = fft.compute_fft(
                    mode_config=mode_cfg,
                    freq_min=default_min,
                    freq_max=default_max,
                    output_a=output_a,
                    output_f=output_f,
                    save_plots=control.get("save_plots", False),
                    reprocess_all=reprocess_all,
                    attention_list=control.get("mode_attention", []),
                )
            else:
                print(f"\n=== No new segments — skipping FFT for mode {mode_code}, proceeding to publish ===")
            
            # Apply timestamp trend fitting to the generated output files
            if df_raw is not None and (os.path.exists(output_a) or os.path.exists(output_f)):
                print(f"\n=== Applying timestamp trend fitting for mode {mode_code} ===")
                df_freq_fitted, df_amp_fitted = fft.apply_timestamp_trend_fitting(output_a, output_f)
            
            # Publish results to MQTT (normal incremental publish)
            fft.publish_mqtt_results(control, output_a, output_f, mode_code, republish=False)
    
    print("\n=== FFT Processing Complete ===")
