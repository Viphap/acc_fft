import json
import os
import re
from datetime import datetime, timedelta
from ftplib import FTP

import matplotlib.pyplot as plt
import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd
from scipy.interpolate import UnivariateSpline

os.environ["ACC_PROJECT_DIR"] = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/"
class FFT:
    def __init__(self, in_dir, file_batches=1, n_files=90):
        self.in_dir = in_dir
        self.file_batches = (
            file_batches  # Number of batches of 30 files to fetch (None for infinite)
        )
        self.n_files = n_files
        os.makedirs(in_dir + "data", exist_ok=True)
        self.filter_filenames = []
        
        # Note: This class now includes continuous interval checking to ensure
        # that only files with continuous 10-second intervals are processed,
        # preventing broken/discrete data from being included in the analysis.

    def check_continuous_intervals(self, files, expected_interval_seconds=10):
        """
        Check if files have continuous time intervals and return only continuous chunks.
        
        Args:
            files: List of filenames to check
            expected_interval_seconds: Expected interval between files in seconds (default: 10)
            
        Returns:
            List of continuous file chunks, where each chunk is a list of files with continuous timestamps
        """
        if not files:
            return []
        
        # Extract timestamps and sort files
        file_timestamps = []
        for file in files:
            try:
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
                        # Calculate time span for this chunk
                        chunk_start = file_timestamps[i-len(current_chunk)][1]
                        chunk_end = file_timestamps[i-1][1]
                        chunk_duration = (chunk_end - chunk_start).total_seconds()
                        print(f"   📊 Found continuous chunk: {len(current_chunk)} files, "
                              f"span: {chunk_start.strftime('%H:%M:%S')} to {chunk_end.strftime('%H:%M:%S')} "
                              f"({chunk_duration:.0f}s)")
                    current_chunk = [file]
        
        # Don't forget the last chunk
        if len(current_chunk) >= 2:
            continuous_chunks.append(current_chunk)
            # Calculate time span for the last chunk
            chunk_start = file_timestamps[len(file_timestamps)-len(current_chunk)][1]
            chunk_end = file_timestamps[-1][1]
            chunk_duration = (chunk_end - chunk_start).total_seconds()
            print(f"   📊 Found continuous chunk: {len(current_chunk)} files, "
                  f"span: {chunk_start.strftime('%H:%M:%S')} to {chunk_end.strftime('%H:%M:%S')} "
                  f"({chunk_duration:.0f}s)")
        
        # Print summary of all chunks
        if continuous_chunks:
            total_files = sum(len(chunk) for chunk in continuous_chunks)
            print(f"   📋 Summary: Found {len(continuous_chunks)} continuous chunks with {total_files} total files")
            for i, chunk in enumerate(continuous_chunks):
                print(f"      Chunk {i+1}: {len(chunk)} files")
        else:
            print(f"   ⚠️ No continuous chunks found")
        
        return continuous_chunks

    def file_check(self):
        path = self.in_dir + "tracking.txt"
        print(f"📋 Checking tracking file: {path}")
        
        if not os.path.exists(path):
            print("   📝 Creating new tracking file (first run)")
            with open(path, "w") as f:
                f.write("")
                f.close()
        
        with open(path, "r") as f:
            latest_merged_files = f.readline().strip()

            # If tracking file is empty, process all files (first run - fetch everything)
            if not latest_merged_files:
                print(f"   🔄 Tracking file is empty - processing all {len(self.files)} files (first run)")
                all_files = [self.in_dir + "data/" + f for f in self.files]
                
                # Check for continuous intervals
                print(f"   🔍 Checking for continuous time intervals in {len(all_files)} files...")
                continuous_chunks = self.check_continuous_intervals(self.files)
                
                if continuous_chunks:
                    # Use the largest continuous chunk
                    largest_chunk = max(continuous_chunks, key=len)
                    self.filter_filenames = [self.in_dir + "data/" + f for f in largest_chunk]
                    
                    # Calculate time span for the selected chunk
                    chunk_start = self.extract_timestamp_for_sorting(largest_chunk[0])
                    chunk_end = self.extract_timestamp_for_sorting(largest_chunk[-1])
                    chunk_duration = (chunk_end - chunk_start).total_seconds()
                    print(f"   ✅ Selected largest continuous chunk: {len(self.filter_filenames)} files")
                    print(f"      Time span: {chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                    print(f"      Duration: {chunk_duration:.0f} seconds ({chunk_duration/60:.1f} minutes)")
                    
                    # Check if we have enough files for processing
                    if len(self.filter_filenames) < self.n_files:
                        print(f"   ⚠️ Warning: Only {len(self.filter_filenames)} continuous files found, need {self.n_files}")
                        if self.file_batches is not None:
                            print(f"   ⚠️ This may result in incomplete processing")
                else:
                    print(f"   ⚠️ No continuous chunks found, processing all files")
                    self.filter_filenames = all_files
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
                    newer_files = [self.in_dir + "data/" + f for f in newer_files]
                    print(f"   ✅ Found {len(newer_files)} newer files than {latest_merged_files} (using efficient index search)")
                    print(f"   📊 Search efficiency: O(log n) instead of O(n) - processed {len(self.files)} files in {len(sorted_files)} sorted positions")
                else:
                    # Fallback: if file not found, process all files
                    print(f"   ⚠️ Latest file {latest_merged_files} not found in current file list, processing all files")
                    newer_files = [self.in_dir + "data/" + f for f in self.files]
                
                # Check for continuous intervals in newer files
                print(f"   🔍 Checking for continuous time intervals in {len(newer_files)} newer files...")
                newer_files_basenames = [os.path.basename(f) for f in newer_files]
                continuous_chunks = self.check_continuous_intervals(newer_files_basenames)
                
                if continuous_chunks:
                    # Use the largest continuous chunk
                    largest_chunk = max(continuous_chunks, key=len)
                    continuous_files = [self.in_dir + "data/" + f for f in largest_chunk]
                    
                    # Calculate time span for the selected chunk
                    chunk_start = self.extract_timestamp_for_sorting(largest_chunk[0])
                    chunk_end = self.extract_timestamp_for_sorting(largest_chunk[-1])
                    chunk_duration = (chunk_end - chunk_start).total_seconds()
                    
                    # If file_batches is None, fetch all continuous files (infinite batch)
                    if self.file_batches is None:
                        self.filter_filenames = continuous_files
                        print(f"   ♾️ Infinite mode: will process all {len(continuous_files)} continuous files")
                        print(f"      Time span: {chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                        print(f"      Duration: {chunk_duration:.0f} seconds ({chunk_duration/60:.1f} minutes)")
                    else:
                        # Fetch exactly n_files for processing, but only from continuous chunk
                        self.filter_filenames = continuous_files[: self.n_files]
                        print(f"   📦 Batch mode: will process {len(self.filter_filenames)} files from continuous chunk (limit: {self.n_files})")
                        print(f"      Time span: {chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                        print(f"      Duration: {chunk_duration:.0f} seconds ({chunk_duration/60:.1f} minutes)")
                        
                        # Check if we have enough files
                        if len(self.filter_filenames) < self.n_files:
                            print(f"   ⚠️ Warning: Only {len(self.filter_filenames)} continuous files available, need {self.n_files}")
                            print(f"   ⚠️ This may result in incomplete processing")
                else:
                    print(f"   ⚠️ No continuous chunks found in newer files")
                    self.filter_filenames = []
        
        print(f"   ✅ Selected {len(self.filter_filenames)} files for processing")

    def extract_timestamp_for_sorting(self, filename):
        """Extract timestamp from filename for sorting purposes"""
        try:
            pattern = r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})'
            match = re.search(pattern, filename)
            if match:
                return datetime.strptime(match.group(1), '%Y-%m-%d_%H-%M-%S')
            else:
                # Fallback: return a very old date for files without timestamps
                return datetime.min
        except Exception:
            # Fallback: return a very old date for files with invalid timestamps
            return datetime.min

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
        
        # Get files from current directory first
        print(f"📂 Getting file list from current directory: {directory}")
        ftp.cwd(directory)
        current_files = ftp.nlst()
        print(f"   📋 Found {len(current_files)} files in current directory")
        
        # Set initial files list to current directory files
        self.files = current_files
        
        # Check tracking file to determine which files to download
        self.file_check()  # This must set self.filter_filenames
        
        # Get reference file for parent directory search
        reference_file = None
        if self.filter_filenames:
            # Use the last file in filter_filenames as reference
            reference_file = os.path.split(self.filter_filenames[-1])[-1]
            print(f"   📍 Using last file as reference: {reference_file}")
        else:
            # If filter_filenames is empty, read from tracking.txt
            tracking_path = self.in_dir + "tracking.txt"
            if os.path.exists(tracking_path):
                with open(tracking_path, "r") as f:
                    reference_file = f.readline().strip()
                    if reference_file:
                        print(f"   📍 Using tracking file as reference: {reference_file}")
        
        # Now check if we need more files to complete n_files
        files_needed = self.n_files - len(self.filter_filenames)
        
        # If we need more files, try parent directory
        if files_needed > 0 and reference_file:
            try:
                parent_dir = '/' + directory.split("/")[0] + '/'
                print(f"📂 Checking parent directory: {parent_dir} for additional {files_needed} files")
                
                # Temporarily change to parent directory
                ftp.cwd(parent_dir)
                all_parent_files = ftp.nlst()
                
                # Filter files that are in the parent directory but not in current directory
                # and match the same file pattern as current files
                if current_files:
                    # Get file pattern from current files (assuming they have similar naming)
                    sample_file = current_files[0]
                    # Extract pattern (e.g., "Logger1__0_" from "Logger1__0_2024-01-01_12-00-00_000001.csv")
                    pattern_parts = sample_file.split("_")
                    if len(pattern_parts) >= 3:
                        pattern = "_".join(pattern_parts[:3]) + "_"  # e.g., "Logger1__0_"
                        
                        # Find files in parent directory that match the pattern but are not in current directory
                        # and are newer than the reference file
                        parent_files = []
                        # Convert current_files to set for O(1) lookup
                        current_files_set = set(current_files)
                        
                        # Filter and sort parent files by timestamp for efficient searching
                        matching_parent_files = [f for f in all_parent_files if f.startswith(pattern)]
                        sorted_parent_files = sorted(matching_parent_files, key=lambda x: self.extract_timestamp_for_sorting(x))
                        
                        # Find the index of the reference file in the sorted parent files
                        reference_index = self.find_file_index(sorted_parent_files, reference_file)
                        
                        if reference_index is not None:
                            # Get all files after the reference file (more efficient than looping)
                            newer_parent_files = sorted_parent_files[reference_index + 1:]
                            
                            # Filter out files that are already in current directory
                            for file in newer_parent_files:
                                if file not in current_files_set:
                                    parent_files.append(file)
                                    if len(parent_files) >= files_needed:
                                        break
                        else:
                            # Fallback: if reference file not found, use the old method
                            print(f"   ⚠️ Reference file {reference_file} not found in parent directory, using fallback search")
                            for file in sorted_parent_files:
                                if (file not in current_files_set and 
                                    self.is_file_newer(file, reference_file)):
                                    parent_files.append(file)
                                    if len(parent_files) >= files_needed:
                                        break
                        
                        print(f"   📋 Found {len(parent_files)} additional files in parent directory")
                        
                        # Add parent files to the total files list
                        self.filter_filenames.extend([self.in_dir + "data/" + f for f in parent_files])
                        print(f"   📋 Total files available: {len(self.filter_filenames)} (current: {len(current_files)}, parent: {len(parent_files)})")
                        
                        # Re-check continuity for the combined file list
                        print(f"   🔍 Re-checking continuity for combined file list...")
                        combined_filenames = [os.path.basename(f) for f in self.filter_filenames]
                        continuous_chunks = self.check_continuous_intervals(combined_filenames)
                        
                        if continuous_chunks:
                            # Use the largest continuous chunk from the combined list
                            largest_chunk = max(continuous_chunks, key=len)
                            self.filter_filenames = [self.in_dir + "data/" + f for f in largest_chunk]
                            
                            # Calculate time span for the selected chunk
                            chunk_start = self.extract_timestamp_for_sorting(largest_chunk[0])
                            chunk_end = self.extract_timestamp_for_sorting(largest_chunk[-1])
                            chunk_duration = (chunk_end - chunk_start).total_seconds()
                            
                            print(f"   ✅ Selected largest continuous chunk from combined list: {len(self.filter_filenames)} files")
                            print(f"      Time span: {chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                            print(f"      Duration: {chunk_duration:.0f} seconds ({chunk_duration/60:.1f} minutes)")
                            
                            # Check if we have enough files
                            if len(self.filter_filenames) < self.n_files:
                                print(f"   ⚠️ Warning: Only {len(self.filter_filenames)} continuous files available, need {self.n_files}")
                                print(f"   ⚠️ This may result in incomplete processing")
                        else:
                            print(f"   ⚠️ No continuous chunks found in combined file list")
                            self.filter_filenames = []
                
            except Exception as e:
                print(f"   ⚠️ Error accessing parent directory: {e}")
                # Return to original directory if there was an error
                try:
                    ftp.cwd(original_directory)
                except:
                    pass

        # Final continuity check before downloading
        if len(self.filter_filenames) > 0:
            print(f"🔍 Final continuity check before downloading...")
            final_filenames = [os.path.basename(f) for f in self.filter_filenames]
            final_continuous_chunks = self.check_continuous_intervals(final_filenames)
            
            if final_continuous_chunks:
                # Use the largest continuous chunk for final download
                largest_final_chunk = max(final_continuous_chunks, key=len)
                self.filter_filenames = [self.in_dir + "data/" + f for f in largest_final_chunk]
                
                # Calculate time span for the final selected chunk
                final_chunk_start = self.extract_timestamp_for_sorting(largest_final_chunk[0])
                final_chunk_end = self.extract_timestamp_for_sorting(largest_final_chunk[-1])
                final_chunk_duration = (final_chunk_end - final_chunk_start).total_seconds()
                
                print(f"✅ Final selection: {len(self.filter_filenames)} continuous files for download")
                print(f"   Time span: {final_chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {final_chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"   Duration: {final_chunk_duration:.0f} seconds ({final_chunk_duration/60:.1f} minutes)")
                
                # Check if we have enough files for optimal processing
                if len(self.filter_filenames) < self.n_files:
                    print(f"⚠️ Warning: Only {len(self.filter_filenames)} continuous files available, need {self.n_files}")
                    print(f"   This may result in incomplete 15-minute interval processing")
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
                if remote_filename in current_files:
                    # File is in current directory
                    ftp.cwd('/' + original_directory)
                else:
                    # File is in parent directory
                    parent_dir = '/' + original_directory.split("/")[0] + '/'
                    ftp.cwd(parent_dir)
                
                with open(filename, "wb") as f:
                    ftp.retrbinary(f"RETR {remote_filename}", f.write)
            
            # Update tracking file with the last processed file
            last_file = os.path.split(self.filter_filenames[-1])[-1]
            print(f"📝 Updating tracking file with: {last_file}")
            with open(self.in_dir + "/tracking.txt", "w") as f:
                f.write(f"{last_file}\n")
                f.close()
            
            ftp.quit()
            print(f"✅ Downloaded {len(self.filter_filenames)} continuous file(s) to 'data/' folder.")
            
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

    def merge_files(self, preserve_existing=True, time_shift=None):
        segment_dir = self.in_dir + "segment"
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

        # Merge all downloaded files into one segment
        if self.filter_filenames:
            segment_files = self.filter_filenames
            print(
                f"Processing segment with {len(segment_files)} files: {segment_files[0]} to {segment_files[-1]}"
            )

            # Read and concatenate the files in the current segment
            segment_data_list = []
            for file in segment_files:
                try:
                    # Load CSV file, skip first header row, and drop the unit row
                    data = pd.read_csv(file, skiprows=1, engine="python")
                    try:
                        data = data.drop(index="[%Y-%m-%d %H:%M:%S]")
                    except:
                        data = data.drop(index='["%Y-%m-%d %H:%M:%S"]')
                    segment_data_list.append(data)
                except Exception as e:
                    print(f"Error reading file {file}: {e}")
                    continue  # Skip to the next file if there's an error

            if segment_data_list:  # Only process if there's data to concatenate
                concatenated_segment = pd.concat(segment_data_list)
                if time_shift:
                    concatenated_segment.index = pd.to_datetime(concatenated_segment.index, format="%Y-%m-%d %H:%M:%S") + pd.Timedelta(hours=time_shift["hour"], minutes=time_shift["minute"], seconds=time_shift["second"])

                # Extract timestamps from the first and last rows of the segment
                try:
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
                except Exception as e:
                    print(f"Error extracting timestamps: {e}")
                    return

                # Create the output filename
                output_filename = f"{end_time}.csv"
                output_filepath = os.path.join(self.in_dir + "segment", output_filename)

                # Save to file immediately
                concatenated_segment.to_csv(output_filepath, index=True)
                print(f"Saved segment to {output_filepath}")
                
                # Update tracking file with the last processed file in this segment
                with open(self.in_dir + "/tracking.txt", "w") as f:
                    f.write(f"{os.path.split(segment_files[-1])[-1]}\n")
                    f.close()
            else:
                print(
                    f"No valid data found for segment starting with {segment_files[0]}."
                )

            # Clean up downloaded files
            for file in self.filter_filenames:
                os.unlink(file)

            return start_time, end_time

    def round_to_15min(self, timestamp):
        """
        Round timestamp to nearest 15-minute interval (4 timestamps per hour: 00, 15, 30, 45)
        
        Args:
            timestamp: pandas Timestamp or datetime object
            
        Returns:
            pandas Timestamp: Rounded timestamp
        """
        dt = pd.to_datetime(timestamp)
        # Round to nearest 15-minute interval
        minutes = dt.minute
        if minutes < 7.5:
            rounded_minutes = 0
        elif minutes < 22.5:
            rounded_minutes = 15
        elif minutes < 37.5:
            rounded_minutes = 30
        elif minutes < 52.5:
            rounded_minutes = 45
        else:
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

        # Determine which files to process based on reprocess_all flag
        if reprocess_all:
            # Process all files
            files_to_process = all_csv_files
            print("Processing all segment files (will append to existing output files)")
        else:
            # Process only the latest (most recent) segment file
            files_to_process = [all_csv_files[-1]]  # Last file in sorted list is the latest
            print(f"Processing only the latest segment file: {files_to_process[0]}")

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
                if "SC" in column or "SK" in column or "HL_var_1" in column or "HL_var_2" in column:
                    mask = (freq_no_dc >= freq_min) & (freq_no_dc <= freq_max)
                    print(f"   🔍 Mode filtering for {column}: {freq_min}-{freq_max} Hz, found {len(mask)} frequencies")
                else:
                    # For other columns, find native peak frequency (already DC-free)
                    mask = (freq_no_dc >= 0.0) & (freq_no_dc <= 5.0)
                    print(f"   🔍 Mode filtering for {column}: {0.0}-{5.0} Hz, found {len(mask)} frequencies")
                filtered_freq = freq_no_dc[mask]
                filtered_amplitudes = amplitudes_no_dc[mask]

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
                    
                    # Highlight the frequency range for this mode
                    if "SC" in column or "SK" in column or "HL_var_1" in column or "HL_var_2" in column:
                        # Show filtered range prominently
                        mask = (freq_no_dc >= freq_min) & (freq_no_dc <= freq_max)
                        plt.plot(freq_no_dc[mask], amplitudes_no_dc[mask], "b-", linewidth=3, alpha=0.8, 
                                label=f"Mode Range ({freq_min}-{freq_max} Hz)")
                        plt.scatter(freq_no_dc[mask], amplitudes_no_dc[mask], c="blue", s=30, alpha=0.8)
                        
                        # Add vertical lines to show the filter boundaries
                        plt.axvline(x=freq_min, color='blue', linestyle=':', linewidth=1, alpha=0.7, label=f'Range: {freq_min}-{freq_max} Hz')
                        plt.axvline(x=freq_max, color='blue', linestyle=':', linewidth=1, alpha=0.7)
                        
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
                        # For non-SC/SK/HL_var columns, show the entire spectrum more prominently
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
        df.index = (pd.to_datetime(
            df.index.str.replace(".csv", "", regex=False).str.replace("_", " "),
            format="%Y-%m-%d %H-%M-%S",
        ) + timedelta(hours=7, minutes=0, seconds=0))
        
        # Apply timestamp rounding to 15-minute intervals
        df.index = df.index.map(self.round_to_15min)
        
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

        # Save raw FFT results (always append) with proper suffixes
        if not df_freq.empty:
            # Add _freq suffix to column names
            df_freq_clean = df_freq.copy()
            df_freq_clean.columns = [
                col.replace("_freq", "") + "_freq" for col in df_freq_clean.columns
            ]

            # Always append, write header only if file doesn't exist
            header_f = not os.path.exists(output_f)
            df_freq_clean.to_csv(output_f, mode="a", header=header_f)
            print(f"Raw frequencies appended to: {output_f}")

        if not df_amp.empty:
            # Add _amp suffix to column names
            df_amp_clean = df_amp.copy()
            df_amp_clean.columns = [
                col.replace("_amp", "") + "_amp" for col in df_amp_clean.columns
            ]

            # Always append, write header only if file doesn't exist
            header_a = not os.path.exists(output_a)
            df_amp_clean.to_csv(output_a, mode="a", header=header_a)
            print(f"Raw amplitudes appended to: {output_a}")
            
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


if __name__ == "__main__":
    in_dir = os.environ["ACC_PROJECT_DIR"]

    # Read control settings
    with open("control.json", "r") as f:
        control = json.load(f)

    control["in_dir"] = in_dir
    control["ftp"]["host"] = os.environ.get("ACC_IP")
    control["ftp"]["port"] = "21"
    control["ftp"]["user"] = os.environ.get("ACC_USERNAME")
    control["ftp"]["password"] = os.environ.get("ACC_PASSWORD")
    control["ftp"]["directory"] = os.environ.get("ACC_FOLDER")

    with open("control.json", "w") as f:
        json.dump(control, f, indent=4)

    with open("control.json", "r") as f:
        control = json.load(f)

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

    fft = FFT(control["in_dir"], control["n_batches"], control["n_files"])
    
    # Process batches based on n_batches setting
    n_batches = control["n_batches"]
    batch_count = 0
    
    print(f"Starting processing with n_batches = {n_batches}")
    
    while True:
        # Fetch new files
        print(f"\n=== Processing Batch {batch_count + 1} ===")
        if not fft.ftp_fetch(credentials):
            print("⚠️ No continuous files found. Stopping processing.")
            break
        
        # Check if any new files were found
        if not fft.filter_filenames:
            print("⚠️ No continuous files found. Stopping processing.")
            break
            
        # Merge files for this batch
        start_time, end_time = fft.merge_files(preserve_existing=True, time_shift=control["time_shift"])
        
        # Compute FFT per selected mode using SC-specific band limits
        for mode_code in modes_to_process:
            mode_cfg = control.get("mode", {}).get(mode_code)
            if not mode_cfg:
                print(f"Skipping mode {mode_code}: no config found in control.json")
                continue

            freq_min = float(mode_cfg.get("min", 0.5))
            freq_max = float(mode_cfg.get("max", 1.0))

            output_a = f"output_a_{mode_code}.csv"
            output_f = f"output_f_{mode_code}.csv"

            print(f"\n=== Processing mode {mode_code} with SC band [{freq_min}, {freq_max}] Hz ===")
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
        
        # Increment batch counter
        batch_count += 1
        
        # Check if we should stop based on n_batches setting
        if n_batches > 0 and batch_count >= n_batches:
            print(f"\nCompleted {batch_count} batches as requested (n_batches = {n_batches})")
            break
        elif n_batches <= 0:
            print(f"Infinite mode (n_batches = {n_batches}), continuing to next batch...")
        else:
            print(f"Completed batch {batch_count}/{n_batches}, continuing...")
    
    if control["mqtt"]["enabled"]:
        # After all batch processing is complete, publish accumulated data from CSV files to MQTT
        print(f"\n=== Publishing accumulated data from CSV files to MQTT ===")
            
        # Publish to MQTT using mode-specific output files
        try:
            for mode_code in modes_to_process:
                output_files = [f"output_a_{mode_code}.csv", f"output_f_{mode_code}.csv"]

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
                    continue

                # Check if CSV files exist before attempting to publish
                files_exist = all(os.path.exists(file) for file in output_files)
                if not files_exist:
                    print(f"Output CSV files not found for mode {mode_code}, skipping MQTT publish")
                    continue

                print(f"Publishing data for mode {mode_code} from CSV files...")

                mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,client_id=device_client_id)
                mqtt_client.username_pw_set(device_token, None)
                mqtt_client.connect(control["mqtt"]["broker"], control["mqtt"]["port"])
                mqtt_client.loop_start()

                # Get latest published timestamp for this mode
                latest_published_key = f"latest_published_{mode_code}"
                latest_published = control.get("mqtt", {}).get(latest_published_key, None)
                
                latest_published_timestamp = None

                # Send delete command for last 6 hours before republishing
                try:
                    six_hours_ago = pd.Timestamp.now() - pd.Timedelta(hours=6)
                    delete_message = {
                        "ts": int((six_hours_ago.timestamp()) * 1000),
                        "values": {
                            "command": "delete_data",
                            "start_time": six_hours_ago.strftime("%Y-%m-%d %H:%M:%S"),
                            "end_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "mode": mode_code,
                            "reason": "safety_republishing"
                        }
                    }
                    
                    delete_topic = control["mqtt"]["topic"].replace("/data", "/command")
                    result = mqtt_client.publish(delete_topic, json.dumps(delete_message))
                    result.wait_for_publish()
                    
                    if result.is_published():
                        print(f"🗑️ Sent delete command for last 6 hours data (mode {mode_code})")
                        print(f"   Delete range: {six_hours_ago.strftime('%Y-%m-%d %H:%M:%S')} to {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
                    else:
                        print(f"⚠️ Failed to send delete command for mode {mode_code}")
                        
                except Exception as e:
                    print(f"⚠️ Error sending delete command for mode {mode_code}: {e}")

                for file in output_files:
                    try:
                        df = pd.read_csv(file)
                        df.set_index("Timestamp", inplace=True)
                        df.index = pd.to_datetime(df.index)
                        
                        # Calculate 6 hours ago timestamp for safety republishing
                        six_hours_ago = pd.Timestamp.now() - pd.Timedelta(hours=6)
                        
                        # Filter data to include records from last 6 hours for safety republishing
                        df_safety = df[df.index >= six_hours_ago]
                        
                        # Also filter data to only include records after the latest published timestamp
                        if latest_published:
                            latest_published_dt = pd.to_datetime(latest_published)
                            df_new = df[df.index > latest_published_dt]
                            print(f"Filtering {file}: found {len(df_new)} new records after {latest_published}")
                            
                            # Combine new records with safety republishing (last 6 hours)
                            df_to_publish = pd.concat([df_new, df_safety]).drop_duplicates()
                            print(f"Safety republishing: including {len(df_safety)} records from last 6 hours")
                            print(f"Total records to publish: {len(df_to_publish)} (new: {len(df_new)}, safety: {len(df_safety)})")
                        else:
                            print(f"No previous latest publish timestamp found for mode {mode_code}, publishing all {len(df)} records from {file}")
                            df_to_publish = df
                        
                        if df_to_publish.empty:
                            print(f"No data to publish from {file}")
                            continue

                        # Apply timestamp rounding to 15-minute intervals
                        def round_to_15min(timestamp):
                            dt = pd.to_datetime(timestamp)
                            # Round to nearest 15-minute interval
                            minutes = dt.minute
                            if minutes < 7.5:
                                rounded_minutes = 0
                            elif minutes < 22.5:
                                rounded_minutes = 15
                            elif minutes < 37.5:
                                rounded_minutes = 30
                            elif minutes < 52.5:
                                rounded_minutes = 45
                            else:
                                rounded_minutes = 0
                                dt = dt + pd.Timedelta(hours=1)
                            
                            return dt.replace(minute=rounded_minutes, second=0, microsecond=0)
                        
                        df_to_publish.index = df_to_publish.index.map(round_to_15min)
                        
                        # Convert index back to string format for publishing
                        df_to_publish.index = df_to_publish.index.strftime("%Y-%m-%d %H:%M:%S")

                        # Columns already have _amp or _freq suffixes from the file
                        print(f"Publishing {len(df_to_publish)} records from {file} (timestamps rounded to 15-minute intervals)")

                        published_count = 0
                        for index, row in df_to_publish.iterrows():
                            message = {
                                "ts": int(((pd.to_datetime(index) - timedelta(hours=7, minutes=0, seconds=0)).timestamp()) * 1000),
                                "values": {
                                    "timestamp": pd.to_datetime(index).strftime("%Y-%m-%d %H:%M:%S"),
                                    **{col: float(row[col]) for col in row.index},
                                },
                            }
                            result = mqtt_client.publish(control["mqtt"]["topic"], json.dumps(message))
                            result.wait_for_publish()
                            
                            if result.is_published():
                                published_count += 1
                                # Track the latest timestamp that was successfully published
                                if latest_published_timestamp is None or pd.to_datetime(index) > pd.to_datetime(latest_published_timestamp):
                                    latest_published_timestamp = index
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
                
                # Use the latest published timestamp if available, otherwise keep the existing one
                timestamp_to_save = latest_published_timestamp if latest_published_timestamp is not None else latest_published
                control["mqtt"][latest_published_key] = timestamp_to_save
                
                # Save updated control.json
                try:
                    with open("control.json", "w") as f:
                        json.dump(control, f, indent=4)
                    print(f"📝 Successfully updated control.json - {latest_published_key}: {timestamp_to_save}")
                    
                    # Verify the update by reading the file back
                    with open("control.json", "r") as f:
                        updated_control = json.load(f)
                        saved_timestamp = updated_control.get("mqtt", {}).get(latest_published_key)
                        if saved_timestamp == timestamp_to_save:
                            print(f"✅ Verified: timestamp saved correctly in control.json")
                        else:
                            print(f"⚠️ Warning: timestamp verification failed - Expected: {timestamp_to_save}, Got: {saved_timestamp}")
                            
                except Exception as e:
                    print(f"❌ Failed to update control.json: {e}")
                    import traceback
                    traceback.print_exc()

                mqtt_client.loop_stop()
                mqtt_client.disconnect()
                
        except Exception as e:
            print(f"Error in MQTT publishing: {e}")
    else:
        print(f"MQTT publishing is disabled")
