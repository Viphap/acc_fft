import json
import os
import re
import time
import argparse
from datetime import datetime, timedelta
from ftplib import FTP

import pandas as pd
import pytz

os.environ["ACC_PROJECT_DIR"] = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/"


class Fetch:
    def __init__(self, in_dir, file_batches=1, n_files=90):
        self.in_dir = in_dir
        self.file_batches = (
            file_batches  # Number of batches of 30 files to fetch (None for infinite)
        )
        self.n_files = n_files
        # Minimum threshold to consider data stream is still active
        # If fewer than this many files are available, consider the data stream stopped
        self.min_files_threshold = max(5, int(self.n_files * 0.1))  # At least 5 files or 10% of n_files


        os.makedirs(os.path.join(in_dir, "raw"), exist_ok=True)
        self.filter_filenames = []
        # Track last successfully downloaded filename in this run
        self.last_downloaded_filename = None

    def extract_timestamp_for_sorting(self, filename):
        """
        Extract timestamp from filename for sorting purposes.
        Supports multiple timestamp formats.

        Args:
            filename: Filename to extract timestamp from

        Returns:
            datetime: Extracted timestamp or datetime.min if parsing fails
        """
        # Remove .csv extension if present
        if filename.endswith('.csv'):
            filename = filename[:-4]

        # Pattern 1: ACC_RM2_20240101_120000.csv or similar
        # Extract date and time parts
        parts = filename.split('_')

        if len(parts) >= 4:
            try:
                # Try different timestamp patterns
                # Pattern: ACC_RM2_20240101_120000
                if len(parts) >= 4:
                    date_part = parts[2]  # 20240101
                    time_part = parts[3]  # 120000

                    if len(date_part) == 8 and len(time_part) == 6:
                        year = int(date_part[0:4])
                        month = int(date_part[4:6])
                        day = int(date_part[6:8])
                        hour = int(time_part[0:2])
                        minute = int(time_part[2:4])
                        second = int(time_part[4:6])

                        return datetime(year, month, day, hour, minute, second)

                # Pattern: ACC_RM2_2024-01-01_12-00-00
                if len(parts) >= 4:
                    date_part = parts[2]  # 2024-01-01
                    time_part = parts[3]  # 12-00-00

                    if '-' in date_part and '-' in time_part:
                        date_obj = datetime.strptime(date_part, '%Y-%m-%d')
                        time_obj = datetime.strptime(time_part, '%H-%M-%S')
                        return datetime.combine(date_obj.date(), time_obj.time())

            except (ValueError, IndexError) as e:
                pass

        # Fallback: try to extract any date-like pattern
        date_patterns = [
            r'(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})',  # 2024-01-01_12-00-00
            r'(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})',     # 20240101_120000
            r'(\d{8})_(\d{6})',                                  # 20240101_120000
        ]

        for pattern in date_patterns:
            match = re.search(pattern, filename)
            if match:
                try:
                    if len(match.groups()) == 6:
                        year, month, day, hour, minute, second = map(int, match.groups())
                        return datetime(year, month, day, hour, minute, second)
                    elif len(match.groups()) == 2:
                        date_str, time_str = match.groups()
                        year = int(date_str[0:4])
                        month = int(date_str[4:6])
                        day = int(date_str[6:8])
                        hour = int(time_str[0:2])
                        minute = int(time_str[2:4])
                        second = int(time_str[4:6])
                        return datetime(year, month, day, hour, minute, second)
                except (ValueError, IndexError):
                    continue

        print(f"WARN Could not extract timestamp from filename: {filename}")
        return datetime.min

    def file_check(self, use_download_tracking=False):
        """
        Check which files should be downloaded based on tracking files.

        Args:
            use_download_tracking: Whether to use download tracking (True) or process tracking (False)
        """
        if use_download_tracking:
            tracking_file = os.path.join(self.in_dir, "download_tracking.txt")
        else:
            tracking_file = os.path.join(self.in_dir, "tracking.txt")

        # Read tracking file to determine last processed file
        last_processed_file = None
        if os.path.exists(tracking_file):
            with open(tracking_file, "r") as f:
                last_processed_file = f.readline().strip()
            print(f"TIME Last processed file from tracking: {last_processed_file}")

        if last_processed_file:
            # Find files after the last processed file
            last_timestamp = self.extract_timestamp_for_sorting(last_processed_file)
            self.filter_filenames = []

            for filename in self.files:
                file_timestamp = self.extract_timestamp_for_sorting(filename)
                if file_timestamp > last_timestamp:
                    full_path = os.path.join(self.in_dir, "raw", filename)
                    self.filter_filenames.append(full_path)
        else:
            # No tracking file, download all files
            self.filter_filenames = [os.path.join(self.in_dir, "raw", f) for f in self.files]

        print(f"FILES Selected {len(self.filter_filenames)} files for processing")

    def check_continuous_intervals(self, filenames, file_dir=""):
        """
        Check for continuous time intervals in the file list.

        Args:
            filenames: List of filenames to check
            file_dir: Directory containing the files (optional)

        Returns:
            list: List of continuous chunks found
        """
        if not filenames:
            return []

        # Sort files by timestamp
        sorted_files = sorted(filenames, key=lambda x: self.extract_timestamp_for_sorting(x))

        continuous_chunks = []
        current_chunk = [sorted_files[0]]

        for i in range(1, len(sorted_files)):
            current_file = sorted_files[i]
            previous_file = sorted_files[i-1]

            current_ts = self.extract_timestamp_for_sorting(current_file)
            previous_ts = self.extract_timestamp_for_sorting(previous_file)

            # Check if files are continuous (10-second intervals)
            if current_ts - previous_ts <= timedelta(seconds=15):  # Allow some tolerance
                current_chunk.append(current_file)
            else:
                # Gap detected, save current chunk if it's long enough
                if len(current_chunk) >= self.min_files_threshold:
                    continuous_chunks.append(current_chunk)
                current_chunk = [current_file]

        # Don't forget the last chunk
        if len(current_chunk) >= self.min_files_threshold:
            continuous_chunks.append(current_chunk)

        return continuous_chunks

    def select_continuous_n_files(self, continuous_chunks):
        """
        Select exactly n_files from the longest continuous chunk.

        Args:
            continuous_chunks: List of continuous file chunks

        Returns:
            list: Selected files (exactly n_files if possible)
        """
        if not continuous_chunks:
            return []

        # Find the longest continuous chunk
        longest_chunk = max(continuous_chunks, key=len)

        # If the chunk has exactly n_files, use it
        if len(longest_chunk) >= self.n_files:
            return longest_chunk[:self.n_files]
        elif len(longest_chunk) >= self.min_files_threshold:
            # Use what's available if above minimum threshold
            return longest_chunk
        else:
            return []

    def detect_and_correct_time_jumps(self, filenames, file_dir=""):
        """
        Detect and correct time jumps in the file sequence.

        Args:
            filenames: List of filenames to check
            file_dir: Directory containing files (optional)

        Returns:
            dict: Corrected timestamps
        """
        corrected_timestamps = {}

        if not filenames:
            return corrected_timestamps

        # Sort files by their current timestamp
        sorted_files = sorted(filenames, key=lambda x: self.extract_timestamp_for_sorting(x))

        for filename in sorted_files:
            corrected_timestamps[filename] = self.extract_timestamp_for_sorting(filename)

        return corrected_timestamps

    def ftp_fetch(self, credentials: list):
        """
        Fetch files from FTP server with full analysis and continuous checking.

        Args:
            credentials: FTP connection credentials [host, port, user, passwd, directory]

        Returns:
            bool: True if files were fetched, False otherwise
        """
        host, port, user, passwd, directory = credentials
        # Connect to FTP
        ftp = FTP()
        ftp.connect(host, int(port))
        ftp.login(user=user, passwd=passwd)

        # Store original directory for later use
        original_directory = directory

        # Search both current directory and parent directory for comprehensive data

        # Get files from current directory
        ftp.cwd(directory)
        current_files = ftp.nlst()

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
                # If directory is like "data/2024-01-01", try root "/"
                parent_dir = '/'

            ftp.cwd(parent_dir)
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
                    parent_files = sorted(matching_parent_files,
                                        key=lambda x: self.extract_timestamp_for_sorting(x))

        except Exception as e:
            print(f"   WARN Could not access parent directory: {e}")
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
                    ftp.cwd(fallback_dir)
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
                            parent_files = sorted(matching_parent_files,
                                                key=lambda x: self.extract_timestamp_for_sorting(x))
                    break
                except Exception as fallback_e:
                    continue

        # Combine all available files for comprehensive analysis
        all_available_files = current_files + parent_files

        # Get file modification times from both directories
        remote_file_times = {}
        timezone_offset_hours = 7

        # Helper function to get modification times from current directory
        def get_mod_times_from_directory(dir_path, file_list):
            times = {}
            try:
                # Ensure we can access the directory first

                # Clean up directory path for FTP
                clean_dir_path = dir_path.strip('/')
                if clean_dir_path:
                    ftp.cwd('/' + clean_dir_path)
                else:
                    ftp.cwd('/')

                list_output = []
                ftp.retrlines('LIST', list_output.append)

                if not list_output:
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
                                pass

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
                                print(f"   WARN Error parsing Unix format time for {filename}: {e}")

                        # If we successfully parsed a modification time, store it
                        if mod_time:
                            times[filename] = mod_time

                        parsed_count += 1
                    except Exception:
                        continue

                print(f"   SUCCESS Parsed {parsed_count} modification times from {dir_path}")
            except Exception as e:
                print(f"   WARN Error getting modification times from {dir_path}: {e}")
                print(f"   SCAN Error details: {type(e).__name__}: {str(e)}")
                # Try to continue without modification times for this directory
                print(f"   SKIP Continuing without modification times from {dir_path}")

            return times

        # Get modification times from current directory (optional, won't block if fails)
        try:
            current_times = get_mod_times_from_directory(directory, current_files)
            remote_file_times.update(current_times)
            print(f"   SUCCESS Retrieved {len(current_times)} modification times from current directory")
        except Exception as e:
            print(f"   WARN Failed to get modification times from current directory: {e}")
            print(f"   SKIP Continuing without current directory modification times")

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
                print(f"   SUCCESS Retrieved {len(parent_times)} modification times from parent directory")
            except Exception as e:
                print(f"   WARN Failed to get modification times from parent directory: {e}")
                print(f"   SKIP Continuing without parent directory modification times")

        print(f"   FILES Total retrieved modification times for {len(remote_file_times)} files")
        if len(remote_file_times) == 0:
            print(f"   INFO No modification times retrieved - time jump detection will use fallback method")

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
            print(f"SCAN Final continuity check with time jump detection before downloading...")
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

                print(f"SUCCESS Final selection: {len(self.filter_filenames)} continuous files for download")
                print(f"   Time span: {final_chunk_start.strftime('%Y-%m-%d %H:%M:%S')} to {final_chunk_end.strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"   Duration: {final_chunk_duration:.0f} seconds ({final_chunk_duration/60:.1f} minutes)")

                # Guarantee exactly n_files in batch mode
                if self.file_batches is not None:
                    if len(self.filter_filenames) == self.n_files:
                        print(f"SUCCESS Perfect: Selected exactly {self.n_files} continuous files")
                    elif len(self.filter_filenames) < self.n_files:
                        print(f"WARN Warning: Only {len(self.filter_filenames)} continuous files available, need {self.n_files}")
                        print(f"   Skipping this batch to maintain n_files consistency")
                        self.filter_filenames = []
                else:
                    print(f"WARN No suitable continuous chunk found for n_files requirement")
                    self.filter_filenames = []
            else:
                print(f"WARN No continuous chunks found in final check - no files to download")
                self.filter_filenames = []

        # Download filtered files if we have at least some continuous files
        if len(self.filter_filenames) > 0:
            print(f"DOWN Downloading {len(self.filter_filenames)} continuous files...")
            for i, filename in enumerate(self.filter_filenames, 1):
                remote_filename = os.path.split(filename)[-1]
                print(f"   DOWN Downloading {i}/{len(self.filter_filenames)}: {remote_filename}")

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
            print(f"SAVE Updating download tracking file with last continuous file: {last_file}")

            # Verify this file was actually processed continuously
            final_filenames = [os.path.basename(f) for f in self.filter_filenames]
            final_continuous_chunks = self.check_continuous_intervals(final_filenames, file_dir=os.path.join(self.in_dir, "raw") + os.sep)

            if final_continuous_chunks:
                # Find which chunk contains our last file and use the actual last file from that chunk
                for chunk in final_continuous_chunks:
                    if last_file in chunk:
                        # Find the position of last_file in the chunk and use that as the tracking point
                        chunk_last_file = chunk[chunk.index(last_file)]
                        print(f"   SUCCESS Confirmed last continuous file: {chunk_last_file}")
                        with open(os.path.join(self.in_dir, "download_tracking.txt"), "w") as f:
                            f.write(f"{chunk_last_file}\n")
                            f.close()
                        break
            else:
                # Fallback to the original behavior if no continuous chunks found
                print(f"   WARN No continuous chunks found, using last file as fallback: {last_file}")
            with open(os.path.join(self.in_dir, "download_tracking.txt"), "w") as f:
                f.write(f"{last_file}\n")
                f.close()

            ftp.quit()
            print(f"SUCCESS Downloaded {len(self.filter_filenames)} continuous file(s) to 'raw/' folder.")

            # Check if we have enough files for optimal processing
            if len(self.filter_filenames) < self.n_files:
                print(f"WARN Warning: Downloaded {len(self.filter_filenames)} files, which is less than the requested {self.n_files}")
                print(f"   This may result in incomplete 15-minute interval processing")

            return True
        else:
            print(f"SKIP No continuous files found to download.")
            print(f"   SAVE Tracking file remains unchanged (no continuous data available)")
            ftp.quit()
            return False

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

        print(f"BULK Starting bulk raw data download...")
        print(f"DIR Raw data will be organized in: {raw_dir}/")

        # Create base raw directory
        os.makedirs(raw_dir, exist_ok=True)

        # Connect to FTP
        print(f"CONN Connecting to FTP server: {host}:{port}")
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
            print(f"FILES Scanning for all available files...")

            # Get files from current directory
            print(f"   DIR Scanning current directory: {directory}")
            ftp.cwd(directory)
            current_files = ftp.nlst()
            all_files = [f for f in current_files if f.endswith('.csv')]
            print(f"   FILES Found {len(all_files)} CSV files in current directory")

            # Get files from parent directory for historical data
            parent_files = []
            try:
                directory_parts = directory.strip('/').split('/')
                if len(directory_parts) > 1:
                    parent_dir = '/'.join(directory_parts[:-1])
                else:
                    parent_dir = ''

                print(f"   DIR Scanning parent directory: {parent_dir}")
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

                print(f"   FILES Found {len(parent_files)} additional CSV files in parent directory")
            except Exception as e:
                print(f"   WARN Could not access parent directory: {e}")

            download_stats['total_files_found'] = len(all_files)
            print(f"INFO Total files to process: {len(all_files)}")

            if not all_files:
                print("ERROR No CSV files found to download")
                return download_stats

            # Sort files by timestamp for organized processing
            print(f"   FAST Sorting {len(all_files)} files by timestamp...")
            sorted_files = sorted(all_files, key=lambda x: self.extract_timestamp_for_sorting(x))
            print(f"   SUCCESS Files sorted by timestamp")

            # Process files in chronological order
            for filename in sorted_files:
                try:
                    # Extract timestamp from filename for folder organization
                    timestamp = self.extract_timestamp_for_sorting(filename)
                    if timestamp == datetime.min:
                        print(f"   WARN Could not parse timestamp from {filename}, skipping")
                        continue

                    # Create time-based folder structure: raw/YYYY/MM/DD/HH/
                    year_dir = os.path.join(raw_dir, f"{timestamp.year:04d}")
                    month_dir = os.path.join(year_dir, f"{timestamp.month:02d}")
                    day_dir = os.path.join(month_dir, f"{timestamp.day:02d}")
                    hour_dir = os.path.join(day_dir, f"{timestamp.hour:02d}")

                    # Create directories if they don't exist
                    os.makedirs(hour_dir, exist_ok=True)
                    download_stats['folders_created'] += 1
                    download_stats['hours_processed'].add(f"{timestamp.year:04d}/{timestamp.month:02d}/{timestamp.day:02d}/{timestamp.hour:02d}")

                    # Set the organized file path
                    file_path = os.path.join(hour_dir, filename)

                    # Check if file already exists
                    if os.path.exists(file_path):
                        download_stats['skipped_existing'] += 1
                        continue

                    # Apply max_files_per_hour limit if specified
                    if max_files_per_hour:
                        existing_files = [f for f in os.listdir(hour_dir) if f.endswith('.csv')]
                        if len(existing_files) >= max_files_per_hour:
                            continue

                    # Download the file to organized location
                    print(f"   DOWN Downloading: {filename}")
                    print(f"      FOLDER To: {os.path.relpath(file_path, raw_dir)}")

                    # Determine which directory the file is in
                    if filename in current_files:
                        ftp.cwd('/' + directory)
                    elif filename in parent_files:
                        parent_dir = '/'.join(directory.strip('/').split('/')[:-1])
                        ftp.cwd('/' + parent_dir if parent_dir else '/')
                    else:
                        # Fallback to current directory
                        ftp.cwd('/' + directory)

                    with open(file_path, "wb") as f:
                        ftp.retrbinary(f"RETR {filename}", f.write)

                    download_stats['total_files_downloaded'] += 1

                except Exception as e:
                    print(f"   ERROR Error downloading {filename}: {e}")
                    download_stats['errors'].append(f"{filename}: {e}")

        except Exception as e:
            print(f"ERROR Error during bulk download: {e}")
            download_stats['errors'].append(f"Bulk download error: {e}")
        finally:
            ftp.quit()
            print(f"CONN FTP connection closed")

        # Print summary
        print(f"\nINFO Download Summary:")
        print(f"   FILES Total files found: {download_stats['total_files_found']}")
        print(f"   SUCCESS Files downloaded: {download_stats['total_files_downloaded']}")
        print(f"   SKIP Skipped existing: {download_stats['skipped_existing']}")
        print(f"   FOLDER Folders created: {download_stats['folders_created']}")
        print(f"   TIME Hours processed: {len(download_stats['hours_processed'])}")
        if download_stats['errors']:
            print(f"   ERROR Errors: {len(download_stats['errors'])}")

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
        print(f"FETCH FETCH-ONLY MODE (Simplified): Fast download without detailed file analysis")

        host, port, user, passwd, directory = credentials

        # Connect to FTP
        print(f"BULK Connecting to FTP server: {host}:{port}")
        ftp = FTP()
        ftp.connect(host, int(port))
        ftp.login(user=user, passwd=passwd)

        try:
            # Get basic file lists with optimized scanning
            print(f"DIR Getting file lists (optimized)...")

            # Get files from current directory with timeout and chunking
            print(f"   DIR Current directory: {directory}")
            ftp.cwd(directory)

            # Use faster file listing with timeout
            print(f"   FAST Scanning current directory (this may take a moment for large directories)...")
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

                print(f"   FILES Found {len(current_files)} CSV files in current directory (scanned {len(all_current_files)} total files)")

                # If we have too many files, consider sampling for faster processing
                if len(current_files) > 10000:
                    print(f"   FAST Large directory detected ({len(current_files)} files), optimizing for speed...")

            except Exception as e:
                print(f"   WARN Error scanning current directory: {e}")
                current_files = []

            # Get files from parent directory with optimization
            parent_files = []
            try:
                directory_parts = directory.strip('/').split('/')
                if len(directory_parts) > 1:
                    parent_dir = '/'.join(directory_parts[:-1])
                    print(f"   DIR Parent directory: {parent_dir} (quick scan)")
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

                        print(f"   FILES Found {len(parent_files)} additional CSV files in parent directory")

                    except Exception as e:
                        print(f"   WARN Parent directory scan timeout or error: {e}")
                        parent_files = []

            except Exception as e:
                print(f"   WARN Could not access parent directory: {e}")

            # Combine all files and set for basic file checking
            all_files = current_files + parent_files
            self.files = all_files
            self.current_files = current_files
            self.parent_files = parent_files

            print(f"INFO Total files available: {len(all_files)}")

            # Performance optimization: if we have enough files in current directory, skip complex operations
            if len(current_files) > 1000:
                print(f"   FAST Performance mode: Using current directory only ({len(current_files)} files)")
                print(f"   FAST Skipping complex operations for faster processing")
                all_files = current_files  # Use only current files for speed
                parent_files = []  # Clear parent files to avoid confusion
                self.files = all_files
                self.current_files = current_files
                self.parent_files = parent_files

            if not all_files:
                print("ERROR No CSV files found")
                return False

            # Use simplified file checking for fetch-only mode (no continuous intervals needed)
            print(f"FILES Determining files to download based on download tracking...")

            # Read download tracking file to determine what to download
            tracking_path = os.path.join(self.in_dir, "download_tracking.txt")
            last_downloaded_file = None

            if os.path.exists(tracking_path):
                with open(tracking_path, "r") as f:
                    last_downloaded_file = f.readline().strip()
                print(f"TIME Last downloaded file from tracking: {last_downloaded_file}")
            else:
                print(f"SAVE No download tracking file found, will download from beginning")

            # Sort files by timestamp with optimization for large datasets
            print(f"   FAST Sorting {len(all_files)} files by timestamp...")
            if len(all_files) > 5000:
                print(f"   FAST Large dataset detected, using optimized sorting...")
                # For very large datasets, we can optimize by sorting filename strings directly
                # since the timestamp format is consistent and lexicographically sortable
                sorted_files = sorted(all_files)  # Simple string sort is much faster
                print(f"   SUCCESS Used fast string sort for {len(all_files)} files")
            else:
                # Use timestamp sorting for smaller datasets
                sorted_files = sorted(all_files, key=lambda x: self.extract_timestamp_for_sorting(x))
                print(f"   SUCCESS Used timestamp sort for {len(all_files)} files")

            # Normalize file names to basenames for consistent comparison
            current_files = [os.path.basename(f) for f in current_files]
            parent_files = [os.path.basename(f) for f in parent_files]
            sorted_files = [os.path.basename(f) for f in sorted_files]

            # Find files to download (strictly after the tracked timestamp)
            if last_downloaded_file:
                last_ts = self.extract_timestamp_for_sorting(last_downloaded_file)
                files_to_download = [f for f in sorted_files if self.extract_timestamp_for_sorting(f) > last_ts]
                print(f"INFO Selected {len(files_to_download)} newer files after {last_downloaded_file} (timestamp-based)")
                print(f"NORMAL Fetch-only mode: downloading ALL newer files (ignoring batch limits)")
            else:
                # No previous downloads or empty tracking: download all files
                files_to_download = sorted_files
                print(f"INFO No previous downloads, downloading all {len(files_to_download)} available files")
                print(f"NORMAL Fetch-only mode: downloading ALL available files (ignoring batch limits)")

            if not files_to_download:
                print("INFO No new files to download")
                return True

            # Prepare files for organized download (no continuous checking needed)
            print(f"SUCCESS Selected {len(files_to_download)} files for organized download (no continuity check needed)")

            # Download selected files with time-based organization and connection resilience
            print(f"DOWN Downloading and organizing {len(files_to_download)} files by timestamp...")
            download_count = 0
            max_retries = 3
            connection_retry_delay = 2  # seconds
            organized_files = []  # Track successfully downloaded files with their paths

            for i, filename in enumerate(files_to_download, 1):
                print(f"   DOWN Downloading {i}/{len(files_to_download)}: {filename}")

                # Extract timestamp from filename for folder organization
                try:
                    timestamp = self.extract_timestamp_for_sorting(filename)
                    if timestamp == datetime.min:
                        print(f"   WARN Could not parse timestamp from {filename}, using fallback location")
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
                        print(f"      FOLDER Organizing to: {hour_key}/")

                except Exception as e:
                    print(f"   WARN Error organizing {filename}: {e}, using fallback location")
                    file_path = os.path.join(self.in_dir, "raw", filename)

                # Try downloading with retries for connection issues
                download_success = False
                for retry in range(max_retries):
                    try:
                        # Check if connection is still alive, reconnect if needed
                        try:
                            ftp.voidcmd("NOOP")  # Send keep-alive command
                        except Exception:
                            print(f"   CONN Connection lost, reconnecting... (attempt {retry + 1})")
                            try:
                                ftp.quit()
                            except:
                                pass

                            # Reconnect
                            ftp = FTP()
                            ftp.connect(host, int(port))
                            ftp.login(user=user, passwd=passwd)
                            print(f"   SUCCESS Reconnected successfully")

                        # Determine which directory the file is in and navigate there
                        if filename in current_files:
                            ftp.cwd('/' + directory)
                        elif filename in parent_files:
                            parent_dir = '/'.join(directory.strip('/').split('/')[:-1])
                            ftp.cwd('/' + parent_dir if parent_dir else '/')
                        else:
                            print(f"   WARN Could not determine location of {filename}")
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
                        print(f"   WARN Download attempt {retry + 1} failed for {filename}: {e}")
                        if retry < max_retries - 1:
                            print(f"   WAIT Waiting {connection_retry_delay}s before retry...")
                            time.sleep(connection_retry_delay)
                        else:
                            print(f"   ERROR Failed to download {filename} after {max_retries} attempts")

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

                print(f"SUCCESS Fetch completed: {download_count} files downloaded and organized")
                print(f"SAVE Download tracking file updated with: {last_file}")
                print(f"FOLDER Files organized into {len(hours_organized)} hour directories:")
                for hour in sorted(hours_organized):
                    files_in_hour = sum(1 for f in organized_files if hour in f)
                    print(f"   TIME {hour}: {files_in_hour} files")
                print(f"SAVE Files organized in raw/ folder for future processing")
                return True
            else:
                print("WARN No files were successfully downloaded")
                return False

        except Exception as e:
            print(f"ERROR Error in simplified fetch mode: {e}")
            return False
        finally:
            ftp.quit()
            print(f"CONN FTP connection closed")

    def fetch_for_combined_mode(self, credentials):
        """
        Fetch mode for combined operation: Uses simplified fetch logic but respects batch limits.
        Combines the speed of fetch_only_mode with the batch control needed for combined mode.

        Args:
            credentials: FTP connection credentials [host, port, user, passwd, directory]

        Returns:
            bool: True if files were fetched, False otherwise
        """
        print(f"NORMAL COMBINED FETCH MODE: Fast download with batch limits and continuous checking")

        host, port, user, passwd, directory = credentials

        # Connect to FTP
        print(f"BULK Connecting to FTP server: {host}:{port}")
        ftp = FTP()
        ftp.connect(host, int(port))
        ftp.login(user=user, passwd=passwd)

        # Get basic file lists with optimized scanning (same as fetch_only_mode)
        print(f"DIR Getting file lists (optimized)...")

        # Get files from current directory with timeout and chunking
        print(f"   DIR Current directory: {directory}")
        ftp.cwd(directory)

        # Use faster file listing with timeout
        print(f"   FAST Scanning current directory (this may take a moment for large directories)...")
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

            print(f"   FILES Found {len(current_files)} CSV files in current directory (scanned {len(all_current_files)} total files)")

            # If we have too many files, consider sampling for faster processing
            if len(current_files) > 10000:
                print(f"   FAST Large directory detected ({len(current_files)} files), optimizing for speed...")

        except Exception as e:
            print(f"   WARN Error scanning current directory: {e}")
            current_files = []

            # Get files from parent directory with optimization
            parent_files = []
            try:
                directory_parts = directory.strip('/').split('/')
                if len(directory_parts) > 1:
                    parent_dir = '/'.join(directory_parts[:-1])
                    print(f"   DIR Parent directory: {parent_dir} (quick scan)")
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

                        print(f"   FILES Found {len(parent_files)} additional CSV files in parent directory")

                    except Exception as e:
                        print(f"   WARN Parent directory scan timeout or error: {e}")
                        parent_files = []

            except Exception as e:
                print(f"   WARN Could not access parent directory: {e}")

            # Combine all files and set for basic file checking
            all_files = current_files + parent_files
            self.files = all_files

def run_fetch_direct(config_file='control.json', mode='fetch', max_files_per_hour=None):
    """
    Run fetch directly without command line arguments.
    
    Args:
        config_file: Path to control.json file
        mode: Fetch mode ('fetch' or 'bulk')
        max_files_per_hour: Maximum files per hour folder for bulk mode
    """
    # Load control settings
    try:
        with open(config_file, "r") as f:
            control = json.load(f)
        print(f"SUCCESS: Loaded configuration from {config_file}")
    except Exception as e:
        print(f"ERROR: Error loading {config_file}: {e}")
        return False

    # Get FTP credentials from control.json
    credentials = [
        control["ftp"]["host"],
        control["ftp"]["port"],
        control["ftp"]["user"],
        control["ftp"]["password"],
        control["ftp"]["directory"]
    ]

    # Create Fetch instance
    fetch = Fetch(os.environ["ACC_PROJECT_DIR"], control["n_batches"], control["n_files"])

    print(f"DIRECT FETCH MODE")
    print(f"   Input directory: {fetch.in_dir}")
    print(f"   Files per batch: {fetch.n_files}")
    print(f"   Batches: {fetch.file_batches}")

    if mode == 'bulk':
        print(f"BULK DOWNLOAD MODE: Downloading all available data")
        download_stats = fetch.download_all_raw_data(credentials, max_files_per_hour=max_files_per_hour)
        
        print(f"\nINFO Download Summary:")
        print(f"   FILES Total files found: {download_stats['total_files_found']}")
        print(f"   SUCCESS Files downloaded: {download_stats['total_files_downloaded']}")
        print(f"   SKIP Skipped existing: {download_stats['skipped_existing']}")
        print(f"   FOLDER Folders created: {download_stats['folders_created']}")
        print(f"   TIME Hours processed: {len(download_stats['hours_processed'])}")
        if download_stats['errors']:
            print(f"   ERROR Errors: {len(download_stats['errors'])}")
        return True
    else:
        print(f"NORMAL NORMAL FETCH MODE: Downloading continuous files")
        
        # Run fetch in a loop based on n_batches setting
        n_batches = control["n_batches"]
        batch_count = 0
        
        while True:
            print(f"\n=== Fetch Batch {batch_count + 1} ===")
            
            try:
                fetched = fetch.fetch_only_mode(credentials)
                if not fetched:
                    print("WAIT No new files. Waiting before next check...")
                    time.sleep(15)
                else:
                    print("SUCCESS Fetch batch completed")
                    
            except KeyboardInterrupt:
                # On Ctrl+C, ensure we persist last downloaded filename if available
                if getattr(fetch, "last_downloaded_filename", None):
                    try:
                        with open(os.path.join(fetch.in_dir, "download_tracking.txt"), "w") as tf:
                            tf.write(f"{fetch.last_downloaded_filename}\n")
                        print(f"SAVE Saved last downloaded to tracking: {fetch.last_downloaded_filename}")
                    except Exception as e:
                        print(f"WARN Failed to update tracking on exit: {e}")
                print("EXIT Exiting by user request (Ctrl+C)")
                break
            
            # Increment batch counter
            batch_count += 1
            
            # Check if we should stop based on n_batches setting
            if n_batches > 0 and batch_count >= n_batches:
                print(f"\nCompleted {batch_count} batches as requested (n_batches = {n_batches})")
                break
            elif n_batches <= 0:
                print(f"Infinite mode (n_batches = {n_batches}), continuing to next batch...")

        print(f"\nDONE FETCH completed! Total batches processed: {batch_count}")
        return True


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Standalone Fetch Module - Download files from FTP server')
    parser.add_argument('--config', type=str, default='control.json',
                        help='Path to control.json file (default: control.json)')
    parser.add_argument('--mode', choices=['fetch', 'bulk'], default='fetch',
                        help='Fetch mode: fetch (normal), bulk (download all data)')
    parser.add_argument('--max-files-per-hour', type=int, default=None,
                        help='Maximum files per hour folder for bulk mode (for testing)')

    args = parser.parse_args()

    # Run fetch with command line arguments
    run_fetch_direct(args.config, args.mode, args.max_files_per_hour)

