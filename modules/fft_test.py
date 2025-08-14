#!/usr/bin/env python3
"""
FFT Analysis System for Test Data

This script performs FFT analysis on simulated test data with the same logic as the main FFT system.
It includes automatic continuation from the latest processed file and supports multiple Current_(mA) channels.

Usage:
    python fft_test.py

Features:
- Automatic detection of latest processed file
- Continuation from where processing left off
- Support for multiple Current_(mA) channels (ai0-ai3)
- Segment-based processing with configurable file counts
- FFT analysis with frequency filtering
- Plot generation and trend fitting
"""

import json
import os
import re
from datetime import datetime, timedelta
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline

class FFTTest:
    def __init__(self, data_dir="test", n_files=90, n_batches=1):
        """
        Initialize FFT system for test data.
        
        Args:
            data_dir (str): Root directory containing test data (default: "test")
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
        
        self.output_dir = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.segment_dir = os.path.join(self.output_dir, "segment")
        os.makedirs(self.segment_dir, exist_ok=True)
        
        self.tracking_file = os.path.join(self.output_dir, "segment_tracking.txt")
        self.processed_segments = self._load_tracking()
        
        # Track latest raw CSV file processed
        self.latest_raw_csv_processed = self._load_raw_tracking()
    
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
        
    def _load_tracking(self):
        """Load tracking information for processed segments."""
        try:
            if os.path.exists(self.tracking_file):
                with open(self.tracking_file, 'r') as f:
                    segments = [line.strip() for line in f.readlines() if line.strip()]
                print(f"📋 Loaded {len(segments)} processed segments from tracking file")
                return segments
            else:
                print("📋 No tracking file found. Starting fresh.")
                return []
        except Exception as e:
            print(f"❌ Error loading tracking file: {e}")
            return []
    
    def _save_tracking(self, segment_name):
        """Save tracking information for processed segments."""
        try:
            with open(self.tracking_file, 'a') as f:
                f.write(f"{segment_name}\n")
            print(f"📝 Saved segment tracking: {segment_name}")
        except Exception as e:
            print(f"❌ Error saving segment tracking: {e}")
    
    def _load_raw_tracking(self):
        """Load tracking information for latest raw CSV file processed."""
        try:
            tracking_file = os.path.join(self.output_dir, "raw_csv_tracking.txt")
            if os.path.exists(tracking_file):
                with open(tracking_file, 'r') as f:
                    latest_file = f.read().strip()
                    if latest_file:
                        print(f"📋 Loaded latest processed file: {latest_file}")
                        return latest_file
            else:
                print("📋 No raw CSV tracking file found. Starting fresh.")
                return None
        except Exception as e:
            print(f"❌ Error loading raw CSV tracking: {e}")
            return None
    
    def _save_raw_tracking(self, latest_file):
        """Save tracking information for latest raw CSV file processed."""
        try:
            tracking_file = os.path.join(self.output_dir, "raw_csv_tracking.txt")
            with open(tracking_file, 'w') as f:
                f.write(f"{latest_file}\n")
            print(f"📝 Saved raw CSV tracking: {latest_file}")
        except Exception as e:
            print(f"❌ Error saving raw CSV tracking: {e}")
    
    def reset_tracking(self):
        """Reset all tracking to start from the beginning."""
        try:
            # Reset segment tracking
            if os.path.exists(self.tracking_file):
                os.remove(self.tracking_file)
                print("🔄 Segment tracking reset")
            
            # Reset raw CSV tracking
            tracking_file = os.path.join(self.output_dir, "raw_csv_tracking.txt")
            if os.path.exists(tracking_file):
                os.remove(tracking_file)
                print("🔄 Raw CSV tracking reset")
            
            self.processed_segments = []
            self.latest_raw_csv_processed = None
            print("✅ All tracking has been reset. Next run will process all available files.")
        except Exception as e:
            print(f"❌ Error resetting tracking: {e}")
    
    def get_tracking_status(self):
        """Get the current tracking status."""
        status = {
            'segment_tracking_file': self.tracking_file,
            'raw_csv_tracking_file': os.path.join(self.output_dir, "raw_csv_tracking.txt"),
            'processed_segments_count': len(self.processed_segments),
            'latest_raw_csv_processed': self.latest_raw_csv_processed,
            'data_directory': self.data_dir,
            'output_directory': self.output_dir,
            'segment_directory': self.segment_dir
        }
        return status
    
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
        
        # Estimate segments
        print(f"   Files per segment: {self.n_files}")
        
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
        """Extract timestamp from test data filename format."""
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
        """Extract timestamp from test data filename format and round to 15-minute interval."""
        filename = os.path.basename(filepath)
        # Format: daq_data_YYYYMMDD_HHMMSS.csv
        pattern = r'daq_data_(\d{8}_\d{6})\.csv'
        match = re.search(pattern, filename)
        if match:
            timestamp_str = match.group(1)
            timestamp = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S')
            # Round to 15-minute interval
            return self._round_timestamp_to_15min(timestamp)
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
        
        # Filter out segments that have already been processed
        unprocessed_segments = []
        for segment in new_segments:
            # Use timestamp from last merged file for segment name (new format)
            last_file_timestamp = self._extract_timestamp_from_filename(segment['files'][-1])
            segment_name = f"{last_file_timestamp.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
            if segment_name not in self.processed_segments:
                unprocessed_segments.append(segment)
            else:
                print(f"   ⏭️ Skipping already processed segment: {segment_name}")
        
        return unprocessed_segments
    
    def process_new_segments(self):
        """Process new segments from the test data."""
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
            
            # Mark as processed
            self._save_tracking(segment_name)
            self.processed_segments.append(segment_name)
            processed_segment_names.append(segment_name)
            
            # Track the latest raw CSV file processed in this segment
            if segment['files']:
                latest_file_in_segment = os.path.basename(segment['files'][-1])
                if latest_raw_file_processed is None or latest_file_in_segment > latest_raw_file_processed:
                    latest_raw_file_processed = latest_file_in_segment
            
            print(f"✅ Created segment: {segment_name}")
        
        # Update the raw CSV tracking
        if latest_raw_file_processed and latest_raw_file_processed != self.latest_raw_csv_processed:
            self._save_raw_tracking(latest_raw_file_processed)
            self.latest_raw_csv_processed = latest_raw_file_processed
            print(f"📝 Updated raw CSV tracking to: {latest_raw_file_processed}")
        
        return processed_segment_names
    
    def _merge_files_to_segment(self, files, output_filepath):
        """Merge multiple CSV files into a single segment file."""
        segment_data_list = []
        
        for file in files:
            try:
                # Read CSV file (test data format has header)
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
            concatenated_data.to_csv(output_filepath)
            print(f"   💾 Saved {len(concatenated_data)} rows to {os.path.basename(output_filepath)}")
        else:
            print(f"   ⚠️ No valid data found for segment")
    
    def fit_trend(self, y, smoothing_factor=None, outlier_sigma=1.5, return_cleaned=True, max_threshold=None):
        """Apply trend fitting to remove outliers and smooth data."""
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
        output_a="test_output_a.csv",
        output_f="test_output_f.csv",
        save_plots=True,
        reprocess_all=False,
    ):
        """
        Compute FFT analysis on segment files.

        Args:
            sampling_rate (int): Sampling rate in Hz (default: 100)
            freq_min (float): Minimum frequency to analyze (default: 0.5 Hz)
            freq_max (float): Maximum frequency to analyze (default: 1.0 Hz)
            output_a (str): Output CSV file path for amplitudes (default: "test_output_a.csv")
            output_f (str): Output CSV file path for frequencies (default: "test_output_f.csv")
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
            # Process only the latest (most recent) segment file
            files_to_process = [all_csv_files[-1]]  # Last file in sorted list is the latest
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
                # Only apply frequency filtering to Current_(mA) columns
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
                        plots_dir, f"test_freq_amp_{plot_filename}_{column}.png"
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
                    plt.title(f"Test FFT Analysis: {column} - {plot_filename}")
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
                    plt.close()
                    print(f"   📊 Saved plot: {plot_path}")

            print(f"✅ Processed {valid_column_count} valid columns from {filename}")

        # Convert results to DataFrame and save to CSV files
        if fft_results:
            # Create DataFrames for frequencies and amplitudes
            freq_data = {}
            amp_data = {}

            for filename, results in fft_results.items():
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
                    elif key.endswith("_amp"):
                        column_name = key.replace("_amp", "")
                        if column_name not in amp_data:
                            amp_data[column_name] = {}
                        amp_data[column_name][timestamp] = value

            # Create and save frequency DataFrame
            if freq_data:
                df_freq = pd.DataFrame(freq_data)
                df_freq.index.name = "Timestamp"
                # Format timestamp index to full datetime format
                df_freq.index = df_freq.index.strftime('%Y-%m-%d %H:%M:%S')
                df_freq.to_csv(output_f)
                print(f"✅ Saved frequency data to {output_f}")

            # Create and save amplitude DataFrame
            if amp_data:
                df_amp = pd.DataFrame(amp_data)
                df_amp.index.name = "Timestamp"
                # Format timestamp index to full datetime format
                df_amp.index = df_amp.index.strftime('%Y-%m-%d %H:%M:%S')
                df_amp.to_csv(output_a)
                print(f"✅ Saved amplitude data to {output_a}")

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
                if len(df_freq[column].dropna()) > 10:  # Need enough data points
                    cleaned_data = self.fit_trend(df_freq[column].dropna())
                    df_freq_fitted.loc[df_freq[column].dropna().index, column] = cleaned_data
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
                if len(df_amp[column].dropna()) > 10:  # Need enough data points
                    cleaned_data = self.fit_trend(df_amp[column].dropna())
                    df_amp_fitted.loc[df_amp[column].dropna().index, column] = cleaned_data
                    print(f"   ✅ Applied trend fitting to {column}")
                else:
                    print(f"   ⚠️ Insufficient data for trend fitting in {column}")
            
            # Save fitted amplitude data
            fitted_amp_file = output_a.replace('.csv', '_fitted.csv')
            df_amp_fitted.to_csv(fitted_amp_file)
            print(f"💾 Saved fitted amplitude data to {fitted_amp_file}")
        
        return df_freq_fitted, df_amp_fitted


# --- MAIN ENTRY POINT ---
if __name__ == "__main__":
    # Configuration for test FFT analysis
    test_config = {
        "data_dir": "test",
        "n_files": 90,  # Number of files per segment (15 minutes with 10-second files)
        "n_batches": 1,  # Number of batches to process per run
        "sampling_rate": 100,  # Hz
        "freq_min": 0.5,  # Hz
        "freq_max": 1.0,  # Hz
        "save_plots": True,
        "reprocess_all": False
    }
    
    print("🚀 Test FFT Analysis System")
    print("=" * 50)
    
    # Initialize FFT system for test data
    fft_test = FFTTest(
        data_dir=test_config["data_dir"],
        n_files=test_config["n_files"],
        n_batches=test_config["n_batches"]
    )
    
    # Show tracking status
    print("=== Tracking Status ===")
    status = fft_test.get_tracking_status()
    print(f"Data directory: {status['data_directory']}")
    print(f"Output directory: {status['output_directory']}")
    print(f"Segment directory: {status['segment_directory']}")
    print(f"Segment tracking file: {status['segment_tracking_file']}")
    print(f"Raw CSV tracking file: {status['raw_csv_tracking_file']}")
    print(f"Processed segments count: {status['processed_segments_count']}")
    print(f"Latest raw CSV processed: {status['latest_raw_csv_processed']}")
    print()
    
    # Show preview of what will be processed
    print("=== Processing Preview ===")
    fft_test.preview_processing()
    
    # Process new segments
    print("=== Processing New Segments ===")
    processed_segments = fft_test.process_new_segments()
    
    if not processed_segments:
        print("No new segments to process. Exiting.")
        exit(0)
    
    # Compute FFT analysis
    print("\n=== Computing FFT Analysis ===")
    output_a = "test_output_a.csv"
    output_f = "test_output_f.csv"
    
    df_raw = fft_test.compute_fft(
        sampling_rate=test_config["sampling_rate"],
        freq_min=test_config["freq_min"],
        freq_max=test_config["freq_max"],
        output_a=output_a,
        output_f=output_f,
        save_plots=test_config["save_plots"],
        reprocess_all=test_config["reprocess_all"],
    )
    
    # Apply timestamp trend fitting to the generated output files
    if df_raw is not None and (os.path.exists(output_a) or os.path.exists(output_f)):
        print(f"\n=== Applying timestamp trend fitting ===")
        df_freq_fitted, df_amp_fitted = fft_test.apply_timestamp_trend_fitting(output_a, output_f)
    
    print("\n=== Test FFT Processing Complete ===")
    print(f"📁 Output files:")
    print(f"   - Amplitude data: {output_a}")
    print(f"   - Frequency data: {output_f}")
    print(f"   - Fitted amplitude data: {output_a.replace('.csv', '_fitted.csv')}")
    print(f"   - Fitted frequency data: {output_f.replace('.csv', '_fitted.csv')}")
    print(f"📊 Plots saved to: {os.path.join(fft_test.output_dir, 'plots')}")
