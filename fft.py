import argparse
import json
import os
import re
import time
import concurrent.futures
import multiprocessing
from datetime import datetime, timedelta

from scipy.signal import welch, find_peaks, detrend, butter, filtfilt, peak_widths
from scipy.stats import linregress

try:
    import matplotlib
    matplotlib.use('Agg') # Set non-interactive backend for parallel processing
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("WARNING: matplotlib not available - plotting disabled")
try:
    import numpy as np
    import pandas as pd
    import pytz
    NUMPY_PANDAS_AVAILABLE = True
except ImportError as e:
    NUMPY_PANDAS_AVAILABLE = False
    print(f"WARNING: Required libraries not available: {e}")
    print("Please install numpy, pandas, and pytz to run this script")
    exit(1)

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False
    print("WARNING: paho-mqtt not available - MQTT publishing disabled")


class Process:
    def __init__(self, in_dir, file_batches=1, n_files=90):
        self.in_dir = in_dir
        self.file_batches = (
            file_batches  # Number of batches of 30 files to fetch (None for infinite)
        )
        self.n_files = n_files
        # Minimum threshold to consider data stream is still active
        # If fewer than this many files are available, consider the data stream stopped
        self.min_files_threshold = max(10, int(self.n_files * 0.1))  # At least 5 files or 10% of n_files


        os.makedirs(os.path.join(in_dir, "raw"), exist_ok=True)
        self.filter_filenames = []
        # Track last successfully downloaded filename in this run
        self.last_downloaded_filename = None

        # Hard-coded parameters
        self.min_freq = 0.1                 # Ignore very low freq
        self.welch_nperseg = 2000           # Smaller -> smoother PSD
        self.welch_overlap = 0.75           # High overlap for smoothing
        self.snr_band_hz = 1.5              # Hz half band for noise estimation
        self.smooth_psd_window = 1          # Moving-average smoothing over PSD
        self.detrend_threshold = 0.1 # trend detection threshold
        self.fc = 0.2                # high-pass cutoff frequency (Hz)
        self.rolling_window = 1000  # 10-second median window

    def butter_highpass(self, sig, fc, fs, order=3):
        """Apply Butterworth high-pass filter."""
        nyq = 0.5 * fs
        b, a = butter(order, fc / nyq, btype="high")
        return filtfilt(b, a, sig)

    def detect_trend_strength(self, sig):
        """Estimate linear trend strength based on slope magnitude."""
        x = np.arange(len(sig))
        slope, intercept, r, p, se = linregress(x, sig)
        return abs(slope * len(sig)) / (np.max(sig) - np.min(sig) + 1e-9)

    def rolling_median_detrend(self, sig, window):
        """Remove slow drift using rolling median."""
        trend = pd.Series(sig).rolling(window=window, center=True, min_periods=1).median()
        return sig - trend, trend

    def fast_robust_detrend_fixed(self, data, cutoff_freq=0.01, sampling_rate=100.0):
        """
        Sử dụng bộ lọc Butterworth HPF bậc 2 với kỹ thuật Padding phản chiếu
        để xử lý triệt để hiện tượng vểnh đuôi dữ liệu.
        """
        import pandas as pd
        import scipy.signal as signal
        
        y = np.asarray(data)
        # Xử lý giá trị trống (NaN) bằng nội suy
        y = pd.Series(y).ffill().bfill().values

        # Kỹ thuật Padding (Đệm biên): Phản chiếu dữ liệu ở hai đầu (Reflect)
        # Giúp bộ lọc ổn định ngay từ điểm đầu và không bị vẹo ở điểm cuối
        pad_len = min(len(y) // 4, int(sampling_rate * 20))
        y_padded = np.pad(y, (pad_len, pad_len), mode='reflect')

        # Thiết kế bộ lọc SOS (Second-Order Sections) - Bậc 2 bám đuôi tốt hơn bậc 1
        sos = signal.butter(2, cutoff_freq, 'hp', fs=sampling_rate, output='sos')

        # Lọc 2 chiều (Zero-phase) trên dữ liệu đã đệm
        corrected_padded = signal.sosfiltfilt(sos, y_padded)

        # Cắt bỏ phần đệm, lấy lại độ dài gốc
        return corrected_padded[pad_len:-pad_len]

    def is_drift_significant(self, data, threshold=0.03):
        """
        So sánh sự chênh lệch mức nền giữa đầu và cuối dữ liệu.
        Nếu vượt quá ngưỡng (threshold) so với biên độ thì xác định là bị Drift.
        """
        chunk_size = min(len(data) // 10, 1000)
        head_mean = np.mean(data[:chunk_size])
        tail_mean = np.mean(data[-chunk_size:])

        total_diff = abs(head_mean - tail_mean)
        amplitude = np.max(data) - np.min(data)

        if amplitude == 0: return False
        return (total_diff / amplitude) > threshold

    def smooth_psd(self, Pxx, window=5):
        if window <= 1:
            return Pxx
        kernel = np.ones(window) / window
        return np.convolve(Pxx, kernel, mode="same")

    def compute_snr(self, f, Pxx, idx, band_hz=0.5):
        f0 = f[idx]
        mask = (f >= f0 - band_hz) & (f <= f0 + band_hz)
        if np.sum(mask) < 5:
            return np.nan
        noise_floor = np.median(Pxx[mask])
        if noise_floor <= 0:
            return np.nan
        return 10 * np.log10(Pxx[idx] / noise_floor)
    
    def calculate_peak_prominence_db(self, Pxx, peak_idx):
        """
        Tính prominence thực sự của peak (so với hai bên peak) và chuyển sang dB.
        
        Args:
            Pxx: Mảng PSD values
            peak_idx: Index của peak trong Pxx
            
        Returns:
            float: Prominence trong dB, hoặc None nếu không tính được
        """
        if peak_idx < 0 or peak_idx >= len(Pxx):
            return None
        
        peak_height = Pxx[peak_idx]
        
        # Tìm minimum ở bên trái peak
        left_min = np.min(Pxx[:peak_idx]) if peak_idx > 0 else peak_height
        
        # Tìm minimum ở bên phải peak
        right_min = np.min(Pxx[peak_idx+1:]) if peak_idx < len(Pxx) - 1 else peak_height
        
        # Prominence là độ cao của peak so với minimum của hai bên
        base_level = max(left_min, right_min)
        
        if base_level <= 0:
            return None
        
        prominence_linear = peak_height / base_level
        prominence_db = 10 * np.log10(prominence_linear)
        
        return prominence_db
    
    def calculate_fwhm(self, Pxx, peak_idx, freqs):
        """
        Tính Full Width at Half Maximum (FWHM) của peak.
        Sử dụng scipy.signal.peak_widths nếu có thể, nếu không thì tự tính.
        
        Args:
            Pxx: Mảng PSD values
            peak_idx: Index của peak trong Pxx
            freqs: Mảng frequency values
            
        Returns:
            float: FWHM trong Hz, hoặc None nếu không tính được
        """
        if peak_idx < 0 or peak_idx >= len(Pxx):
            return None
        
        try:
            # Thử sử dụng scipy.signal.peak_widths (chính xác hơn)
            widths, width_heights, left_ips, right_ips = peak_widths(
                Pxx, [peak_idx], rel_height=0.5
            )
            
            if len(widths) > 0 and widths[0] > 0:
                # Chuyển đổi từ bins sang Hz
                if len(freqs) > 1:
                    freq_resolution = freqs[1] - freqs[0]
                    fwhm_hz = widths[0] * freq_resolution
                    return fwhm_hz
        except Exception:
            pass
        
        # Fallback: Tính thủ công
        peak_height = Pxx[peak_idx]
        half_max = peak_height / 2.0
        
        # Tìm điểm half-max ở bên trái
        left_idx = peak_idx
        while left_idx > 0 and Pxx[left_idx] > half_max:
            left_idx -= 1
        
        # Tìm điểm half-max ở bên phải
        right_idx = peak_idx
        while right_idx < len(Pxx) - 1 and Pxx[right_idx] > half_max:
            right_idx += 1
        
        if left_idx >= right_idx or left_idx < 0 or right_idx >= len(freqs):
            return None
        
        # Interpolate để tìm chính xác vị trí half-max
        left_freq = freqs[left_idx]
        right_freq = freqs[right_idx]
        
        # Interpolate left side nếu cần
        if left_idx < peak_idx and left_idx + 1 < len(Pxx):
            if Pxx[left_idx] < half_max < Pxx[left_idx + 1]:
                frac = (half_max - Pxx[left_idx]) / (Pxx[left_idx + 1] - Pxx[left_idx] + 1e-10)
                left_freq = freqs[left_idx] + frac * (freqs[left_idx + 1] - freqs[left_idx])
        
        # Interpolate right side nếu cần
        if right_idx > peak_idx and right_idx > 0:
            if Pxx[right_idx] < half_max < Pxx[right_idx - 1]:
                frac = (half_max - Pxx[right_idx]) / (Pxx[right_idx - 1] - Pxx[right_idx] + 1e-10)
                right_freq = freqs[right_idx] - frac * (freqs[right_idx] - freqs[right_idx - 1])
        
        fwhm = right_freq - left_freq
        return fwhm if fwhm > 0 else None
    
    def calculate_vsi_corrected(self, sig_clean, sampling_rate, vsi_min_freq=0.1):
        """
        Tính VSI đúng cách: không tích phân dưới vsi_min_freq (mặc định 0.1 Hz)
        
        Args:
            sig_clean: Signal đã được filter (ACC)
            sampling_rate: Tần số lấy mẫu
            vsi_min_freq: Tần số cắt thấp cho tích phân VSI (mặc định: 0.1 Hz)
            
        Returns:
            float: VSI RMS (mm/s)
        """
        n = len(sig_clean)
        freqs_fft = np.fft.rfftfreq(n, d=1/sampling_rate)
        fft_vals = np.fft.rfft(sig_clean)
        
        # Tích phân trong frequency domain: VEL = ACC / (2j*pi*f)
        with np.errstate(divide='ignore', invalid='ignore'):
            vel_fft = fft_vals / (2j * np.pi * freqs_fft)
        
        # Loại bỏ DC và frequencies dưới vsi_min_freq
        vel_fft[0] = 0  # DC
        mask = freqs_fft >= vsi_min_freq
        vel_fft[~mask] = 0
        
        # Chuyển về time domain
        vel_sig = np.fft.irfft(vel_fft, n=n) * 1000  # Convert to mm/s
        vsi_rms = np.sqrt(np.mean(vel_sig**2))
        
        return vsi_rms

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

        print(f"⚠️ Could not extract timestamp from filename: {filename}")
        return datetime.min

    def get_timestamp_column_name(self, control=None):
        """
        Get the timestamp column name from control configuration.

        Args:
            control: Control configuration dictionary

        Returns:
            str: Timestamp column name
        """
        if control and "timestamp_column" in control:
            return control["timestamp_column"]
        return "timestamp"  # Default


    def round_timestamp_to_15min_boundary(self, timestamp):
        """
        Round a timestamp to the nearest 15-minute boundary (00, 15, 30, 45).

        Args:
            timestamp: datetime object to round

        Returns:
            datetime: Rounded timestamp to 15-minute boundary
        """
        # Get the minute component
        minute = timestamp.minute
        
        # Round down to the nearest 15-minute boundary
        rounded_minute = (minute // 15) * 15
        
        # Create new timestamp with rounded minute
        rounded_timestamp = timestamp.replace(minute=rounded_minute, second=0, microsecond=0)
        
        return rounded_timestamp

    def round_timestamp_to_next_15min_boundary(self, timestamp):
        """
        Round a timestamp to the next 15-minute boundary (00, 15, 30, 45).
        If already on a boundary, keep it as is.

        Args:
            timestamp: datetime object to round

        Returns:
            datetime: Rounded timestamp to next 15-minute boundary
        """
        # Get the minute component
        minute = timestamp.minute
        
        # Check if already on a 15-minute boundary
        if minute % 15 == 0:
            # Already on a boundary, just clean up seconds and microseconds
            return timestamp.replace(second=0, microsecond=0)
        
        # Round up to the next 15-minute boundary
        rounded_minute = ((minute // 15) + 1) * 15
        
        # Handle hour rollover
        if rounded_minute >= 60:
            rounded_minute = 0
            timestamp = timestamp + timedelta(hours=1)
        
        # Create new timestamp with rounded minute
        rounded_timestamp = timestamp.replace(minute=rounded_minute, second=0, microsecond=0)
        
        return rounded_timestamp

    def get_column_freq_range(self, column_name, mode_cfg):
        """
        Determine the frequency range for a given column based on mode configuration.
        Uses pattern matching where column names containing specific strings use corresponding ranges.

        Args:
            column_name: Name of the column
            mode_cfg: Mode configuration dictionary with pattern keys

        Returns:
            tuple: (min_freq, max_freq) in Hz
        """
        # Default frequency range (broad spectrum)
        default_min = 0.1
        default_max = 50.0

        if not mode_cfg:
            return (default_min, default_max)

        # Check for pattern matches in column name
        for pattern, freq_range in mode_cfg.items():
            if pattern in column_name:
                if isinstance(freq_range, list) and len(freq_range) == 2:
                    return (freq_range[0], freq_range[1])
                elif isinstance(freq_range, dict):
                    # Handle old format if present
                    min_freq = freq_range.get("min", default_min)
                    max_freq = freq_range.get("max", default_max)
                    return (min_freq, max_freq)

        # Fall back to default range if no pattern matches
        return (default_min, default_max)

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
                column_analysis['compatibility_issues'].append(f"Failed to read {os.path.basename(file_path)}: {e}")

        # Analyze compatibility
        if column_analysis['column_sets']:
            unique_column_sets = []
            for col_set in column_analysis['column_sets']:
                if col_set not in unique_column_sets:
                    unique_column_sets.append(col_set)

            column_analysis['unique_structures'] = len(unique_column_sets)
            column_analysis['is_uniform'] = len(unique_column_sets) == 1

        return column_analysis

    def file_check_interval_based_with_tracking(self):
        """
        Check files using 15-minute interval-based logic with process tracking.
        This finds the next unprocessed 15-minute interval boundary.
        Each processing interval is independent - even if previous intervals had incomplete data.
        """
        # Read process tracking file to determine last processed timestamp
        tracking_file = os.path.join(self.in_dir, "process_tracking.txt")
        last_processed_timestamp = None

        if os.path.exists(tracking_file):
            with open(tracking_file, "r") as f:
                last_processed_str = f.readline().strip()
                if last_processed_str:
                    try:
                        # Try to parse as timestamp string
                        last_processed_timestamp = datetime.strptime(last_processed_str, '%Y-%m-%d %H:%M:%S')
                        print(f"📅 Last processed timestamp from tracking: {last_processed_timestamp}")
                    except ValueError:
                        # If not a timestamp, try to extract from filename
                        last_processed_timestamp = self.extract_timestamp_for_sorting(last_processed_str)
                        print(f"📅 Last processed timestamp from tracking (filename): {last_processed_timestamp}")
                else:
                    print(f"📝 Process tracking file exists but is empty")

        # Store the last processed timestamp for gap detection
        self.last_processed_timestamp = last_processed_timestamp
        
        # Find files for the next 15-minute interval after the last processed timestamp
        self.filter_filenames, self.current_interval_timestamp = self.find_next_15min_interval_files(last_processed_timestamp)
        print(f"🔧 Set current_interval_timestamp to: {self.current_interval_timestamp}")

        if self.filter_filenames:
            print(f"📋 Selected {len(self.filter_filenames)} files for next 15-minute interval")
            # Don't update tracking here - wait until after processing is complete
        else:
            print(f"ℹ️ No new 15-minute intervals found")
            self.current_interval_timestamp = None

    def find_next_15min_interval_files(self, last_processed_timestamp=None):
        """
        Find files for the next 15-minute interval after the last processed timestamp.
        Each processing interval is independent - works with hierarchical folder structure.
        Data structure: raw/YYYY/MM/DD/HH/csv files

        Args:
            last_processed_timestamp: Last processed timestamp (datetime object)

        Returns:
            tuple: (list of files for the next 15-minute interval, interval_timestamp)
        """
        raw_dir = os.path.join(self.in_dir, "raw")
        if not os.path.exists(raw_dir):
            print(f"⚠️ Raw directory not found: {raw_dir}")
            return [], None

        # Find all hour folders in the raw directory
        hour_folders = []
        for root, dirs, files in os.walk(raw_dir):
            # Check if this is an hour folder (YYYY/MM/DD/HH format)
            rel_path = os.path.relpath(root, raw_dir)
            path_parts = rel_path.split(os.sep)

            if len(path_parts) == 4:  # YYYY/MM/DD/HH
                try:
                    year, month, day, hour = map(int, path_parts)
                    folder_timestamp = datetime(year, month, day, hour)
                    hour_folders.append((folder_timestamp, root))
                except (ValueError, TypeError):
                    continue

        if not hour_folders:
            print(f"⚠️ No hour folders found in raw directory")
            return [], None

        # Sort hour folders by timestamp
        hour_folders.sort(key=lambda x: x[0])

        # Strategy: Find the next available data to process
        next_interval_timestamp = None
        next_hour_folder = None

        if last_processed_timestamp:
            print(f"🔍 Last processed: {last_processed_timestamp}")

            # The last_processed_timestamp represents the start of the next interval to process
            # So we should look for files in the interval starting from that timestamp
            next_interval_timestamp = last_processed_timestamp
            print(f"🎯 Looking for files in interval starting at: {next_interval_timestamp}")

            # First, check if there's more data in the same hour as the last processed timestamp
            last_processed_hour = last_processed_timestamp.replace(minute=0, second=0, microsecond=0)
            
            # Look for the hour folder containing the last processed timestamp
            current_hour_folder = None
            for folder_timestamp, folder_path in hour_folders:
                if folder_timestamp == last_processed_hour:
                    current_hour_folder = (folder_timestamp, folder_path)
                    break

            # Check if there are more 15-minute intervals in the current hour
            if current_hour_folder:
                folder_timestamp, folder_path = current_hour_folder
                if os.path.exists(folder_path):
                    csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
                    if csv_files:
                        # Check if there are files within the next 15-minute interval
                        interval_end = next_interval_timestamp + timedelta(minutes=15)
                        files_in_next_interval = []
                        for file in csv_files:
                            file_timestamp = self.extract_timestamp_for_sorting(file)
                            # Check if file falls within the next 15-minute interval
                            if next_interval_timestamp <= file_timestamp < interval_end:
                                files_in_next_interval.append(file)
                        
                        if files_in_next_interval:
                            print(f"📂 Found {len(files_in_next_interval)} files in next 15-minute interval ({next_interval_timestamp} to {interval_end})")
                            next_hour_folder = current_hour_folder
                            print(f"⏭️ Processing next 15-minute interval in current hour: {next_interval_timestamp}")
                        else:
                            print(f"ℹ️ No files found in next 15-minute interval ({next_interval_timestamp} to {interval_end})")
                            # Check if there are any files after the next interval in this hour
                            files_after_next_interval = []
                            for file in csv_files:
                                file_timestamp = self.extract_timestamp_for_sorting(file)
                                if file_timestamp >= interval_end:
                                    files_after_next_interval.append(file)
                            
                            if files_after_next_interval:
                                print(f"📂 Found {len(files_after_next_interval)} files after next interval in current hour")
                                next_hour_folder = current_hour_folder
                                print(f"⏭️ Processing next 15-minute interval in current hour: {next_interval_timestamp}")
                            else:
                                print(f"ℹ️ No more files in current hour after {next_interval_timestamp}")
                                current_hour_folder = None

            # If no more data in current hour, look for the next available hour
            if not next_hour_folder:
                print(f"🔍 No more data in current hour, looking for next available hour...")
                gap_hours = []
                
                for folder_timestamp, folder_path in hour_folders:
                    if folder_timestamp > last_processed_hour:
                        # Check if this folder actually has CSV files
                        if os.path.exists(folder_path):
                            csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
                            if csv_files:
                                gap_hours.append((folder_timestamp, folder_path, len(csv_files)))
                
                if gap_hours:
                    # Find the next available hour with data
                    next_folder_timestamp, next_folder_path, file_count = gap_hours[0]
                    next_hour_folder = (next_folder_timestamp, next_folder_path)
                    
                    # Calculate the gap size
                    gap_size = next_folder_timestamp - last_processed_hour
                    gap_hours_count = gap_size.total_seconds() / 3600  # Convert to hours
                    
                    print(f"📊 Data gap detected: {gap_hours_count:.1f} hours missing")
                    print(f"⏭️ Found next available hour: {next_folder_timestamp} ({file_count} files)")
                    
                    # Determine the appropriate starting interval based on available data
                    # Check if there are files that match our expected next interval
                    expected_next_interval = last_processed_timestamp + timedelta(minutes=15)
                    files_in_expected_interval = []
                    
                    for file in csv_files:
                        try:
                            file_timestamp = self.extract_timestamp_for_sorting(file)
                            interval_end = expected_next_interval + timedelta(minutes=15)
                            if expected_next_interval <= file_timestamp < interval_end:
                                files_in_expected_interval.append(file)
                        except:
                            continue
                    
                    if files_in_expected_interval:
                        # Found data in the expected next interval - use it
                        next_interval_timestamp = expected_next_interval
                        print(f"✅ Found data in expected next interval: {next_interval_timestamp}")
                    else:
                        # No data in expected interval - start from the beginning of the next available hour
                        next_interval_timestamp = next_folder_timestamp.replace(minute=0, second=0, microsecond=0)
                        print(f"⚠️ No data in expected interval, starting from hour beginning: {next_interval_timestamp}")
                else:
                    print(f"ℹ️ No more hour folders with data found")
                    return [], None

            # If no newer data found, we've processed everything
            if not next_hour_folder:
                print(f"ℹ️ No newer data found - all data has been processed")
                return [], None
        else:
            # No tracking file, find the first available interval with data
            print(f"📝 No tracking file found, looking for first available interval")
            if hour_folders:
                # Find the first hour folder with data
                for folder_timestamp, folder_path in hour_folders:
                    if os.path.exists(folder_path):
                        csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
                        if csv_files:
                            # Get the earliest file timestamp and determine which 15-minute interval it falls into
                            earliest_file_timestamp = self.extract_timestamp_for_sorting(csv_files[0])
                            minutes_since_hour_start = earliest_file_timestamp.minute
                            interval_start_minute = (minutes_since_hour_start // 15) * 15
                            next_interval_timestamp = earliest_file_timestamp.replace(minute=interval_start_minute, second=0, microsecond=0)
                            next_hour_folder = (folder_timestamp, folder_path)
                            print(f"🎯 Starting with first available interval: {next_interval_timestamp}")
                            break
                else:
                    print(f"ℹ️ No data folders found")
                    return [], None
            else:
                print(f"ℹ️ No data folders found")
                return [], None

        folder_timestamp, folder_path = next_hour_folder
        # Get all CSV files in this hour folder
        all_hour_files = []
        if os.path.exists(folder_path):
            for file in os.listdir(folder_path):
                if file.endswith('.csv'):
                    full_path = os.path.join(folder_path, file)
                    all_hour_files.append(full_path)

        print(f"📂 Found {len(all_hour_files)} CSV files in {folder_path}")

        if not all_hour_files:
            # No files in the current hour folder - this could indicate a data gap
            # Instead of getting stuck, jump to the next available hour folder with data
            print(f"ℹ️ No files found in hour folder for {next_interval_timestamp}, checking for data gaps...")

            # Find the next hour folder that has data
            next_available_hour = None
            current_hour_start = folder_timestamp  # The hour we were originally looking for
            for folder_timestamp, folder_path in hour_folders:
                if folder_timestamp > current_hour_start:  # Look for folders after current hour
                    # Check if this folder has any CSV files
                    if os.path.exists(folder_path):
                        csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
                        if csv_files:
                            next_available_hour = (folder_timestamp, folder_path)
                            break

            if next_available_hour:
                next_folder_timestamp, next_folder_path = next_available_hour
                print(f"⏭️ Jumping over data gap to next available hour: {next_folder_timestamp}")

                # Start processing from the next consecutive interval, not the hour beginning
                # The last_processed_timestamp represents the start of the next interval to process
                if last_processed_timestamp:
                    next_interval_timestamp = last_processed_timestamp
                    # Round to 15-minute boundary to ensure we're on a proper interval
                    next_interval_timestamp = self.round_timestamp_to_15min_boundary(next_interval_timestamp)
                else:
                    # No previous timestamp, start from hour beginning
                    next_interval_timestamp = next_folder_timestamp.replace(minute=0, second=0, microsecond=0)

                # Don't update tracking here - wait until after processing is complete

                # Get files from this hour folder
                all_hour_files = []
                for file in os.listdir(next_folder_path):
                    if file.endswith('.csv'):
                        full_path = os.path.join(next_folder_path, file)
                        all_hour_files.append(full_path)

                if all_hour_files:
                    # Sort files by timestamp
                    all_hour_files.sort(key=lambda x: self.extract_timestamp_for_sorting(os.path.basename(x)))

                    # Try to find files in the calculated next interval
                    interval_files = []
                    interval_end = next_interval_timestamp + timedelta(minutes=15)

                    print(f"🔍 Looking for files in interval: {next_interval_timestamp} to {interval_end}")

                    for file_path in all_hour_files:
                        file_timestamp = self.extract_timestamp_for_sorting(os.path.basename(file_path))
                        if next_interval_timestamp <= file_timestamp < interval_end:
                            interval_files.append(file_path)

                    # If no files found in the calculated interval, find the first available interval
                    if not interval_files:
                        print(f"⚠️ No files found in calculated interval, looking for first available interval...")
                        
                        # Get the earliest file timestamp and round to 15-minute boundary
                        earliest_file_timestamp = self.extract_timestamp_for_sorting(os.path.basename(all_hour_files[0]))
                        minutes_since_hour_start = earliest_file_timestamp.minute
                        interval_start_minute = (minutes_since_hour_start // 15) * 15
                        adjusted_interval_start = earliest_file_timestamp.replace(minute=interval_start_minute, second=0, microsecond=0)
                        
                        print(f"🔄 Adjusting to first available interval: {adjusted_interval_start}")
                        print(f"⚠️ WARNING: Data gap detected! Processing files from {adjusted_interval_start} instead of {next_interval_timestamp}")
                        
                        # Update the interval to match the actual data being processed
                        next_interval_timestamp = adjusted_interval_start
                        interval_end = next_interval_timestamp + timedelta(minutes=15)
                        print(f"🔧 Updated interval timestamp to match actual data: {next_interval_timestamp}")
                        
                        # Find files in the adjusted interval
                        for file_path in all_hour_files:
                            file_timestamp = self.extract_timestamp_for_sorting(os.path.basename(file_path))
                            if next_interval_timestamp <= file_timestamp < interval_end:
                                interval_files.append(file_path)

                    print(f"📋 Found {len(interval_files)} files for interval {next_interval_timestamp} to {interval_end}")
                    return interval_files, next_interval_timestamp
                else:
                    # Should not happen since we checked for files above
                    return [], next_interval_timestamp
            else:
                # No more hour folders with data
                print(f"ℹ️ No more data available after {next_interval_timestamp}")
                # Don't update tracking here - this is just a search, not actual processing
                return [], None

        # Sort all files by timestamp within the hour
        all_hour_files.sort(key=lambda x: self.extract_timestamp_for_sorting(os.path.basename(x)))

        # Only adjust interval start if we don't already have a calculated next interval
        # This prevents overriding the carefully calculated next 15-minute interval
        if next_interval_timestamp is None:
            # When jumping to new data after a gap, adjust the interval start based on actual file timestamps
            # Don't assume the hour starts at :00 - use the earliest file's timestamp rounded to 15-min boundary
            try:
                earliest_file_timestamp = self.extract_timestamp_for_sorting(os.path.basename(all_hour_files[0]))
                # Round down to the nearest 15-minute boundary
                minutes_since_hour_start = earliest_file_timestamp.minute
                interval_start_minute = (minutes_since_hour_start // 15) * 15
                actual_interval_start = earliest_file_timestamp.replace(minute=interval_start_minute, second=0, microsecond=0)

                print(f"🎯 Earliest file in hour: {earliest_file_timestamp}")
                print(f"📅 Adjusted interval start: {actual_interval_start}")

                next_interval_timestamp = actual_interval_start
            except Exception as e:
                print(f"⚠️ Could not determine earliest timestamp, using current interval: {e}")
        else:
            print(f"📅 Using calculated next interval: {next_interval_timestamp}")

        # Find files that fall within the current 15-minute interval
        interval_files = []
        interval_end = next_interval_timestamp + timedelta(minutes=15)

        print(f"📅 Processing 15-minute interval: {next_interval_timestamp} to {interval_end}")

        # Debug: Show first few file timestamps to understand the data
        print(f"🔍 Debug: Checking file timestamps in interval...")
        print(f"   🎯 Looking for files between: {next_interval_timestamp} and {interval_end}")
        debug_count = 0
        for file_path in all_hour_files[:5]:  # Check first 5 files
            filename = os.path.basename(file_path)
            try:
                file_timestamp = self.extract_timestamp_for_sorting(filename)
                in_interval = next_interval_timestamp <= file_timestamp < interval_end
                print(f"   📄 {filename}: {file_timestamp} (in interval: {in_interval})")
                debug_count += 1
            except Exception as e:
                print(f"   ⚠️ Could not parse timestamp for {filename}: {e}")
        
        # Also show the range of timestamps in the hour folder
        if all_hour_files:
            timestamps = []
            for file_path in all_hour_files:
                filename = os.path.basename(file_path)
                try:
                    file_timestamp = self.extract_timestamp_for_sorting(filename)
                    timestamps.append(file_timestamp)
                except:
                    continue
            
            if timestamps:
                timestamps.sort()
                print(f"   📊 Hour folder timestamp range: {timestamps[0]} to {timestamps[-1]}")
                print(f"   📊 Total files in hour: {len(all_hour_files)}")
                print(f"   📊 Files with valid timestamps: {len(timestamps)}")

        for file_path in all_hour_files:
            filename = os.path.basename(file_path)
            try:
                file_timestamp = self.extract_timestamp_for_sorting(filename)
                if next_interval_timestamp <= file_timestamp < interval_end:
                    interval_files.append(file_path)
            except Exception as e:
                print(f"   ⚠️ Could not parse timestamp for {filename}: {e}")

        print(f"📋 Selected {len(interval_files)} files for processing")
        
        # If no files found in the calculated interval, try to find the first available interval in this hour
        if len(interval_files) == 0 and all_hour_files:
            print(f"⚠️ No files found in calculated interval, analyzing data gaps...")
            
            # Get all valid timestamps in the hour
            valid_timestamps = []
            for file_path in all_hour_files:
                filename = os.path.basename(file_path)
                try:
                    file_timestamp = self.extract_timestamp_for_sorting(filename)
                    valid_timestamps.append((file_timestamp, file_path))
                except:
                    continue
            
            if valid_timestamps:
                # Sort by timestamp
                valid_timestamps.sort(key=lambda x: x[0])
                earliest_timestamp = valid_timestamps[0][0]
                latest_timestamp = valid_timestamps[-1][0]
                
                print(f"📊 Hour data range: {earliest_timestamp} to {latest_timestamp}")
                
                # Check if there's a gap between expected and actual data
                expected_next = last_processed_timestamp + timedelta(minutes=15) if last_processed_timestamp else None
                if expected_next and earliest_timestamp > expected_next:
                    gap_duration = earliest_timestamp - expected_next
                    gap_minutes = gap_duration.total_seconds() / 60
                    print(f"📊 Data gap: {gap_minutes:.1f} minutes between expected ({expected_next}) and actual ({earliest_timestamp})")
                
                # Round down to the nearest 15-minute boundary
                minutes_since_hour_start = earliest_timestamp.minute
                interval_start_minute = (minutes_since_hour_start // 15) * 15
                adjusted_interval_start = earliest_timestamp.replace(minute=interval_start_minute, second=0, microsecond=0)
                
                print(f"🔄 Adjusting interval to first available data: {adjusted_interval_start}")
                
                # Update the interval
                next_interval_timestamp = adjusted_interval_start
                interval_end = next_interval_timestamp + timedelta(minutes=15)
                
                # Find files in the adjusted interval
                interval_files = []
                for file_timestamp, file_path in valid_timestamps:
                    if next_interval_timestamp <= file_timestamp < interval_end:
                        interval_files.append(file_path)
                
                print(f"📅 Adjusted interval: {next_interval_timestamp} to {interval_end}")
                print(f"📋 Selected {len(interval_files)} files for adjusted interval")
                
                # If still no files, try the next 15-minute interval
                if len(interval_files) == 0:
                    print(f"⚠️ Still no files in adjusted interval, trying next 15-minute interval...")
                    next_interval_timestamp = adjusted_interval_start + timedelta(minutes=15)
                    interval_end = next_interval_timestamp + timedelta(minutes=15)
                    
                    for file_timestamp, file_path in valid_timestamps:
                        if next_interval_timestamp <= file_timestamp < interval_end:
                            interval_files.append(file_path)
                    
                    print(f"📅 Next interval: {next_interval_timestamp} to {interval_end}")
                    print(f"📋 Selected {len(interval_files)} files for next interval")

        return interval_files, next_interval_timestamp

    def merge_output_files_properly(self, new_data, output_file_path, data_type="frequency"):
        """
        Properly merge new FFT results with existing output files, handling index alignment,
        duplicate timestamps, and column structure differences correctly.

        Args:
            new_data: DataFrame with new FFT results
            output_file_path: Path to the output CSV file
        """
        if new_data.empty:
            print(f"⚠️ No new {data_type} data to merge")
            return

        # Check if output file already exists
        if os.path.exists(output_file_path):
            try:
                existing_data = pd.read_csv(output_file_path, index_col=0)
                print(f"📂 Merging with existing {data_type} data ({len(existing_data)} rows)")

                # Convert index to datetime if it's not already
                if not pd.api.types.is_datetime64_any_dtype(existing_data.index):
                    try:
                        existing_data.index = pd.to_datetime(existing_data.index)
                    except Exception as e:
                        print(f"⚠️ Could not convert existing index to datetime: {e}")
                        # If conversion fails, reset index and try to use the data as-is
                        existing_data = existing_data.reset_index(drop=True)

                # Ensure both DataFrames have the same columns
                all_columns = sorted(set(existing_data.columns) | set(new_data.columns))
                existing_data = existing_data.reindex(columns=all_columns)
                new_data = new_data.reindex(columns=all_columns)

                # Concatenate and remove duplicates based on index (timestamp)
                # New data takes precedence over existing data (keep='last')
                combined_data = pd.concat([existing_data, new_data], axis=0)

                # Check for duplicate timestamps and log overwrites
                duplicates = combined_data.index.duplicated(keep=False)
                if duplicates.any():
                    duplicate_timestamps = combined_data.index[duplicates].unique()
                    print(f"🔄 Overwriting {len(duplicate_timestamps)} existing timestamp(s) with new {data_type} values")
                    # Log first few duplicate timestamps for debugging
                    for ts in duplicate_timestamps[:3]:
                        print(f"   ↻ {ts}")

                # Remove duplicates, keeping the last (newest) occurrence
                combined_data = combined_data[~combined_data.index.duplicated(keep='last')]

                # Sort by timestamp index
                combined_data = combined_data.sort_index()

                print(f"✅ Merged {data_type} data: {len(combined_data)} total rows")

            except Exception as e:
                print(f"⚠️ Error reading existing {data_type} file: {e}")
                print(f"   Creating new {data_type} file")
                combined_data = new_data
        else:
            print(f"📝 Creating new {data_type} output file")
            combined_data = new_data

        # Save the merged data
        try:
            combined_data.to_csv(output_file_path)
            print(f"💾 Saved {data_type} data to {output_file_path} ({len(combined_data)} rows)")
        except Exception as e:
            print(f"❌ Error saving {data_type} data: {e}")

    def merge_column_by_column(self, dataframes_list):
        """
        Merge multiple dataframes column by column, handling different timestamp indices.

        Args:
            dataframes_list: List of DataFrames to merge

        Returns:
            DataFrame: Merged DataFrame
        """
        if not dataframes_list:
            return pd.DataFrame()

        if len(dataframes_list) == 1:
            return dataframes_list[0]

        # Start with the first dataframe
        result = dataframes_list[0].copy()

        # Merge each subsequent dataframe
        for df in dataframes_list[1:]:
            # Merge on index (timestamp), keeping all columns from both
            result = result.join(df, how='outer', rsuffix='_r')

            # Handle duplicate columns (when same column exists in both dataframes)
            duplicate_cols = [col for col in result.columns if col.endswith('_r')]
            for dup_col in duplicate_cols:
                orig_col = dup_col[:-2]  # Remove '_r' suffix
                # Use the right dataframe's values where left is NaN
                result[orig_col] = result[orig_col].fillna(result[dup_col])
                result = result.drop(columns=[dup_col])

        return result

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

        # Calculate segment boundaries based on actual data timestamps
        start_time = data.index.min()
        end_time = data.index.max()


        # Create segments based on actual 15-minute intervals from the data
        segments = []
        current_start = start_time

        while current_start < end_time:
            # Calculate the end of this 15-minute interval
            current_end = current_start + pd.Timedelta(minutes=segment_duration_minutes)

            # Filter data for this time interval (include data at the boundary)
            segment_data = data[(data.index >= current_start) & (data.index <= current_end)]

            if not segment_data.empty:
                # Use the 15-minute boundary end time, not the actual last timestamp
                # This ensures clean 15-minute intervals: 00:00-14:59, 15:00-29:59, etc.
                boundary_end_time = current_end - pd.Timedelta(seconds=1)  # current_end - 1 second for 14:59 format
                segments.append((current_start, boundary_end_time, segment_data))

            # Move to next 15-minute interval
            current_start = current_end

        return segments

    def merge_files(self, preserve_existing=True, time_shift=None, reprocess_all=False, control=None):
        """
        Merge selected raw files into segment files.

        Args:
            preserve_existing: Whether to preserve existing segment files
            time_shift: Time shift to apply
            reprocess_all: Whether to reprocess all files
            control: Control configuration

        Returns:
            tuple: (start_time, end_time) of merged data
        """
        segment_dir = os.path.join(self.in_dir, "segment")
        os.makedirs(segment_dir, exist_ok=True)

        if not self.filter_filenames:
            print("❌ No files selected for merging")
            return None, None

        print(f"🔀 Merging {len(self.filter_filenames)} files into segments...")

        # Sort files by timestamp
        sorted_files = sorted(self.filter_filenames,
                            key=lambda x: self.extract_timestamp_for_sorting(os.path.basename(x)))

        # Determine segment boundaries (15-minute intervals)
        segment_start_times = []
        current_segment_start = None

        for file_path in sorted_files:
            timestamp = self.extract_timestamp_for_sorting(os.path.basename(file_path))

            # Calculate which 15-minute segment this file belongs to
            segment_minute = (timestamp.minute // 15) * 15
            segment_start = timestamp.replace(minute=segment_minute, second=0, microsecond=0)

            if segment_start != current_segment_start:
                segment_start_times.append(segment_start)
                current_segment_start = segment_start

        # Group files by segment
        segment_groups = {}
        for segment_start in segment_start_times:
            segment_groups[segment_start] = []

            segment_end = segment_start + timedelta(minutes=15)

            for file_path in sorted_files:
                timestamp = self.extract_timestamp_for_sorting(os.path.basename(file_path))
                if segment_start <= timestamp < segment_end:
                    segment_groups[segment_start].append(file_path)

        # Process each segment
        processed_segments = []
        for segment_start, files in segment_groups.items():
            if not files:
                continue

            segment_filename = f"segment_{segment_start.strftime('%Y%m%d_%H%M%S')}.csv"
            segment_path = os.path.join(segment_dir, segment_filename)

            # Check if segment already exists
            if preserve_existing and os.path.exists(segment_path) and not reprocess_all:
                print(f"⏭️ Segment {segment_filename} already exists, skipping")
                processed_segments.append(segment_filename)
                continue

            print(f"📊 Processing segment: {segment_filename} ({len(files)} files)")

            # Merge files for this segment using robust merging logic
            segment_data_list = []
            all_columns = set()  # Track all unique columns across files
            successful_reads = 0

            for file_path in files:
                try:
                    # Reading raw data file - apply skip_rows configuration
                    skip_rows = control.get("skip_rows", []) if control else []

                    # Try multiple CSV reading strategies for robustness
                    data = None

                    # Strategy 1: Standard pandas reading with error handling
                    try:
                        if skip_rows:
                            data = pd.read_csv(file_path, sep=',', engine="python", skiprows=skip_rows, on_bad_lines='skip')
                        else:
                            # Default behavior: skip header row (row 0)
                            data = pd.read_csv(file_path, sep=',', engine="python", skiprows=[0], on_bad_lines='skip')
                    except Exception as e1:
                        # Strategy 2: More flexible reading
                        try:
                            if skip_rows:
                                data = pd.read_csv(file_path, sep=',', engine="python", skiprows=skip_rows, on_bad_lines='warn')
                            else:
                                data = pd.read_csv(file_path, sep=',', engine="python", skiprows=[0], on_bad_lines='warn')
                        except Exception as e2:
                            # Strategy 3: Most permissive reading
                            try:
                                if skip_rows:
                                    data = pd.read_csv(file_path, sep=',', engine="python", skiprows=skip_rows, on_bad_lines='skip', quoting=3)
                                else:
                                    data = pd.read_csv(file_path, sep=',', engine="python", skiprows=[0], on_bad_lines='skip', quoting=3)
                            except Exception as e3:
                                continue

                    if data is None or data.empty:
                        continue

                    # Read the actual header from the file to preserve original structure
                    try:
                        with open(file_path, 'r') as f:
                            header_line = f.readline().strip()
                            actual_headers = header_line.split(',')

                        # Apply the actual headers from the file
                        if len(actual_headers) == len(data.columns):
                            data.columns = actual_headers
                    except Exception:
                        pass  # Use pandas headers if reading fails

                    # Handle empty timestamp values immediately after reading
                    # Check if first column is likely a timestamp column and filter out empty values
                    if len(data.columns) > 0:
                        first_col_name = data.columns[0]
                        # Check if first column contains datetime-like strings or is empty
                        first_col_values = data[first_col_name].astype(str)

                        # Filter out rows where first column is empty, whitespace, or common null values
                        non_empty_mask = (
                            (first_col_values != '') &
                            (first_col_values.str.strip() != '') &
                            (~first_col_values.isin(['NaN', 'nan', 'None', 'null', 'NULL', 'NA']))
                        )

                        # Only filter if we would keep at least some data
                        if non_empty_mask.sum() > 0:
                            data = data[non_empty_mask].copy()

                        # If no data left after filtering, skip this file
                        if data.empty:
                            continue

                    # Track successful read
                    successful_reads += 1
                    file_columns = set(data.columns)
                    all_columns.update(file_columns)

                    segment_data_list.append(data)

                except Exception as e:
                    continue

            # Check if we have any successfully read files
            if successful_reads == 0:
                print(f"   ❌ No files could be read successfully")
                continue

            # Analyze column compatibility
            if len(segment_data_list) > 1:
                successful_files = files[:len(segment_data_list)]
                column_analysis = self.analyze_column_compatibility(successful_files, control)
                if not column_analysis.get('is_uniform', True):
                    print(f"   ⚠️ Mixed column structures detected")

            if segment_data_list:  # Only process if there's data to concatenate
                # Merge all successfully read files
                try:
                    # Use column-by-column merging for better compatibility
                    concatenated_segment = self.merge_column_by_column(segment_data_list)

                    # Detect drift
                    print(f"   🔍 Detecting drift...")
                    column_to_detect_drift = []
                    for column in concatenated_segment.columns:
                        all_mode_keys = control.get("mode", {})
                        # Convert all keys to int
                        all_mode_keys = {int(k): v for k, v in all_mode_keys.items()}
                        mode_keys = all_mode_keys.get(control.get("mode_to_process", [])[0]).keys()
                        for mode_key in mode_keys:
                            if not mode_key in column:
                                column_to_detect_drift.append(column)
                    for column in column_to_detect_drift:
                        sig = concatenated_segment[column].to_numpy(dtype=float)
                        trend_strength = self.detect_trend_strength(sig)
                        print(f"   📈 Detected trend_strength = {trend_strength:.3f} for column {column}")
                        if trend_strength > self.detrend_threshold:
                            print(f"   ➡️ Drift detected → Applying rolling median detrend + HPF")
                            sig_detrended, trend = self.rolling_median_detrend(sig, self.rolling_window)
                            sig_filtered = self.butter_highpass(sig_detrended, self.fc, 100)
                            concatenated_segment[column] = sig_filtered

                    # Basic validation
                    if len(concatenated_segment) == 0 or len(concatenated_segment.columns) == 0:
                        print(f"   ❌ Merge resulted in empty dataset")
                        continue

                except Exception as e:
                    print(f"   ❌ Error during merging: {e}")
                    continue

                if time_shift:
                    try:
                        # If column name exists normally
                        timestamp_col = self.get_timestamp_column_name(control)
                        concatenated_segment[timestamp_col] = pd.to_datetime(concatenated_segment[timestamp_col])
                        concatenated_segment[timestamp_col] += pd.Timedelta(hours=time_shift)
                        print(f"   ⏰ Applied {time_shift['hour']}h {time_shift['minute']}m {time_shift['second']}s time shift to column {timestamp_col}")
                    except Exception as e:
                        # If timestamp is the first column (index 0)
                        
                        index_values = pd.to_datetime(concatenated_segment.index.values)
                        index_values += pd.Timedelta(hours=int(time_shift["hour"]), minutes=int(time_shift["minute"]), seconds=int(time_shift["second"]))
                        concatenated_segment.index = index_values
                        print(f"   ⏰ Applied {time_shift['hour']}h {time_shift['minute']}m {time_shift['second']}s time shift to index")

                # Filter data to the intended 15-minute interval boundaries before segmentation
                # This ensures we only process data within the calculated interval, not the entire merged dataset
                if hasattr(self, 'current_interval_timestamp') and self.current_interval_timestamp:
                    interval_start = self.current_interval_timestamp
                    interval_end = self.current_interval_timestamp + timedelta(minutes=15)
                    print(f"🔍 Filtering data to interval: {interval_start} to {interval_end}")

                    # Filter data to only include timestamps within the intended interval
                    mask = (concatenated_segment.index >= interval_start) & (concatenated_segment.index < interval_end)
                    interval_data = concatenated_segment[mask].copy()

                    if interval_data.empty:
                        print(f"⚠️ No data found within intended interval {interval_start} to {interval_end}")
                        continue
                    else:
                        print(f"📊 Filtered data to interval: {len(interval_data)} rows from {interval_data.index.min()} to {interval_data.index.max()}")
                        # When data is filtered to a specific interval, create one segment with the actual data range
                        # Don't force it into fixed 15-minute segments if the data doesn't span that long
                        actual_start = interval_data.index.min()
                        actual_end = interval_data.index.max()
                        time_segments = [(actual_start, actual_end, interval_data)]
                else:
                    # Fallback to original behavior if no interval timestamp available
                    time_segments = self.create_time_based_segments(concatenated_segment, segment_duration_minutes=15)

                if time_segments:
                    # Save each segment as a separate file
                    for i, (segment_start, segment_end, segment_data) in enumerate(time_segments):
                        # Create filename based on the latest timestamp in the actual segment data
                        # This ensures the segment filename reflects when the data ends for proper FFT indexing
                        try:
                            latest_data_timestamp = segment_data.index.max()
                            segment_filename_str = latest_data_timestamp.strftime("%Y-%m-%d_%H-%M-%S")
                            output_filename = f"{segment_filename_str}.csv"
                        except Exception as e:
                            # Fallback to interval end time if data timestamps are problematic
                            print(f"⚠️ Could not determine latest data timestamp, using interval end: {e}")
                            segment_filename_str = segment_end.strftime("%Y-%m-%d_%H-%M-%S")
                            output_filename = f"{segment_filename_str}.csv"

                        output_filepath = os.path.join(self.in_dir, "segment", output_filename)

                        # Validate that segment has valid timestamps before saving
                        if segment_data.index.isna().all() or (segment_data.index.astype(str) == '').all():
                            continue

                        # Remove any rows with empty timestamps
                        valid_data = segment_data[~segment_data.index.isna() & (segment_data.index.astype(str) != '')]
                        if valid_data.empty:
                            continue

                        # Save segment with valid timestamps
                        valid_data.to_csv(output_filepath, index=True)

                        # Update processed_segments with the new segment filename
                        if output_filename not in processed_segments:
                            processed_segments.append(output_filename)
                else:
                    # Fallback: save as single segment
                    # Validate timestamps before saving
                    if not concatenated_segment.index.isna().all() and not (concatenated_segment.index.astype(str) == '').all():
                        # Remove any rows with empty timestamps
                        valid_data = concatenated_segment[~concatenated_segment.index.isna() & (concatenated_segment.index.astype(str) != '')]
                        if not valid_data.empty:
                            valid_data.to_csv(segment_path, index=True)
                            processed_segments.append(segment_filename)

        if processed_segments:
            # Update tracking to the end of the processed interval
            # This ensures next run starts looking for the next 15-minute interval
            if hasattr(self, 'current_interval_timestamp') and self.current_interval_timestamp:
                # Update tracking to the end of the current interval
                interval_end = self.current_interval_timestamp + timedelta(minutes=15)
                next_tracking_timestamp = self.round_timestamp_to_next_15min_boundary(interval_end)
                print(f"🔧 Tracking timestamp calculation: {self.current_interval_timestamp} + 15min = {interval_end} -> {next_tracking_timestamp}")
                self.update_process_tracking(next_tracking_timestamp)
                print(f"📝 Updated tracking to: {next_tracking_timestamp} (end of processed interval)")
            else:
                # Fallback: use the last processed segment timestamp
                last_segment_ts = self.extract_timestamp_for_sorting(processed_segments[-1])
                next_tracking_timestamp = self.round_timestamp_to_15min_boundary(last_segment_ts)
                self.update_process_tracking(next_tracking_timestamp)
                print(f"📝 Updated tracking to: {next_tracking_timestamp} (fallback from segment filename)")

            # Return actual time range from the segment data
            # Don't assume 15-minute segments - get actual data boundaries
            try:
                first_segment = processed_segments[0]
                last_segment = processed_segments[-1]

                # Read the first and last segments to get actual data boundaries
                first_segment_path = os.path.join(self.in_dir, "segment", first_segment)
                last_segment_path = os.path.join(self.in_dir, "segment", last_segment)

                if os.path.exists(first_segment_path) and os.path.exists(last_segment_path):
                    # Read just the index column to get timestamps
                    first_data = pd.read_csv(first_segment_path, index_col=0, nrows=1)
                    last_data = pd.read_csv(last_segment_path, index_col=0)

                    start_time = pd.to_datetime(first_data.index[0])
                    end_time = pd.to_datetime(last_data.index[-1])

                    print(f"✅ Merged {len(processed_segments)} segments")
                    return start_time, end_time
                else:
                    # Fallback to filename-based timestamps
                    start_time = self.extract_timestamp_for_sorting(processed_segments[0])
                    end_time = self.extract_timestamp_for_sorting(processed_segments[-1])
                    print(f"✅ Merged {len(processed_segments)} segments (fallback timing)")
                    return start_time, end_time
            except Exception as e:
                print(f"⚠️ Could not determine actual time range: {e}, using filename timestamps")
                start_time = self.extract_timestamp_for_sorting(processed_segments[0])
                end_time = self.extract_timestamp_for_sorting(processed_segments[-1])
                print(f"✅ Merged {len(processed_segments)} segments")
                return start_time, end_time

        return None, None

    def update_process_tracking(self, processed_timestamp):
        """
        Update the process tracking file with the timestamp of the processed hour.

        Args:
            processed_timestamp: datetime object of the processed hour
        """
        tracking_file = os.path.join(self.in_dir, "process_tracking.txt")
        try:
            with open(tracking_file, "w") as f:
                # Write the timestamp in a readable format
                f.write(f"{processed_timestamp.strftime('%Y-%m-%d %H:%M:%S')}\n")
            print(f"📝 Updated process tracking: {processed_timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"📝 Next run will look for interval starting at: {processed_timestamp}")
        except Exception as e:
            print(f"⚠️ Failed to update process tracking: {e}")

    def publish_to_mqtt(self, data, control, mode_code):
        """
        Publish FFT analysis results to MQTT broker.

        Args:
            data (dict): FFT analysis results to publish
            control (dict): Control configuration containing MQTT settings
            mode_code (str): Mode code for MQTT topic and access token
        """
        if not MQTT_AVAILABLE:
            print("⚠️ MQTT not available - skipping publish")
            return False

        if not control or "mqtt" not in control:
            print("⚠️ No MQTT configuration found - skipping publish")
            return False

        mqtt_config = control["mqtt"]
        if not mqtt_config.get("enabled", False):
            print("ℹ️ MQTT publishing disabled in configuration")
            return False

        try:
            # Get MQTT settings
            broker = mqtt_config.get("broker", "localhost")
            port = mqtt_config.get("port", 1883)
            client_id = mqtt_config.get("client_id", "acc_fft")
            topic = mqtt_config.get("topic", "v1/devices/me/telemetry")
            
            # Get access token for this mode
            access_tokens = mqtt_config.get("access_token", {})
            access_token = access_tokens.get(f"acc_fft_{mode_code}")
            
            if not access_token:
                print(f"⚠️ No access token found for mode {mode_code} - skipping publish")
                return False

            # Create MQTT client with callback version 2
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id)
            client.username_pw_set(access_token, "")
            
            # Set up callback methods
            def on_connect(client, userdata, flags, reason_code, properties):
                if reason_code == 0:
                    print(f"✅ Connected to MQTT broker: {broker}:{port}")
                else:
                    print(f"❌ Failed to connect to MQTT broker: {reason_code}")
            
            def on_disconnect(client, userdata, reason_code, properties):
                print(f"📡 Disconnected from MQTT broker: {reason_code}")
            
            def on_publish(client, userdata, mid, reason_code, properties):
                if reason_code == 0:
                    print(f"📡 Message published successfully (mid: {mid})")
                else:
                    print(f"❌ Failed to publish message: {reason_code}")
            
            # Assign callback methods
            client.on_connect = on_connect
            client.on_disconnect = on_disconnect
            client.on_publish = on_publish
            
            # Connect to broker
            print(f"🔗 Connecting to MQTT broker: {broker}:{port}")
            client.connect(broker, port, 60)
            client.loop_start()  # Start the network loop
            
            # Check if there are new records to publish based on latest_published timestamp
            latest_published_key = f"latest_published_{mode_code}"
            latest_published_str = mqtt_config.get(latest_published_key)
            
            if latest_published_str:
                try:
                    latest_published = datetime.strptime(latest_published_str, "%Y-%m-%d %H:%M:%S")
                    print(f"📅 Last published: {latest_published}")
                except ValueError:
                    print(f"⚠️ Invalid latest_published format: {latest_published_str}")
                    latest_published = None
            else:
                print(f"📅 No previous publish timestamp found for mode {mode_code}")
                latest_published = None
            
            # Filter data to only include new records
            new_freq_data = {}
            new_amp_data = {}
            
            if "frequency" in data:
                for column, freq_data in data["frequency"].items():
                    if isinstance(freq_data, dict) and freq_data:
                        new_records = {}
                        for timestamp, value in freq_data.items():
                            if latest_published is None or timestamp > latest_published:
                                new_records[timestamp] = value
                        if new_records:
                            new_freq_data[column] = new_records
            
            if "amplitude" in data:
                for column, amp_data in data["amplitude"].items():
                    if isinstance(amp_data, dict) and amp_data:
                        new_records = {}
                        for timestamp, value in amp_data.items():
                            if latest_published is None or timestamp > latest_published:
                                new_records[timestamp] = value
                        if new_records:
                            new_amp_data[column] = new_records
            
            # Check if there are any new records to publish
            if not new_freq_data and not new_amp_data:
                print(f"ℹ️ No new records to publish for mode {mode_code}")
                return True
            
            print(f"📊 Found new records to publish: {len(new_freq_data)} freq columns, {len(new_amp_data)} amp columns")
            
            # Find the latest timestamp from the new records (this is the actual record timestamp)
            latest_record_timestamp = None
            for column, freq_data in new_freq_data.items():
                if isinstance(freq_data, dict) and freq_data:
                    latest_timestamp = max(freq_data.keys())
                    if latest_record_timestamp is None or latest_timestamp > latest_record_timestamp:
                        latest_record_timestamp = latest_timestamp
            
            for column, amp_data in new_amp_data.items():
                if isinstance(amp_data, dict) and amp_data:
                    latest_timestamp = max(amp_data.keys())
                    if latest_record_timestamp is None or latest_timestamp > latest_record_timestamp:
                        latest_record_timestamp = latest_timestamp
            
            # Use the latest record timestamp + 7 hours for the values dict
            record_timestamp_plus_7h = latest_record_timestamp + timedelta(hours=7)
            record_timestamp_str = record_timestamp_plus_7h.strftime("%Y-%m-%d %H:%M:%S")
            
            # Collect all unique timestamps from new records
            all_new_timestamps = set()
            for column, freq_data in new_freq_data.items():
                if isinstance(freq_data, dict) and freq_data:
                    all_new_timestamps.update(freq_data.keys())
            for column, amp_data in new_amp_data.items():
                if isinstance(amp_data, dict) and amp_data:
                    all_new_timestamps.update(amp_data.keys())
            
            # Sort timestamps to process them in chronological order
            sorted_timestamps = sorted(all_new_timestamps)
            
            print(f"📊 Publishing {len(sorted_timestamps)} new records from {sorted_timestamps[0]} to {sorted_timestamps[-1]}")
            
            # Publish each new record as a separate MQTT message
            for record_timestamp in sorted_timestamps:
                # Create values dictionary for this specific timestamp
                values = {}
                
                # Add frequency data for this timestamp
                for column, freq_data in new_freq_data.items():
                    if isinstance(freq_data, dict) and record_timestamp in freq_data:
                        values[column] = freq_data[record_timestamp]
                
                # Add amplitude data for this timestamp
                for column, amp_data in new_amp_data.items():
                    if isinstance(amp_data, dict) and record_timestamp in amp_data:
                        values[column] = amp_data[record_timestamp]
                
                # Add timestamp to values (record timestamp + 7 hours)
                record_timestamp_plus_7h = record_timestamp + timedelta(hours=7)
                record_timestamp_str = record_timestamp_plus_7h.strftime("%Y-%m-%d %H:%M:%S")
                values["timestamp"] = record_timestamp_str
                
                # Use the record timestamp as ts (integer timestamp in milliseconds)
                ts_int = int(record_timestamp.timestamp() * 1000)  # Convert to milliseconds
                
                mqtt_data = {
                    "ts": ts_int,
                    "values": values
                }
            
                # Convert to JSON
                json_data = json.dumps(mqtt_data, indent=2)
                
                # Wait for connection to be established
                time.sleep(0.5)  # Give time for connection callback to fire
                
                # Publish data
                result = client.publish(topic, json_data, qos=1)
                
                if result.rc == mqtt.MQTT_ERR_SUCCESS:
                    print(f"📡 Publishing record {record_timestamp} to MQTT: {topic}")
                    print(f"📊 Data size: {len(json_data)} bytes")
                    
                    # Wait for publish callback to fire
                    time.sleep(0.5)
                else:
                    print(f"❌ Failed to publish record {record_timestamp} to MQTT: {result.rc}")
                    return False
            
            # Update latest published timestamp in control.json
            # Use the latest timestamp from all published records
            latest_published_timestamp = max(sorted_timestamps)
            self.update_mqtt_tracking(control, mode_code, latest_published_timestamp)
            
            print(f"✅ Successfully published {len(sorted_timestamps)} new records")
            return True
                
        except Exception as e:
            print(f"❌ MQTT publish error: {e}")
            return False
        finally:
            try:
                client.loop_stop()  # Stop the network loop
                client.disconnect()
            except:
                pass

    def get_unpublished_data_for_mqtt(self, output_f, output_a, control, mode_code):
        """
        Read CSV files and get unpublished data for MQTT publishing.
        
        Args:
            output_f (str): Path to frequency CSV file
            output_a (str): Path to amplitude CSV file  
            control (dict): Control configuration
            mode_code (str): Mode code
            
        Returns:
            dict: Data dictionary with frequency and amplitude data, or None if no unpublished data
        """
        try:
            # Get latest published timestamp
            mqtt_config = control.get("mqtt", {})
            latest_published_key = f"latest_published_{mode_code}"
            latest_published_str = mqtt_config.get(latest_published_key)
            
            if latest_published_str:
                try:
                    latest_published = datetime.strptime(latest_published_str, "%Y-%m-%d %H:%M:%S")
                    print(f"📅 Last published: {latest_published}")
                except ValueError:
                    print(f"⚠️ Invalid latest_published format: {latest_published_str}")
                    latest_published = None
            else:
                print(f"📅 No previous publish timestamp found for mode {mode_code}")
                latest_published = None
            
            # Read frequency data
            freq_data = {}
            if os.path.exists(output_f):
                try:
                    freq_df = pd.read_csv(output_f, index_col=0)
                    if not freq_df.empty:
                        # Convert index to datetime
                        freq_df.index = pd.to_datetime(freq_df.index)
                        
                        # Filter for unpublished records
                        if latest_published is not None:
                            unpublished_mask = freq_df.index > latest_published
                            freq_df = freq_df[unpublished_mask]
                        
                        if not freq_df.empty:
                            freq_data = freq_df.to_dict()
                            print(f"📊 Found {len(freq_df)} unpublished frequency records")
                        else:
                            print(f"ℹ️ No unpublished frequency records found")
                except Exception as e:
                    print(f"⚠️ Error reading frequency data: {e}")
            
            # Read amplitude data
            amp_data = {}
            if os.path.exists(output_a):
                try:
                    amp_df = pd.read_csv(output_a, index_col=0)
                    if not amp_df.empty:
                        # Convert index to datetime
                        amp_df.index = pd.to_datetime(amp_df.index)
                        
                        # Filter for unpublished records
                        if latest_published is not None:
                            unpublished_mask = amp_df.index > latest_published
                            amp_df = amp_df[unpublished_mask]
                        
                        if not amp_df.empty:
                            amp_data = amp_df.to_dict()
                            print(f"📊 Found {len(amp_df)} unpublished amplitude records")
                        else:
                            print(f"ℹ️ No unpublished amplitude records found")
                except Exception as e:
                    print(f"⚠️ Error reading amplitude data: {e}")
            
            # Check if there are any unpublished records
            if not freq_data and not amp_data:
                print(f"ℹ️ No unpublished records found for mode {mode_code}")
                return None
            
            return {
                "frequency": freq_data,
                "amplitude": amp_data
            }
            
        except Exception as e:
            print(f"❌ Error getting unpublished data: {e}")
            return None

    def update_mqtt_tracking(self, control, mode_code, latest_timestamp=None):
        """
        Update the latest published timestamp in control.json for MQTT tracking.

        Args:
            control (dict): Control configuration
            mode_code (str): Mode code
            latest_timestamp (datetime): Latest timestamp from published data (optional)
        """
        try:
            # Use the latest timestamp from published data, or current time as fallback
            if latest_timestamp:
                timestamp_str = latest_timestamp.strftime("%Y-%m-%d %H:%M:%S")
            else:
                timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            control["mqtt"][f"latest_published_{mode_code}"] = timestamp_str
            
            # Write updated control.json
            control_file = os.path.join(self.in_dir, "control.json")
            with open(control_file, "w") as f:
                json.dump(control, f, indent=4)
            
            print(f"📝 Updated MQTT tracking for mode {mode_code}: {timestamp_str}")
            
        except Exception as e:
            print(f"⚠️ Failed to update MQTT tracking: {e}")

    def get_already_processed_segments(self, output_f, output_a):
        """
        Get list of segments that have already been processed.

        Args:
            output_f: Path to frequency output file
            output_a: Path to amplitude output file

        Returns:
            set: Set of processed segment names
        """
        processed_segments = set()

        # Check frequency output file
        if os.path.exists(output_f):
            try:
                freq_data = pd.read_csv(output_f, index_col=0)
                # Extract segment names from index (timestamps)
                for idx in freq_data.index:
                    # Convert timestamp back to segment name format
                    if isinstance(idx, str):
                        try:
                            ts = pd.to_datetime(idx)
                            segment_name = f"segment_{ts.strftime('%Y%m%d_%H%M%S')}.csv"
                            processed_segments.add(segment_name)
                        except:
                            pass
            except Exception as e:
                print(f"⚠️ Error reading processed segments from {output_f}: {e}")

        # Check amplitude output file
        if os.path.exists(output_a):
            try:
                amp_data = pd.read_csv(output_a, index_col=0)
                # Extract segment names from index (timestamps)
                for idx in amp_data.index:
                    # Convert timestamp back to segment name format
                    if isinstance(idx, str):
                        try:
                            ts = pd.to_datetime(idx)
                            segment_name = f"segment_{ts.strftime('%Y%m%d_%H%M%S')}.csv"
                            processed_segments.add(segment_name)
                        except:
                            pass
            except Exception as e:
                print(f"⚠️ Error reading processed segments from {output_a}: {e}")

        return processed_segments

    def psd_fft(self, sampling_rate=100, mode_cfg=None, output_a="output_a.csv",
                   output_f="output_f.csv", save_plots=True, reprocess_all=False,
                   control=None, mode_code=None, batch_number=None, specific_segment=None):
        """
        Compute PSD analysis on segment files using Welch method with SNR-based
        peak selection and adaptive tracking. Falls back to FFT per-column if PSD
        fails to yield a valid result. Results are written to the same output files
        as FFT: output_a_<mode>.csv and output_f_<mode>.csv.

        Args:
            sampling_rate (int): Sampling rate in Hz (default: 100)
            mode_cfg (dict): Mode configuration with column-specific frequency ranges (optional)
            output_a (str): Output CSV file path for amplitudes (default: "output_a.csv")
            output_f (str): Output CSV file path for frequencies (default: "output_f.csv")
            save_plots (bool): Whether to save plots to plots folder (default: True)
            reprocess_all (bool): Whether to reprocess all data in segment folder... (default: False)
            control (dict): Control configuration dictionary for MQTT publishing (optional)
            mode_code (str): Mode code for MQTT publishing (optional)
            batch_number (int): Batch number for logging (optional)
            specific_segment (str): Specific segment filename to process (optional)

        Returns:
            DataFrame: Raw data that was processed (for compatibility)
        """
        segment_dir = os.path.join(self.in_dir, "segment")

        if not os.path.exists(segment_dir):
            print("No segment directory found. Run merge_files() first.")
            return None, []

        all_csv_files = [f for f in os.listdir(segment_dir) if f.endswith(".csv")]
        all_csv_files.sort()

        if not all_csv_files:
            print("No CSV files found in segment directory.")
            return None, []

        if reprocess_all:
            # Check for reprocess_time_range in control
            start_dt = None
            end_dt = None
            
            if control and "reprocess_time_range" in control:
                try:
                    range_cfg = control["reprocess_time_range"]
                    if range_cfg.get("start"):
                        start_dt = datetime.strptime(range_cfg["start"], "%Y-%m-%d %H:%M:%S")
                    if range_cfg.get("end"):
                        end_dt = datetime.strptime(range_cfg["end"], "%Y-%m-%d %H:%M:%S")
                except Exception as e:
                    print(f"⚠️ Error parsing reprocess_time_range: {e}")

            if start_dt or end_dt:
                print(f"🔍 Filtering files by range: {start_dt if start_dt else 'Start'} to {end_dt if end_dt else 'End'}")
                files_to_process = []
                for f in all_csv_files:
                    try:
                        f_dt = self.extract_timestamp_for_sorting(f)
                        if f_dt == datetime.min:
                            continue
                            
                        if start_dt and f_dt < start_dt:
                            continue
                        if end_dt and f_dt > end_dt:
                            continue
                        
                        files_to_process.append(f)
                    except Exception:
                        continue
                print(f"   found {len(files_to_process)} files in range (out of {len(all_csv_files)})")
                
                # --- Pre-clean output CSV files: Remove data WITHIN the range ---
                if os.path.exists(output_f) or os.path.exists(output_a):
                    print("🧹 Cleaning output CSVs for reprocess range...")
                    for out_file in [output_f, output_a]:
                        if os.path.exists(out_file):
                            try:
                                df_exist = pd.read_csv(out_file, index_col=0)
                                df_exist.index = pd.to_datetime(df_exist.index)
                                orig_len = len(df_exist)
                                
                                # Logic to DELETE data within the reprocess range (Keep data OUTSIDE)
                                mask_drop = pd.Series(False, index=df_exist.index)
                                
                                if start_dt and end_dt:
                                    mask_drop = (df_exist.index >= start_dt) & (df_exist.index <= end_dt)
                                elif start_dt:
                                    mask_drop = (df_exist.index >= start_dt)
                                elif end_dt:
                                    mask_drop = (df_exist.index <= end_dt)
                                    
                                df_exist = df_exist[~mask_drop]
                                    
                                new_len = len(df_exist)
                                if new_len < orig_len:
                                    df_exist.index = df_exist.index.strftime('%Y-%m-%d %H:%M:%S')
                                    df_exist.to_csv(out_file)
                                    print(f"   Deleted {orig_len - new_len} rows from {os.path.basename(out_file)} within range.")
                            except Exception as e:
                                print(f"   ⚠️ Error cleaning {os.path.basename(out_file)}: {e}")
            else:
                files_to_process = all_csv_files
                print(f"Processing all {len(files_to_process)} segment files (reprocess_all=True)")
        elif specific_segment:
            if specific_segment in all_csv_files:
                files_to_process = [specific_segment]
                print(f"Processing specific segment: {specific_segment}")
            else:
                print(f"❌ Specified segment {specific_segment} not found in segment directory")
                return None, []
        else:
            processed_files = self.get_already_processed_segments(output_f, output_a)
            unprocessed_files = [f for f in all_csv_files if f not in processed_files]
            if unprocessed_files:
                unprocessed_files.sort(key=lambda x: self.extract_timestamp_for_sorting(x), reverse=True)
                files_to_process = [unprocessed_files[0]]
                print(f"Processing latest segment file: {files_to_process[0]}")
            else:
                print("All segment files have already been processed")
                return None, []

        # Pre-calculate attention patterns for efficiency
        attention_patterns = [str(p).lower() for p in control.get("mode_attention", [])] if control else []
        file_reports = []

        # Branch between parallel and sequential processing
        if reprocess_all and len(files_to_process) > 4:
            num_workers = min(multiprocessing.cpu_count(), len(files_to_process))
            print(f"🚀 Using {num_workers} workers for parallel PSD processing...")
            
            with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(
                        self._process_single_segment_psd, 
                        filename, sampling_rate, mode_cfg, save_plots, 
                        control, mode_code, batch_number, attention_patterns, False # verbose=False
                    ): filename for filename in files_to_process
                }
                
                for i, future in enumerate(concurrent.futures.as_completed(futures)):
                    filename = futures[future]
                    try:
                        out_ts, res, report = future.result()
                        if out_ts and res:
                            file_reports.append(report)
                            # Save results
                            freq_df = pd.DataFrame()
                            amp_df = pd.DataFrame()
                            for col, r in res.items():
                                freq_df = pd.concat([freq_df, pd.Series(r['frequency'], name=f"{col}_freq")], axis=1)
                                amp_df = pd.concat([amp_df, pd.Series(r['amplitude'], name=f"{col}_amp")], axis=1)

                            self.merge_output_files_properly(freq_df, output_f, "frequency")
                            self.merge_output_files_properly(amp_df, output_a, "amplitude")

                        if (i + 1) % max(1, len(files_to_process) // 10) == 0 or (i + 1) == len(files_to_process):
                            print(f"📊 Progress: {i + 1}/{len(files_to_process)} segments processed ({(i+1)/len(files_to_process)*100:.1f}%)")
                    except Exception as e:
                        print(f"❌ Error processing {filename} in parallel: {e}")
        else:
            # Sequential processing
            for filename in files_to_process:
                out_ts, res, report = self._process_single_segment_psd(
                    filename, sampling_rate, mode_cfg, save_plots, 
                    control, mode_code, batch_number, attention_patterns, True
                )
                
                if out_ts and res:
                    file_reports.append(report)
                    freq_df = pd.DataFrame()
                    amp_df = pd.DataFrame()
                    for col, r in res.items():
                        freq_df = pd.concat([freq_df, pd.Series(r['frequency'], name=f"{col}_freq")], axis=1)
                        amp_df = pd.concat([amp_df, pd.Series(r['amplitude'], name=f"{col}_amp")], axis=1)

                    print(f"💾 Saving results for {filename}...")
                    self.merge_output_files_properly(freq_df, output_f, "frequency")
                    self.merge_output_files_properly(amp_df, output_a, "amplitude")

                    if control and mode_code:
                        mqtt_data = self.get_unpublished_data_for_mqtt(output_f, output_a, control, mode_code)
                        if mqtt_data:
                            self.publish_to_mqtt(mqtt_data, control, mode_code)

        return None, file_reports

    def _compute_psd(self, sampling_rate, column_data, min_freq, max_freq, filename, column_name, save_plots=True, verbose=False, mode_code=None, batch_number=None):
        """
        Compute Spectral Energy using the exact plots/fft.py strategy.
        """
        try:
            # Prepare signal
            sig = column_data.to_numpy(dtype=float)
            
            if self.is_drift_significant(sig):
                sig_clean = self.fast_robust_detrend_fixed(sig, cutoff_freq=0.01, sampling_rate=sampling_rate)
            else:
                sig_clean = detrend(sig)
            target_nperseg = 4096
            if len(sig_clean) < target_nperseg:
                target_nperseg = len(sig_clean)
                
            f, psd = welch(sig_clean, fs=sampling_rate, nperseg=target_nperseg)
            
            mask = (f >= min_freq) & (f <= max_freq)
            if not any(mask):
                 return 0.0, np.nan
                
            try:
                from scipy.integrate import trapezoid
            except ImportError:
                from numpy import trapz as trapezoid
                
            spectral_energy = trapezoid(psd[mask], f[mask])
            
            if save_plots:
                 # Minimal plot to visualize the energy
                 try:
                     # Calculate dominant freq just for plotting visualization
                     peak_idx = np.argmax(psd[mask])
                     dominant_freq = f[mask][peak_idx]
                     self._save_psd_plot_simple(column_name, f, psd, mask, dominant_freq, spectral_energy, filename, mode_code, batch_number)
                 except Exception:
                     pass

            # User Request: Use spectral_energy as the "Frequency" value, set Amplitude to NaN
            return spectral_energy, np.nan

        except Exception as e:
            if verbose: print(f"   ⚠️ Spectral Energy computation failed for {column_name}: {e}")
            return 0.0, 0.0

    def _save_psd_plot_simple(self, column_name, f, psd, mask, dom_freq, energy, filename, mode_code=None, batch_number=None):
        """Save a simple PSD plot visualization matching plots/fft.py."""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        plots_dir = os.path.join(self.in_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        timestamp_str = filename.replace('.csv', '').replace(' ', '_').replace(':', '-')
        mode_suffix = f"_{mode_code}" if mode_code else ""
        batch_suffix = f"_batch{batch_number}" if batch_number else ""
        out_name = f"psd_{column_name}_{timestamp_str}{mode_suffix}{batch_suffix}.png"
        filepath = os.path.join(plots_dir, out_name)
        
        try:
            plt.figure(figsize=(10, 5))
            plt.semilogy(f, psd, color='black', alpha=0.7, label='PSD')
            # Highlight the integration band
            plt.fill_between(f[mask], psd[mask], alpha=0.3, color='orange', label=f'Energy: {energy:.2e}')
            plt.scatter(dom_freq, psd[mask][np.argmax(psd[mask])], color='red', zorder=5, label=f'Peak: {dom_freq:.2f}Hz')
            
            plt.title(f"Spectral Energy: {column_name}\nE={energy:.4e} | Time: {timestamp_str}")
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("PSD")
            plt.grid(True, which='both', alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(filepath, dpi=100)
            plt.close()
        except Exception:
            pass

    def _compute_fft(self, sampling_rate, column_data, min_freq, max_freq, filename, column_name, output_timestamp, save_plots=True, verbose=False, mode_code=None, batch_number=None):
        """
        Compute FFT logic exactly matching plots/fft.py.
        """
        try:
            signal = column_data.to_numpy(dtype=float)
            
            if self.is_drift_significant(signal):
                detrended_signal = self.fast_robust_detrend_fixed(signal, cutoff_freq=0.02, sampling_rate=sampling_rate)
            else:
                detrended_signal = signal - np.mean(signal)
            n = len(detrended_signal)
            fft_result = np.fft.fft(detrended_signal)
            freq = np.fft.fftfreq(n, d=1 / sampling_rate)
            amplitudes = np.abs(fft_result) / n
            
            # Keep positive frequencies
            pos_mask = freq >= 0
            freq_pos = freq[pos_mask]
            amplitudes_pos = amplitudes[pos_mask]
            
            if min_freq is not None and max_freq is not None:
                mask = (freq_pos >= min_freq) & (freq_pos <= max_freq)
                filtered_freq = freq_pos[mask]
                filtered_amplitudes = amplitudes_pos[mask]
            else:
                filtered_freq = freq_pos
                filtered_amplitudes = amplitudes_pos

            if len(filtered_amplitudes) > 0:
                max_amplitude_idx = np.argmax(filtered_amplitudes)
                chosen_freq = filtered_freq[max_amplitude_idx]
                chosen_amp = filtered_amplitudes[max_amplitude_idx]
                
                if verbose: print(f"   📍 FFT Peak for {column_name}: {chosen_freq:.3f} Hz")
                
                if save_plots and MATPLOTLIB_AVAILABLE:
                    self.save_fft_plot(column_name, freq_pos, amplitudes_pos, chosen_freq, chosen_amp, 
                                       output_timestamp, min_freq, max_freq, mode_code, batch_number)
                return float(chosen_freq), float(chosen_amp)
            return None, None
        except Exception as e:
            if verbose: print(f"   ⚠️ FFT failed for {column_name}: {e}")
            return None, None

    def _process_single_segment_psd(self, filename, sampling_rate, mode_cfg, save_plots, 
                                   control, mode_code, batch_number, attention_patterns, verbose=True):
        """Helper to process a single segment for PSD/FFT analysis."""
        segment_dir = os.path.join(self.in_dir, "segment")
        file_path = os.path.join(segment_dir, filename)
        current_file_results = {}

        try:
            data = pd.read_csv(file_path, engine="python", on_bad_lines='skip')
            if data is None or data.empty:
                return None, None, None
        except Exception as e:
            if verbose: print(f"❌ Failed to read {filename}: {e}")
            return None, None, None

        timestamp_col = self.get_timestamp_column_name(control)
        if timestamp_col in data.columns:
            data = data.set_index(timestamp_col)
        else:
            timestamp_candidates = ['Timestamp', 'timestamp', 'Time', 'time', 'Unnamed: 0']
            for candidate in timestamp_candidates:
                if candidate in data.columns:
                    data = data.set_index(candidate)
                    break

        if len(data) > 0:
            try:
                data.index = pd.to_datetime(data.index, errors='coerce')
                data = data[data.index.notna()]
            except Exception:
                data.index = range(len(data))
        else:
            data.index = range(len(data))

        segment_timestamp_str = filename.replace('.csv', '').replace('segment_', '')
        try:
            segment_timestamp = datetime.strptime(segment_timestamp_str, '%Y-%m-%d_%H-%M-%S')
        except ValueError:
            try:
                segment_timestamp = datetime.strptime(segment_timestamp_str, '%Y%m%d_%H%M%S')
            except ValueError:
                segment_timestamp = datetime.now()

        output_timestamp = self.round_timestamp_to_15min_boundary(segment_timestamp)
        if verbose: print(f"🔄 Processing segment {filename} -> Output: {output_timestamp}")

        for column_name in data.columns:
            if column_name == timestamp_col: continue

            column_data = data[column_name].dropna()
            # Check if column is in attention list (mode_attention)
            is_attention = any(p in str(column_name).lower() for p in attention_patterns) if attention_patterns else False
            
            chosen_freq = 0.0
            chosen_amp = 0.0

            if is_attention:
                # STRICT PSD LOGIC
                min_f, max_f = self.get_column_freq_range(column_name, mode_cfg)
                freq_val, amp_val = self._compute_psd(
                    sampling_rate, column_data, min_f, max_f, 
                    filename, column_name, save_plots, verbose, mode_code, batch_number
                )
                if freq_val is not None:
                    chosen_freq, chosen_amp = freq_val, amp_val

            else:
                # STRICT FFT LOGIC
                min_f, max_f = self.get_column_freq_range(column_name, mode_cfg)
                freq_val, amp_val = self._compute_fft(
                    sampling_rate, column_data, min_f, max_f,
                    filename, column_name, output_timestamp, save_plots, verbose, mode_code, batch_number
                )
                if freq_val is not None:
                    chosen_freq, chosen_amp = freq_val, amp_val

            if column_name not in current_file_results:
                current_file_results[column_name] = {'frequency': {output_timestamp: chosen_freq}, 'amplitude': {output_timestamp: chosen_amp}}

        report = {
            'segment_file': filename, 'timestamp': output_timestamp,
            'success_columns': [c for c in current_file_results if output_timestamp in current_file_results[c]['frequency']],
            'failed_columns': [c for c in data.columns if c != timestamp_col and c not in current_file_results]
        }
        return output_timestamp, current_file_results, report

    def save_psd_plot(self, column_name, f, Pxx, chosen_peak, peaks,
                      filename, min_freq, max_freq, vsi_rms, mode_code=None, batch_number=None):
        if not MATPLOTLIB_AVAILABLE:
            return
        try:
            plots_dir = os.path.join(self.in_dir, "plots")
            os.makedirs(plots_dir, exist_ok=True)
            timestamp_str = filename.replace('.csv', '').replace(' ', '_').replace(':', '-')
            mode_suffix = f"_{mode_code}" if mode_code else ""
            batch_suffix = f"_batch{batch_number}" if batch_number else ""
            out_name = f"psd_{column_name}_{timestamp_str}{mode_suffix}{batch_suffix}.png"
            filepath = os.path.join(plots_dir, out_name)

            plt.figure(figsize=(10, 5))
            plt.semilogy(f, Pxx, label="PSD (Welch)", color='black', alpha=0.7)
            if peaks:
                plt.scatter([p[0] for p in peaks], [p[1] for p in peaks], marker='x', color='orange', label='Candidates')
            if chosen_peak:
                plt.scatter(chosen_peak[0], chosen_peak[1], color='red', s=100, edgecolors='black', label='Target Mode', zorder=5)
                plt.annotate(f"{chosen_peak[0]:.3f}Hz", (chosen_peak[0], chosen_peak[1]), textcoords="offset points", xytext=(0,10), ha='center')
            
            plt.title(f"PSD Analysis: {column_name}\nVSI: {vsi_rms:.3f} mm/s | Time: {timestamp_str}")
            plt.xlabel("Frequency (Hz)"); plt.ylabel("PSD (m/s2)^2/Hz")
            plt.grid(True, which='both', alpha=0.3); plt.legend()
            plt.xlim(min_freq, max_freq); plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight'); plt.close()
            print(f"   📊 Saved PSD plot: {out_name}")
        except Exception as e:
            print(f"   ⚠️ Failed to save PSD plot for {column_name}: {e}")

    def compute_fft(self, sampling_rate=100, mode_cfg=None, output_a="output_a.csv",
                   output_f="output_f.csv", save_plots=True, reprocess_all=False,
                   control=None, mode_code=None, batch_number=None, specific_segment=None):
        """
        Compute FFT analysis on segment files.

        Args:
            sampling_rate (int): Sampling rate in Hz (default: 100)
            mode_cfg (dict): Mode configuration with column-specific frequency ranges (optional)
            output_a (str): Output CSV file path for amplitudes (default: "output_a.csv")
            output_f (str): Output CSV file path for frequencies (default: "output_f.csv")
            save_plots (bool): Whether to save plots to plots folder (default: True)
            reprocess_all (bool): Whether to reprocess all data in segment folder, or process only latest unprocessed file (default: False)
            control (dict): Control configuration dictionary for MQTT publishing (optional)
            mode_code (str): Mode code for MQTT publishing (optional)
            batch_number (int): Batch number for logging (optional)

        Returns:
            DataFrame: Raw data that was processed (for compatibility)
        """
        segment_dir = os.path.join(self.in_dir, "segment")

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
                if reprocess_all:
                    # When reprocess_all is True, process all segment files
                    files_to_process = all_csv_files
                    print(f"REPROCESS_ALL mode: Processing all {len(files_to_process)} segment files")
                elif len(unprocessed_files) > 1:
                    # Sort by timestamp (filename) and take only the latest unprocessed file
                    unprocessed_files.sort(key=lambda x: self.extract_timestamp_for_sorting(x), reverse=True)
                    files_to_process = [unprocessed_files[0]]  # Only the latest unprocessed
                    print(f"Processing latest segment file: {files_to_process[0]} (skipping {len(processed_files)} already processed)")
                else:
                    files_to_process = unprocessed_files
                    print(f"Processing {len(unprocessed_files)} new segment file (skipping {len(processed_files)} already processed)")
            else:
                if reprocess_all:
                    # When reprocess_all is True, process all files even if already processed
                    files_to_process = all_csv_files
                    print(f"REPROCESS_ALL mode: Reprocessing all {len(files_to_process)} segment files")
                else:
                    print("All segment files have already been processed")
                    return None

        # Initialize a dictionary to store the results
        fft_results = {}

        # Branch between parallel and sequential processing
        if reprocess_all and len(files_to_process) > 4:
            num_workers = min(multiprocessing.cpu_count(), len(files_to_process))
            print(f"🚀 Using {num_workers} workers for parallel FFT processing...")
            
            with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(
                        self._process_single_segment_fft, 
                        filename, sampling_rate, mode_cfg, save_plots, 
                        control, mode_code, batch_number, False # verbose=False
                    ): filename for filename in files_to_process
                }
                
                for i, future in enumerate(concurrent.futures.as_completed(futures)):
                    filename = futures[future]
                    try:
                        out_ts, res = future.result()
                        if out_ts and res:
                            # Merge results into fft_results
                            for col, r in res.items():
                                if col not in fft_results:
                                    fft_results[col] = {'frequency': {}, 'amplitude': {}}
                                fft_results[col]['frequency'].update(r['frequency'])
                                fft_results[col]['amplitude'].update(r['amplitude'])

                        if (i + 1) % max(1, len(files_to_process) // 10) == 0 or (i + 1) == len(files_to_process):
                            print(f"📊 Progress: {i + 1}/{len(files_to_process)} segments processed ({(i+1)/len(files_to_process)*100:.1f}%)")
                    except Exception as e:
                        print(f"❌ Error processing {filename} in parallel: {e}")
        else:
            # Sequential processing
            for filename in files_to_process:
                out_ts, res = self._process_single_segment_fft(
                    filename, sampling_rate, mode_cfg, save_plots, 
                    control, mode_code, batch_number, True
                )
                
                if out_ts and res:
                    for col, r in res.items():
                        if col not in fft_results:
                            fft_results[col] = {'frequency': {}, 'amplitude': {}}
                        fft_results[col]['frequency'].update(r['frequency'])
                        fft_results[col]['amplitude'].update(r['amplitude'])

        # Save results to CSV files
        if fft_results:
            # Create frequency DataFrame
            freq_data = pd.DataFrame()
            amp_data = pd.DataFrame()

            for column_name, results in fft_results.items():
                freq_series = pd.Series(results['frequency'], name=f"{column_name}_freq")
                amp_series = pd.Series(results['amplitude'], name=f"{column_name}_amp")

                freq_data = pd.concat([freq_data, freq_series], axis=1)
                amp_data = pd.concat([amp_data, amp_series], axis=1)

            # Merge with existing output files
            self.merge_output_files_properly(freq_data, output_f, "frequency")
            self.merge_output_files_properly(amp_data, output_a, "amplitude")

            # Publish results to MQTT if enabled
            if control and mode_code:
                print(f"📡 Publishing FFT results to MQTT for mode {mode_code}")
                # Read all data from CSV files to get unpublished records
                mqtt_data = self.get_unpublished_data_for_mqtt(output_f, output_a, control, mode_code)
                if mqtt_data:
                    self.publish_to_mqtt(mqtt_data, control, mode_code)

        return None

    def _process_single_segment_fft(self, filename, sampling_rate, mode_cfg, save_plots, 
                                    control, mode_code, batch_number, verbose=True):
        """Helper to process a single segment for FFT analysis."""
        segment_dir = os.path.join(self.in_dir, "segment")
        file_path = os.path.join(segment_dir, filename)
        current_segment_results = {}

        try:
            data = None
            try:
                data = pd.read_csv(file_path, engine="python", on_bad_lines='skip')
            except Exception:
                try:
                    data = pd.read_csv(file_path, engine="python", on_bad_lines='warn')
                except Exception:
                    try:
                        data = pd.read_csv(file_path, engine="python", on_bad_lines='skip', quoting=3)
                    except Exception as e:
                        if verbose: print(f"❌ Failed to read {filename}: {e}")
                        return None, None

            if data is None or data.empty:
                return None, None

        except Exception as e:
            if verbose: print(f"❌ Failed to read {filename}: {e}")
            return None, None

        timestamp_col = self.get_timestamp_column_name(control)
        if timestamp_col in data.columns:
            data = data.set_index(timestamp_col)
        else:
            candidates = ['Timestamp', 'timestamp', 'Time', 'time', 'DateTime', 'datetime', 'Unnamed: 0']
            for candidate in candidates:
                if candidate in data.columns:
                    data = data.set_index(candidate); break

        if len(data) > 0:
            valid_mask = (data.index != "") & (data.index.notna()) & (data.index.astype(str).str.strip() != "")
            data = data[valid_mask]
            try:
                data.index = pd.to_datetime(data.index, errors='coerce')
                data = data[data.index.notna()]
            except Exception:
                data.index = range(len(data))
        else:
            data.index = range(len(data))

        segment_timestamp_str = filename.replace('.csv', '').replace('segment_', '')
        try:
            segment_timestamp = datetime.strptime(segment_timestamp_str, '%Y-%m-%d_%H-%M-%S')
        except ValueError:
            try:
                segment_timestamp = datetime.strptime(segment_timestamp_str, '%Y%m%d_%H%M%S')
            except ValueError:
                segment_timestamp = datetime.now()

        output_timestamp = self.round_timestamp_to_15min_boundary(segment_timestamp)
        if verbose: print(f"🔄 Processing FFT segment {filename} -> Output: {output_timestamp}")

        for column_name in data.columns:
            if column_name == timestamp_col: continue
            column_data = data[column_name].dropna()
            if len(column_data) < 10: continue

            min_freq, max_freq = self.get_column_freq_range(column_name, mode_cfg)
            
            dominant_freq, dominant_amplitude = self._compute_fft(
                sampling_rate, column_data, min_freq, max_freq,
                filename, column_name, output_timestamp, save_plots, verbose, mode_code, batch_number
            )
            
            if dominant_freq is not None:
                if column_name not in current_segment_results:
                    current_segment_results[column_name] = {'frequency': {output_timestamp: dominant_freq}, 'amplitude': {output_timestamp: dominant_amplitude}}
                
        return output_timestamp, current_segment_results

    def save_fft_plot(self, column_name, freqs, magnitude, dominant_freq, dominant_amplitude,
                     segment_timestamp, min_freq, max_freq, mode_code=None, batch_number=None):
        """
        Save FFT plot for a column.

        Args:
            column_name: Name of the column
            freqs: Frequency values
            magnitude: Magnitude values
            dominant_freq: Dominant frequency
            dominant_amplitude: Dominant amplitude
            segment_timestamp: Timestamp of the segment
            min_freq: Minimum frequency
            max_freq: Maximum frequency
            mode_code: Mode code for filename
            batch_number: Batch number for filename
        """
        if not MATPLOTLIB_AVAILABLE:
            print(f"   WARNING: Cannot save plot for {column_name}: matplotlib not available")
            return
            
        try:
            plots_dir = os.path.join(self.in_dir, "plots")
            os.makedirs(plots_dir, exist_ok=True)

            # Create filename
            timestamp_str = segment_timestamp.strftime('%Y%m%d_%H%M%S')
            mode_suffix = f"_{mode_code}" if mode_code else ""
            batch_suffix = f"_batch{batch_number}" if batch_number else ""
            filename = f"fft_{column_name}_{timestamp_str}{mode_suffix}{batch_suffix}.png"
            filepath = os.path.join(plots_dir, filename)

            plt.figure(figsize=(10, 6))
            plt.plot(freqs, magnitude, 'b-', alpha=0.7)
            plt.plot(dominant_freq, dominant_amplitude, 'ro', markersize=8, label='.2f')

            plt.xlabel('Frequency (Hz)')
            plt.ylabel('Amplitude')
            plt.title(f'FFT Analysis: {column_name}\nSegment: {segment_timestamp.strftime("%Y-%m-%d %H:%M:%S")}')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.xlim(min_freq, max_freq)

            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()

            print(f"   📊 Saved plot: {filename}")

        except Exception as e:
            print(f"   ⚠️ Failed to save plot for {column_name}: {e}")

    def process_only_mode(self, control, modes_to_process, batch_number=None):
        """
        Process-only mode: Process existing files in local raw directory without any remote operations.
        This mode works ONLY with files already downloaded locally and does not make any FTP connections.

        Args:
            control: Control configuration dictionary
            modes_to_process: List of mode codes to process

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
        print(f"⚙️ PROCESS-ONLY MODE: Processing existing local files")

        # Get all CSV files from raw directory (including time-organized subdirectories)
        # NOTE: This mode works ONLY with locally existing files - no remote operations
        raw_dir = os.path.join(self.in_dir, "raw") + os.sep
        if not os.path.exists(raw_dir):
            print(f"❌ Raw directory not found: {raw_dir}")
            return False

        # Check if reprocess_all is enabled
        reprocess_all = control.get("reprocess_all", False)
        
        if not reprocess_all:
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
                print(f"❌ No CSV files found in raw directory")
                # Check if there are segment files to determine last processing state
                segment_dir = os.path.join(self.in_dir, "segment")
                if os.path.exists(segment_dir):
                    segment_files = [f for f in os.listdir(segment_dir) if f.endswith('.csv')]
                    if segment_files:
                        # Sort by timestamp and get the latest segment
                        segment_files.sort(key=lambda x: self.extract_timestamp_for_sorting(x), reverse=True)
                        last_segment = segment_files[0]
                        last_processed_time = self.extract_timestamp_for_sorting(last_segment)

                        # Initialize/update tracking based on last processed segment
                        tracking_file = os.path.join(self.in_dir, "process_tracking.txt")
                        try:
                            with open(tracking_file, "w") as f:
                                f.write(f"{last_processed_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                            print(f"📝 Updated process tracking from last segment: {last_processed_time.strftime('%Y-%m-%d %H:%M:%S')}")
                        except Exception as e:
                            print(f"⚠️ Failed to update process tracking: {e}")
                    else:
                        print(f"ℹ️ No segment files found either")
                else:
                    print(f"ℹ️ No segment directory found")
                return False

            # Remove duplicates (in case same filename exists in multiple subdirectories)
            all_raw_files = list(set(all_raw_files))

            # Set self.files to existing files for the interval-based logic
            self.files = all_raw_files

            # Use interval-based file selection WITH process tracking
            self.file_check_interval_based_with_tracking()

            if not self.filter_filenames:
                return "no_data"
            
            # Check if we have meaningful data (above minimum threshold)
            if len(self.filter_filenames) < self.min_files_threshold:
                print(f"❌ Insufficient data for processing")
                return False

        # Process the selected files
        try:
            segment_dir = os.path.join(self.in_dir, "segment")

            if reprocess_all:
                # When reprocessing all, check for existing segments first
                all_segments = [f for f in os.listdir(segment_dir) if f.endswith(".csv")] if os.path.exists(segment_dir) else []

                if all_segments:
                    print(f"🔄 REPROCESS_ALL mode: Processing all {len(all_segments)} existing segment files")

                    # Old output files are NOT removed - we overwrite/update existing timestamps in place
                    # This allows preserving data from segments that might not be reprocessed in this run (though reprocess_all implies all)
                    # and ensures safer operation.

                    print(f"🔄 REPROCESS_ALL mode: Batch processing {len(all_segments)} existing segment files")

                    for mode_code in modes_to_process:
                        mode_cfg = control.get("mode", {}).get(mode_code)
                        if not mode_cfg:
                            print(f"Skipping mode {mode_code}: no config found in control.json")
                            continue

                        output_a = f"output_a_{mode_code}.csv"
                        output_f = f"output_f_{mode_code}.csv"

                        print(f"=== Reprocessing mode {mode_code} (All Segments) ===")
                        df_raw, reports = self.psd_fft(
                            mode_cfg=mode_cfg,
                            output_a=output_a,
                            output_f=output_f,
                            save_plots=control.get("save_plots", False),
                            reprocess_all=True,
                            control=control,
                            mode_code=mode_code,
                            batch_number=batch_number
                        )
                else:
                    print(f"ℹ️ No existing segments found for reprocessing")
                    return "no_data"
            else:
                # Normal processing - merge the newly selected files first
                print("🔄 Process-only mode: Merging selected files...")
                merge_result = self.merge_files(preserve_existing=True, time_shift=control["time_shift"], reprocess_all=reprocess_all, control=control)

                if merge_result is None or merge_result[0] is None:
                    print("❌ Merge failed - aborting processing")
                    return False

                start_time, end_time = merge_result
                print(f"✅ Merged data from {start_time} to {end_time}")

                # Compute FFT per selected mode using column-specific band limits
                for mode_code in modes_to_process:
                    mode_cfg = control.get("mode", {}).get(mode_code)
                    if not mode_cfg:
                        print(f"Skipping mode {mode_code}: no config found in control.json")
                        continue

                    output_a = f"output_a_{mode_code}.csv"
                    output_f = f"output_f_{mode_code}.csv"

                    print(f"\n=== Processing mode {mode_code} ===")
                    df_raw, reports = self.psd_fft(
                        mode_cfg=mode_cfg,
                        output_a=output_a,
                        output_f=output_f,
                        save_plots=control.get("save_plots", False),
                        reprocess_all=reprocess_all,
                        control=control,
                        mode_code=mode_code,
                        batch_number=batch_number
                    )

            print(f"✅ Process-only mode completed successfully")
            return True

        except Exception as e:
            print(f"❌ Error in process-only mode: {e}")
            return False


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Standalone Process Module - Process FFT data from raw files')
    parser.add_argument('command', nargs='?', default=None, choices=['reprocess'], help='Command to run (e.g. reprocess)')
    parser.add_argument('--config', type=str, default='control.json',
                        help='Path to control.json file (default: control.json)')
    parser.add_argument('--start', type=str, help='Start time for reprocessing (YYYYMMDD or YYYY-MM-DD HH:MM:SS)')
    parser.add_argument('--end', type=str, help='End time for reprocessing (YYYYMMDD or YYYY-MM-DD HH:MM:SS)')

    args = parser.parse_args()

    # Load control settings
    try:
        with open(args.config, "r") as f:
            control = json.load(f)
        print(f"✅ Loaded configuration from {args.config}")
    except Exception as e:
        print(f"❌ Error loading {args.config}: {e}")
        exit(1)

    # Prepare modes to process from control.json, accepting ints or strings
    modes_to_process_raw = control.get("mode_to_process", [])
    modes_to_process = []
    for m in modes_to_process_raw:
        try:
            modes_to_process.append(f"{int(m):02d}")
        except Exception:
            modes_to_process.append(str(m))

    # Create Process instance
    process = Process(control["in_dir"], control["n_batches"], control["n_files"])
    

    print(f"⚙️ STANDALONE PROCESS MODE")
    print(f"   📂 Input directory: {process.in_dir}")
    print(f"   📦 Files per batch: {process.n_files}")
    print(f"   🔄 Batches: {process.file_batches}")
    print(f"   🎯 Modes to process: {modes_to_process}")

    print(f"⚙️ PROCESS MODE: Processing files based on reprocess_all setting")

    if args.command == 'reprocess':
        control['reprocess_all'] = True
        if args.start or args.end:
            def format_dt(dt_str, is_end=False):
                if not dt_str: return None
                if len(dt_str) == 8 and dt_str.isdigit():
                    return f"{dt_str[0:4]}-{dt_str[4:6]}-{dt_str[6:8]} {'23:59:59' if is_end else '00:00:00'}"
                elif len(dt_str) == 10 and '-' in dt_str:
                    return f"{dt_str} {'23:59:59' if is_end else '00:00:00'}"
                return dt_str
                
            control["reprocess_time_range"] = {
                "start": format_dt(args.start, is_end=False),
                "end": format_dt(args.end, is_end=True)
            }

    # Check if we should run in batch mode (controlled by n_batches > 0)
    n_batches = control.get("n_batches", 1)
    reprocess_all = control.get("reprocess_all", False)

    if reprocess_all:
        print("ℹ️ REPROCESS_ALL is enabled: Forcing single-batch execution to prevent looping")
        n_batches = 1

    if n_batches > 0:
        # Batch mode: process n_batches times
        print(f"📦 Batch mode: Processing {n_batches} batch(es)")
        batch_count = 0
        while batch_count < n_batches:
            print(f"\n=== Batch {batch_count + 1} of {n_batches} ===")
            result = process.process_only_mode(control, modes_to_process, batch_number=batch_count)
            
            if result is False:
                print("❌ Data stream appears to have stopped. Exiting process.")
                break
            elif result == "no_data":
                print("ℹ️ No more data to process")
                break
            elif result is True:
                print(f"✅ Batch {batch_count + 1} completed successfully")
                batch_count += 1

    else:
        # Infinite mode: keep processing until interrupted or no more data
        print(f"🔄 Infinite mode: Continuous processing until interrupted")
        batch_count = 0

        while True:
            print(f"\n=== Process Batch {batch_count + 1} ===")

            try:
                result = process.process_only_mode(control, modes_to_process, batch_number=batch_count)
                if result is False:
                    print("❌ Data stream appears to have stopped. Exiting process.")
                    break
                elif result == "no_data":
                    print("ℹ️ No new data to process, waiting...")
                    time.sleep(30)  # Wait before next check
                elif result is True:
                    print("✅ Process batch completed")
                    batch_count += 1

            except KeyboardInterrupt:
                print("👋 Exiting by user request (Ctrl+C)")
                break

    print(f"\n🎉 PROCESS completed!")
