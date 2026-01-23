import argparse
import glob
import json
import os
import re
from datetime import datetime

from scipy.signal import welch, find_peaks, detrend, butter, filtfilt, peak_widths
import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("WARNING: matplotlib not available - plotting disabled")


class Analyzer:
    """Phân tích CSV file theo cơ chế của process.py"""
    
    def __init__(self, config_file='control.json'):
        """
        Khởi tạo Analyzer với cấu hình từ control.json
        
        Args:
            config_file: Đường dẫn đến file control.json
        """
        self.config = None
        self.sampling_rate = 100  # Mặc định 100 Hz
        
        # Load configuration
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    self.config = json.load(f)
                print(f"✅ Đã tải cấu hình từ {config_file}")
                
                # Có thể thêm các tham số từ config nếu cần
                if 'sampling_rate' in self.config:
                    self.sampling_rate = self.config['sampling_rate']
            except Exception as e:
                print(f"⚠️ Không thể đọc {config_file}: {e}")
        else:
            print(f"ℹ️ Không tìm thấy {config_file}, sử dụng cấu hình mặc định")
    
    def get_timestamp_column_name(self):
        """Lấy tên cột timestamp từ config"""
        if self.config and "timestamp_column" in self.config:
            return self.config["timestamp_column"]
        return "Timestamp"  # Mặc định
    
    def get_column_freq_range(self, column_name, mode_cfg):
        """
        Xác định dải tần số cho một cột dựa trên mode configuration.
        
        Args:
            column_name: Tên cột
            mode_cfg: Mode configuration dictionary
            
        Returns:
            tuple: (min_freq, max_freq) in Hz
        """
        default_min = 0.1
        default_max = 50.0
        
        if not mode_cfg:
            return (default_min, default_max)
        
        # Kiểm tra pattern matching trong tên cột
        for pattern, freq_range in mode_cfg.items():
            if pattern in column_name:
                if isinstance(freq_range, list) and len(freq_range) == 2:
                    return (freq_range[0], freq_range[1])
                elif isinstance(freq_range, dict):
                    min_freq = freq_range.get("min", default_min)
                    max_freq = freq_range.get("max", default_max)
                    return (min_freq, max_freq)
        
        return (default_min, default_max)
    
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
            dict: {
                'vsi_rms': VSI RMS (mm/s),
                'vsi_method': 'VEL (high-pass >= 0.1 Hz)',
                'vsi_min_freq': vsi_min_freq
            }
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
        
        return {
            'vsi_rms': vsi_rms,
            'vsi_method': f'VEL (high-pass >= {vsi_min_freq} Hz)',
            'vsi_min_freq': vsi_min_freq
        }
    
    def calculate_vsi_star(self, Pxx, f, peak_freq):
        """
        Test 1: Tính VSI* = sqrt(PSD(fpeak)) để kiểm tra excitation thật
        
        Args:
            Pxx: Mảng PSD values
            f: Mảng frequency values
            peak_freq: Tần số peak (Hz)
            
        Returns:
            float: VSI* = sqrt(PSD(fpeak))
        """
        # Tìm index gần nhất với peak_freq
        idx = np.argmin(np.abs(f - peak_freq))
        psd_at_peak = Pxx[idx]
        # VSI* = sqrt(PSD) (đơn giản hóa, không tích phân)
        vsi_star = np.sqrt(psd_at_peak)
        return vsi_star
    
    def calculate_vsi_norm(self, Pxx, f, peak_freq):
        """
        Tính VSInorm = PSD(fpeak) / fpeak^2 (chuẩn hóa theo tần số)
        
        Args:
            Pxx: Mảng PSD values
            f: Mảng frequency values
            peak_freq: Tần số peak (Hz)
            
        Returns:
            float: VSInorm = PSD(fpeak) / fpeak^2
        """
        if peak_freq <= 0:
            return None
        
        # Tìm index gần nhất với peak_freq
        idx = np.argmin(np.abs(f - peak_freq))
        psd_at_peak = Pxx[idx]
        
        # VSInorm = PSD(fpeak) / fpeak^2
        vsi_norm = psd_at_peak / (peak_freq ** 2)
        return vsi_norm
    
    def calculate_vsi_tests(self, sig_raw, sig_clean, Pxx, f, peak_freq, sampling_rate):
        """
        Thực hiện các test kiểm tra VSI
        
        Args:
            sig_raw: Signal gốc (chưa filter)
            sig_clean: Signal đã được filter
            Pxx: Mảng PSD values
            f: Mảng frequency values
            peak_freq: Tần số peak (Hz)
            sampling_rate: Tần số lấy mẫu
            
        Returns:
            dict: Kết quả các test
        """
        tests = {}
        
        # Test 1: VSI* = sqrt(PSD(fpeak))
        vsi_star = self.calculate_vsi_star(Pxx, f, peak_freq)
        tests['vsi_star'] = vsi_star
        
        # Test 2: VSI với high-pass 0.1 Hz
        vsi_01hz = self.calculate_vsi_corrected(sig_clean, sampling_rate, vsi_min_freq=0.1)
        tests['vsi_01hz'] = vsi_01hz['vsi_rms']
        
        # Test 3: VSI với high-pass 0.05 Hz (để so sánh)
        vsi_005hz = self.calculate_vsi_corrected(sig_clean, sampling_rate, vsi_min_freq=0.05)
        tests['vsi_005hz'] = vsi_005hz['vsi_rms']
        
        # Tính VSInorm
        vsi_norm = self.calculate_vsi_norm(Pxx, f, peak_freq)
        tests['vsi_norm'] = vsi_norm
        
        # Tính tỷ lệ giảm VSI khi high-pass từ 0.05 -> 0.1 Hz
        if vsi_005hz['vsi_rms'] > 0:
            vsi_reduction_ratio = (vsi_005hz['vsi_rms'] - vsi_01hz['vsi_rms']) / vsi_005hz['vsi_rms'] * 100
            tests['vsi_reduction_pct'] = vsi_reduction_ratio
        else:
            tests['vsi_reduction_pct'] = 0
        
        # Đánh giá: Nếu VSI giảm > 30% khi high-pass 0.1 Hz -> có drift
        tests['has_drift'] = tests.get('vsi_reduction_pct', 0) > 30
        
        return tests
    
    def analyze_csv(self, csv_file, output_dir=None, mode_code="01", save_plots=True, 
                    use_improved_psd=True, compare_methods=False, prominence_db_min=6.0, 
                    snr_db_min=5.0, amplitude_median_factor=5.0, fwhm_min_bins=2):
        """
        Phân tích một file CSV theo cơ chế của process.py
        
        Logic chọn peak (Production mode):
        - Scan toàn bộ phổ (0.1 - 20 Hz) để tìm peaks với tiêu chí nghiêm ngặt
        - Prominence threshold: ≥6.0 dB (so với median PSD)
        - Height threshold: ≥5.0x median PSD
        - SNR threshold: ≥5.0 dB (so với local noise ±0.5 Hz)
        - FWHM minimum: ≥2 bins
        - Chọn peak có SNR cao nhất từ toàn bộ phổ (không giới hạn dải tần số)
        - Không scan toàn bộ phổ, không có fallback
        
        Args:
            csv_file: Đường dẫn đến file CSV cần phân tích
            output_dir: Thư mục output (mặc định: cùng thư mục với csv_file)
            mode_code: Mã mode để lấy cấu hình (mặc định: "01")
            save_plots: Có lưu plots không (mặc định: True)
            use_improved_psd: Sử dụng phương pháp PSD cải thiện (mặc định: True)
            compare_methods: So sánh cả phương pháp cũ và mới (mặc định: False, chỉ dùng khi test)
            prominence_db_min: Ngưỡng prominence tối thiểu trong dB (mặc định: 6.0)
            snr_db_min: Ngưỡng SNR tối thiểu trong dB (mặc định: 5.0)
            amplitude_median_factor: Hệ số amplitude so với median PSD (mặc định: 5.0)
            fwhm_min_bins: FWHM tối thiểu tính bằng bins (mặc định: 2.0)
            
        Returns:
            dict: Kết quả phân tích với frequency và amplitude cho mỗi cột
        """
        if not os.path.exists(csv_file):
            print(f"❌ Không tìm thấy file: {csv_file}")
            return None
        
        print(f"🔄 Đang phân tích file: {csv_file}")
        
        # Đọc CSV file
        try:
            # Thử đọc với skiprows nếu có config
            skip_rows = []
            if self.config and "skip_rows" in self.config:
                skip_rows = self.config["skip_rows"]
            
            if skip_rows:
                # Có skip_rows trong config, sử dụng nó
                print(f"📋 Sử dụng skip_rows từ config: {skip_rows}")
                data = pd.read_csv(csv_file, sep=',', engine="python", skiprows=skip_rows, on_bad_lines='skip')
            else:
                # Không có skip_rows trong config, đọc bình thường (dòng đầu là header)
                print(f"📋 Đọc CSV: dòng đầu tiên là tên cột")
                data = pd.read_csv(csv_file, sep=',', engine="python", on_bad_lines='skip')
        except Exception as e:
            print(f"⚠️ Lỗi đọc CSV: {e}")
            print(f"   Thử đọc lại với các phương pháp khác...")
            try:
                # Thử đọc với header=None để xem cấu trúc
                data = pd.read_csv(csv_file, sep=',', engine="python", on_bad_lines='skip', header=0)
            except Exception as e2:
                try:
                    # Thử đọc không có header
                    data = pd.read_csv(csv_file, sep=',', engine="python", on_bad_lines='skip', header=None)
                    print(f"⚠️ Đọc CSV không có header, sẽ tự động đặt tên cột")
                except Exception as e3:
                    print(f"❌ Không thể đọc file CSV: {e3}")
                    return None
        
        if data is None or data.empty:
            print(f"❌ File CSV rỗng hoặc không có dữ liệu")
            return None
        
        print(f"✅ Đã đọc {len(data)} dòng dữ liệu với {len(data.columns)} cột")
        
        # Xử lý cột đầu tiên có thể rỗng (do dấu phẩy đầu tiên trong CSV)
        if len(data.columns) > 0:
            first_col = data.columns[0]
            if first_col == '' or first_col.startswith('Unnamed'):
                print(f"⚠️ Phát hiện cột đầu tiên rỗng hoặc Unnamed: '{first_col}'")
                # Xóa cột rỗng này
                data = data.drop(columns=[first_col])
                print(f"   Đã xóa cột rỗng, còn lại {len(data.columns)} cột")
        
        print(f"📋 Danh sách các cột: {list(data.columns)}")
        
        # Xử lý timestamp column
        timestamp_col = self.get_timestamp_column_name()
        if timestamp_col in data.columns:
            data = data.set_index(timestamp_col)
        else:
            # Thử các tên cột timestamp phổ biến
            timestamp_candidates = ['Timestamp', 'timestamp', 'Time', 'time', 'Unnamed: 0']
            for candidate in timestamp_candidates:
                if candidate in data.columns:
                    data = data.set_index(candidate)
                    break
        
        # Xử lý timestamp index
        if len(data) > 0:
            try:
                data.index = pd.to_datetime(data.index, errors='coerce')
                data = data[data.index.notna()]
            except Exception:
                data.index = range(len(data))
        
        # Lấy mode configuration
        mode_cfg = None
        if self.config and "mode" in self.config:
            mode_cfg = self.config["mode"].get(mode_code)
        
        # Lấy attention patterns (giống process.py)
        attention_patterns = [str(p).lower() for p in self.config.get("mode_attention", [])] if self.config else []
        
        # In thông tin về attention patterns
        if attention_patterns:
            print(f"\n📋 Attention patterns từ config: {attention_patterns}")
            print(f"   Các cột chứa pattern này sẽ được xử lý bằng PSD")
            
            # Kiểm tra xem có cột nào match không
            matching_columns = []
            for col in data.columns:
                if col != timestamp_col:
                    for pattern in attention_patterns:
                        if pattern in str(col).lower():
                            matching_columns.append(col)
                            break
            
            if matching_columns:
                print(f"✅ Tìm thấy {len(matching_columns)} cột match: {matching_columns}")
            else:
                print(f"⚠️ KHÔNG tìm thấy cột nào match với attention patterns!")
                print(f"   Tất cả cột sẽ được xử lý bằng FFT")
        else:
            print(f"\n⚠️ Không có attention patterns trong config - tất cả cột sẽ dùng FFT")
        
        # Kết quả phân tích
        results = {}
        
        # Phân tích từng cột
        for column_name in data.columns:
            if column_name == timestamp_col:
                continue
            
            column_data = data[column_name].dropna()
            numeric_signal = pd.to_numeric(column_data, errors="coerce").dropna()
            
            if len(numeric_signal) < 10:
                print(f"   ⚠️ Cột {column_name}: Không đủ dữ liệu (< 10 điểm)")
                continue
            
            # Kiểm tra xem cột này có cần PSD không (attention columns)
            # Logic giống hệt process.py: any(p in column_name.lower() for p in attention_patterns)
            column_name_lower = str(column_name).lower()
            is_attention = any(p in column_name_lower for p in attention_patterns)
            
            if is_attention:
                matched_patterns = [p for p in attention_patterns if p in column_name_lower]
                print(f"   🔍 [{column_name}] → PSD (attention column, match: {matched_patterns})")
            else:
                if attention_patterns:
                    print(f"   📊 [{column_name}] → FFT (không match với {attention_patterns})")
                else:
                    print(f"   📊 [{column_name}] → FFT (standard)")
            
            chosen_freq = 0.0
            chosen_amp = 0.0
            
            if is_attention:
                # Sử dụng PSD Strategy cho attention columns
                try:
                    sig_raw = numeric_signal.to_numpy(dtype=float)
                    
                    # BƯỚC 1: PRE-PROCESSING
                    sig_detrended = detrend(sig_raw)
                    nyq = 0.5 * self.sampling_rate
                    actual_lowcut = 0.2
                    actual_highcut = min(20.0, nyq * 0.95)
                    
                    if len(sig_detrended) > 31:
                        b, a = butter(4, [actual_lowcut/nyq, actual_highcut/nyq], btype='band')
                        sig_clean = filtfilt(b, a, sig_detrended)
                    else:
                        sig_clean = sig_detrended
                    
                    # BƯỚC 2: TÍNH VSI (ĐÚNG CÁCH - không tích phân dưới 0.1 Hz)
                    vsi_result = self.calculate_vsi_corrected(sig_clean, self.sampling_rate, vsi_min_freq=0.1)
                    vsi_rms = vsi_result['vsi_rms']
                    vsi_method = vsi_result['vsi_method']
                    
                    # BƯỚC 3: PSD via Welch
                    nperseg = min(int(self.sampling_rate * 20), len(sig_clean))
                    f, Pxx = welch(sig_clean, fs=self.sampling_rate, nperseg=nperseg, 
                                   noverlap=int(nperseg * 0.75), window="hann", scaling="density")
                    
                    min_f_range, max_f_range = self.get_column_freq_range(column_name, mode_cfg)
                    
                    # BƯỚC 3.5: SCAN TOÀN BỘ PHỔ ĐỂ TÌM PEAKS
                    # Scan toàn bộ phổ, không giới hạn dải tần số
                    # Scan toàn bộ phổ (0.1 - actual_highcut)
                    valid_full_spectrum = (f >= 0.1) & (f <= actual_highcut)
                    f_v_full = f[valid_full_spectrum]
                    Pxx_v_full = Pxx[valid_full_spectrum]
                    
                    # Dùng toàn bộ phổ cho phân tích
                    f_v = f_v_full
                    Pxx_v = Pxx_v_full
                    
                    if len(f_v_full) > 0:
                        # BƯỚC 4: Peak Detection với các tiêu chí cải thiện
                        # Tính noise floor và median từ toàn bộ phổ
                        noise_floor = np.median(Pxx_v_full)
                        median_psd = noise_floor
                        
                        # Kết quả cho phương pháp chính và so sánh (nếu cần)
                        result_old_freq = None  # Old PSD - chỉ khi compare_methods
                        result_old_amp = None   # Old PSD - chỉ khi compare_methods
                        result_new = None       # Phương pháp chính - kết hợp SNR/frequency
                        peaks_old = []
                        peaks_new = []
                        peak_details_old = []
                        peak_details_new = []
                        
                        # Chạy phương pháp cũ CHỈ KHI compare_methods (để so sánh)
                        if compare_methods:
                            # PHƯƠNG PHÁP CŨ - TÌM PEAK TRONG TOÀN BỘ PHỔ
                            print(f"   📊 [CŨ] Phân tích {column_name}...")
                            print(f"      🔍 Scan toàn bộ phổ: 0.1 - {actual_highcut:.1f} Hz (không giới hạn dải tần số)")
                            
                            # Tìm peaks trong toàn bộ phổ
                            pid_c_old, _ = find_peaks(Pxx_v_full, prominence=noise_floor * 0.5, 
                                                      height=np.max(Pxx_v_full) * 0.01)
                            
                            for i in pid_c_old:
                                current_f = f_v_full[i]
                                mask_noise = (f_v_full >= current_f - 0.5) & (f_v_full <= current_f + 0.5)
                                local_noise = np.median(Pxx_v_full[mask_noise])
                                if local_noise > 0:
                                    snr_db = 10 * np.log10(Pxx_v_full[i] / local_noise)
                                    if snr_db >= 5.0:  # SNR threshold cũ
                                        peaks_old.append((current_f, Pxx_v_full[i], snr_db))
                                        peak_details_old.append({
                                            'freq': current_f,
                                            'amplitude': Pxx_v_full[i],
                                            'snr_db': snr_db,
                                            'prominence_db': None,  # Không tính cho phương pháp cũ
                                            'fwhm_hz': None,
                                            'fwhm_bins': None,
                                            'local_noise': local_noise
                                        })
                            
                            if peaks_old:
                                # Phương pháp cũ - sort theo frequency
                                peaks_old_freq = sorted(peaks_old, key=lambda x: x[0])
                                best_peak_old_freq = peaks_old_freq[0]
                                best_freq_old_freq = best_peak_old_freq[0]
                                
                                # Tìm details tương ứng
                                detail_old_freq = None
                                for detail in peak_details_old:
                                    if abs(detail['freq'] - best_freq_old_freq) < 1e-6:
                                        detail_old_freq = detail
                                        break
                                
                                result_old_freq = {
                                    'peak': best_peak_old_freq,
                                    'details': detail_old_freq,
                                    'all_peaks': peaks_old_freq,
                                    'all_details': peak_details_old,
                                    'method': 'old_freq'
                                }
                                print(f"   ✅ [CŨ-Freq] Tìm thấy {len(peaks_old)} peak(s), chọn: {best_freq_old_freq:.3f} Hz (sort theo freq)")
                                
                                # Phương pháp cũ - sort theo amplitude (chỉ khi compare_methods)
                                if compare_methods:
                                    peaks_old_amp = sorted(peaks_old, key=lambda x: x[1], reverse=True)
                                    best_peak_old_amp = peaks_old_amp[0]
                                    best_freq_old_amp = best_peak_old_amp[0]
                                    
                                    # Tìm details tương ứng với peak có amplitude cao nhất
                                    detail_old_amp = None
                                    for detail in peak_details_old:
                                        if abs(detail['freq'] - best_freq_old_amp) < 1e-6:
                                            detail_old_amp = detail
                                            break
                                    
                                    result_old_amp = {
                                        'peak': best_peak_old_amp,
                                        'details': detail_old_amp,
                                        'all_peaks': peaks_old_amp,
                                        'all_details': peak_details_old,
                                        'method': 'old_amp'
                                    }
                                    print(f"   ✅ [CŨ-Amp] Tìm thấy {len(peaks_old)} peak(s), chọn: {best_freq_old_amp:.3f} Hz (sort theo amp)")
                            
                        # PHƯƠNG PHÁP CHÍNH - TÌM PEAK TRONG TOÀN BỘ PHỔ, CHỌN SNR CAO NHẤT
                        # Chạy phương pháp chính (luôn luôn, trừ khi chỉ muốn so sánh phương pháp cũ)
                        if not compare_methods or use_improved_psd:
                            # PHƯƠNG PHÁP CHÍNH - TÌM PEAK TRONG TOÀN BỘ PHỔ
                            print(f"   📊 Phân tích {column_name}...")
                            print(f"      🔍 Scan toàn bộ phổ: 0.1 - {actual_highcut:.1f} Hz (không giới hạn dải tần số)")
                            
                            # Tính prominence threshold từ dB (phương án mới - nghiêm ngặt)
                            # prominence_db_min = 6 dB tương đương với tỷ lệ linear = 10^(6/10) ≈ 3.98
                            prominence_linear = 10 ** (prominence_db_min / 10.0)
                            prominence_threshold = median_psd * prominence_linear
                            
                            # Height threshold: so với median với factor
                            height_threshold = median_psd * amplitude_median_factor
                            
                            # Tìm peaks trong TOÀN BỘ PHỔ với prominence và height threshold nghiêm ngặt
                            pid_c_new, properties_new = find_peaks(Pxx_v_full, 
                                                                   prominence=prominence_threshold,
                                                                   height=height_threshold,
                                                                   width=1)  # Minimum width = 1 bin
                            
                            for i in pid_c_new:
                                current_f = f_v_full[i]
                                
                                # Tính prominence thực sự (dB) từ toàn bộ phổ
                                prominence_db = self.calculate_peak_prominence_db(Pxx_v_full, i)
                                
                                # Tính SNR cục bộ (±0.5 Hz) từ toàn bộ phổ
                                mask_noise = (f_v_full >= current_f - 0.5) & (f_v_full <= current_f + 0.5)
                                local_noise = np.median(Pxx_v_full[mask_noise])
                                
                                if local_noise > 0:
                                    snr_db = 10 * np.log10(Pxx_v_full[i] / local_noise)
                                    
                                    # Tính FWHM từ toàn bộ phổ
                                    fwhm = self.calculate_fwhm(Pxx_v_full, i, f_v_full)
                                    fwhm_bins = None
                                    if fwhm is not None and len(f_v_full) > 1:
                                        # Tính số bins tương đương
                                        freq_resolution = f_v_full[1] - f_v_full[0] if len(f_v_full) > 1 else 1.0
                                        fwhm_bins = fwhm / freq_resolution if freq_resolution > 0 else None
                                    
                                    # Kiểm tra tất cả các tiêu chí nghiêm ngặt
                                    passes_snr = snr_db >= snr_db_min
                                    passes_prominence = prominence_db is not None and prominence_db >= prominence_db_min
                                    passes_fwhm = fwhm_bins is None or fwhm_bins >= fwhm_min_bins
                                    
                                    if passes_snr and passes_prominence and passes_fwhm:
                                        peaks_new.append((current_f, Pxx_v_full[i], snr_db))
                                        peak_details_new.append({
                                            'freq': current_f,
                                            'amplitude': Pxx_v_full[i],
                                            'snr_db': snr_db,
                                            'prominence_db': prominence_db,
                                            'fwhm_hz': fwhm,
                                            'fwhm_bins': fwhm_bins,
                                            'local_noise': local_noise
                                        })
                            
                            if peaks_new:
                                # Chọn peak có SNR cao nhất từ toàn bộ phổ (không giới hạn dải tần số)
                                peaks_new.sort(key=lambda x: x[2], reverse=True)  # Sort theo SNR (giảm dần)
                                best_peak = peaks_new[0]
                                best_freq = best_peak[0]
                                best_snr = best_peak[2]
                                best_details = peak_details_new[0] if peak_details_new else None
                                
                                print(f"   ✅ Tìm thấy {len(peaks_new)} peak(s) trong toàn bộ phổ")
                                print(f"      Chọn: {best_freq:.3f} Hz (SNR cao nhất: {best_snr:.2f} dB)")
                                
                                result_new = {
                                    'peak': best_peak,
                                    'details': best_details,
                                    'all_peaks': peaks_new,
                                    'all_details': peak_details_new,
                                    'selection_method': "snr_highest_full_spectrum"
                                }
                                
                                if best_details:
                                    print(f"      SNR: {best_details['snr_db']:.2f} dB, "
                                          f"Prominence: {best_details['prominence_db']:.2f} dB")
                                    if best_details['fwhm_hz'] is not None:
                                        print(f"      FWHM: {best_details['fwhm_hz']:.4f} Hz ({best_details['fwhm_bins']:.1f} bins)")
                            else:
                                print(f"   ⚠️ Không tìm thấy peak hợp lệ trong toàn bộ phổ")
                                result_new = None
                        
                        # Chọn kết quả cuối cùng
                        if compare_methods:
                            # So sánh cả 3 phương pháp (đã được in ở trên)
                            # Sử dụng kết quả mới làm kết quả chính (để tương thích với code sau)
                            result = result_new if result_new else (result_old_freq if result_old_freq else result_old_amp)
                        else:
                            # Chỉ dùng phương pháp chính (kết hợp SNR/frequency)
                            result = result_new
                        
                        # Lưu kết quả
                        if result:
                            chosen_peak = result['peak']
                            chosen_details = result['details']
                            chosen_freq = float(chosen_peak[0])
                            chosen_amp = float(chosen_peak[1])
                            
                            # Tính các test VSI và VSInorm
                            vsi_tests = self.calculate_vsi_tests(
                                sig_raw, sig_clean, Pxx_v, f_v, chosen_freq, self.sampling_rate
                            )
                            
                            # Tính bandwidth (FWHM)
                            bandwidth = None
                            if chosen_details and chosen_details.get('fwhm_hz'):
                                bandwidth = chosen_details['fwhm_hz']
                            
                            # In kết quả với thông tin đầy đủ
                            print(f"   🎯 PSD {column_name}: {chosen_freq:.3f} Hz (VSI: {vsi_rms:.3f} mm/s, Method: {vsi_method})")
                            if bandwidth:
                                print(f"      📊 Bandwidth (FWHM): {bandwidth:.4f} Hz")
                            print(f"      📈 VSI* (Test 1): {vsi_tests['vsi_star']:.6e}")
                            print(f"      📉 VSInorm: {vsi_tests['vsi_norm']:.6e}")
                            print(f"      🔍 VSI Test: 0.05Hz={vsi_tests['vsi_005hz']:.3f} mm/s, 0.1Hz={vsi_tests['vsi_01hz']:.3f} mm/s")
                            if vsi_tests.get('has_drift'):
                                print(f"      ⚠️ CẢNH BÁO: Phát hiện drift (VSI giảm {vsi_tests['vsi_reduction_pct']:.1f}% khi high-pass 0.1 Hz)")
                            
                            # Lưu vào results với thông tin đầy đủ
                            results[column_name] = {
                                'frequency': chosen_freq,
                                'amplitude': chosen_amp,
                                'vsi_rms': vsi_rms,
                                'vsi_method': vsi_method,
                                'vsi_star': vsi_tests['vsi_star'],
                                'vsi_norm': vsi_tests['vsi_norm'],
                                'vsi_01hz': vsi_tests['vsi_01hz'],
                                'vsi_005hz': vsi_tests['vsi_005hz'],
                                'vsi_reduction_pct': vsi_tests.get('vsi_reduction_pct', 0),
                                'has_drift': vsi_tests.get('has_drift', False),
                                'bandwidth': bandwidth,
                                'snr_db': chosen_details.get('snr_db') if chosen_details else None,
                                'prominence_db': chosen_details.get('prominence_db') if chosen_details else None,
                                'fwhm_hz': chosen_details.get('fwhm_hz') if chosen_details else None,
                                'fwhm_bins': chosen_details.get('fwhm_bins') if chosen_details else None
                            }
                            
                            if save_plots and MATPLOTLIB_AVAILABLE:
                                # Plot cả 3 phương pháp nếu compare_methods (để so sánh)
                                # Sử dụng toàn bộ phổ cho plot
                                if compare_methods:
                                    self.save_psd_plot_comparison(
                                        column_name, f_v, Pxx_v, 
                                        result_old_freq, result_old_amp, result_new,
                                        csv_file, 0.1, actual_highcut, vsi_rms,
                                        mode_code, output_dir,
                                        prominence_db_min, snr_db_min, amplitude_median_factor, fwhm_min_bins
                                    )
                                else:
                                    # Plot phương pháp chính (production mode)
                                    self.save_psd_plot(
                                        column_name, f_v, Pxx_v, chosen_peak, 
                                        result['all_peaks'], csv_file, 0.1, 
                                        actual_highcut, vsi_rms, mode_code, output_dir, 
                                        chosen_details, method_type="combined"
                                    )
                except Exception as e:
                    print(f"   ⚠️ PSD failed cho {column_name}: {e}")
            
            else:
                # Sử dụng FFT cho non-attention columns
                try:
                    sig_fft = numeric_signal.to_numpy(dtype=float)
                    sig_fft = sig_fft - np.nanmean(sig_fft)
                    n = len(sig_fft)
                    fft_values = np.fft.fft(sig_fft)
                    freqs = np.fft.fftfreq(n, d=1/self.sampling_rate)[: n//2]
                    magnitude = np.abs(fft_values)[: n//2] / n
                    freqs = freqs[1:]
                    magnitude = magnitude[1:]
                    
                    minf, maxf = self.get_column_freq_range(column_name, mode_cfg)
                    mask = (freqs >= minf) & (freqs <= maxf)
                    if any(mask):
                        idx = np.argmax(magnitude[mask])
                        chosen_freq = float(freqs[mask][idx])
                        chosen_amp = float(magnitude[mask][idx])
                        
                        if save_plots and MATPLOTLIB_AVAILABLE:
                            output_timestamp = datetime.now()
                            self.save_fft_plot(column_name, freqs[mask], magnitude[mask], 
                                              chosen_freq, chosen_amp, output_timestamp, 
                                              minf, maxf, mode_code, output_dir)
                        
                        print(f"   📊 FFT {column_name}: {chosen_freq:.3f} Hz (amp: {chosen_amp:.6f})")
                except Exception as e:
                    print(f"   ⚠️ FFT failed cho {column_name}: {e}")
            
            # Lưu kết quả (chỉ nếu chưa có từ PSD)
            if column_name not in results:
                results[column_name] = {}
                results[column_name]['frequency'] = chosen_freq
                results[column_name]['amplitude'] = chosen_amp
        
        return results
    
    def save_psd_plot(self, column_name, f, Pxx, chosen_peak, peaks, filename, 
                     min_freq, max_freq, vsi_rms, mode_code=None, output_dir=None, 
                     peak_details=None, method_type="improved"):
        """Lưu PSD plot với tên file dễ hiểu hơn"""
        if not MATPLOTLIB_AVAILABLE:
            return
        
        try:
            if output_dir is None:
                output_dir = os.path.dirname(filename) if filename else "."
            
            # Tổ chức theo thư mục: plots/PSD/
            plots_dir = os.path.join(output_dir, "plots", "PSD")
            os.makedirs(plots_dir, exist_ok=True)
            
            # Tạo tên file dễ hiểu: ColumnName_Freq_Method_Timestamp.png
            base_name = os.path.splitext(os.path.basename(filename))[0]
            freq_str = f"{chosen_peak[0]:.3f}Hz" if chosen_peak else "no_peak"
            
            # Làm sạch tên cột (loại bỏ ký tự đặc biệt)
            clean_column = column_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
            
            # Tên file: ColumnName_Freq_Method_Mode_Timestamp.png
            timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
            mode_str = f"_mode{mode_code}" if mode_code else ""
            method_str = f"_{method_type}" if method_type else ""
            
            out_name = f"{clean_column}_{freq_str}{method_str}{mode_str}_{timestamp_str}.png"
            filepath = os.path.join(plots_dir, out_name)
            
            plt.figure(figsize=(10, 5))
            plt.semilogy(f, Pxx, label="PSD (Welch)", color='black', alpha=0.7)
            if peaks:
                plt.scatter([p[0] for p in peaks], [p[1] for p in peaks], 
                           marker='x', color='orange', label='Candidates')
            if chosen_peak:
                plt.scatter(chosen_peak[0], chosen_peak[1], color='red', s=100, 
                           edgecolors='black', label='Target Mode', zorder=5)
                plt.annotate(f"{chosen_peak[0]:.3f}Hz", (chosen_peak[0], chosen_peak[1]), 
                           textcoords="offset points", xytext=(0, 10), ha='center')
            
            title = f"PSD Analysis: {column_name}\nVSI: {vsi_rms:.3f} mm/s | File: {base_name}"
            if peak_details:
                title += f"\nSNR: {peak_details['snr_db']:.2f} dB | Prominence: {peak_details['prominence_db']:.2f} dB"
                if peak_details['fwhm_hz'] is not None:
                    title += f" | FWHM: {peak_details['fwhm_hz']:.4f} Hz"
            
            plt.title(title)
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("PSD (m/s2)^2/Hz")
            plt.grid(True, which='both', alpha=0.3)
            plt.legend()
            plt.xlim(min_freq, max_freq)
            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"   📊 Đã lưu PSD plot:")
            print(f"      📁 {filepath}")
            print(f"      📝 {out_name}")
        except Exception as e:
            print(f"   ⚠️ Không thể lưu PSD plot cho {column_name}: {e}")
    
    def save_psd_plot_comparison(self, column_name, f, Pxx, result_old_freq, result_old_amp, result_new,
                                filename, min_freq, max_freq, vsi_rms, mode_code=None, 
                                output_dir=None, prominence_db_min=6.0, snr_db_min=5.0,
                                amplitude_factor=5.0, fwhm_bins=2.0):
        """Lưu PSD plot so sánh cả 3 phương pháp với tên file dễ hiểu hơn"""
        if not MATPLOTLIB_AVAILABLE:
            return
        
        try:
            if output_dir is None:
                output_dir = os.path.dirname(filename) if filename else "."
            
            # Tổ chức theo thư mục: plots/PSD/Comparison/
            plots_dir = os.path.join(output_dir, "plots", "PSD", "Comparison")
            os.makedirs(plots_dir, exist_ok=True)
            
            # Tạo tên file dễ hiểu với frequency của cả 3 phương pháp
            base_name = os.path.splitext(os.path.basename(filename))[0]
            clean_column = column_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
            
            freq_old_freq = f"{result_old_freq['peak'][0]:.3f}Hz" if result_old_freq and result_old_freq['peak'] else "no_peak"
            freq_old_amp = f"{result_old_amp['peak'][0]:.3f}Hz" if result_old_amp and result_old_amp['peak'] else "no_peak"
            freq_new = f"{result_new['peak'][0]:.3f}Hz" if result_new and result_new['peak'] else "no_peak"
            
            timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
            mode_str = f"_mode{mode_code}" if mode_code else ""
            
            # Tên file: ColumnName_OldFreqFreq_OldFreqAmp_NewFreq_Comparison_Mode_Timestamp.png
            out_name = f"{clean_column}_OldFreq{freq_old_freq}_OldAmp{freq_old_amp}_New{freq_new}_Comparison{mode_str}_{timestamp_str}.png"
            filepath = os.path.join(plots_dir, out_name)
            
            # Tạo figure với 2 subplots
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
            
            # Subplot 1: PSD với cả 3 phương pháp
            ax1.semilogy(f, Pxx, label="PSD (Welch)", color='black', alpha=0.7, linewidth=1.5)
            
            # Vẽ peaks của phương pháp cũ - sort theo frequency
            if result_old_freq and result_old_freq['all_peaks']:
                old_freqs_freq = [p[0] for p in result_old_freq['all_peaks']]
                old_amps_freq = [p[1] for p in result_old_freq['all_peaks']]
                ax1.scatter(old_freqs_freq, old_amps_freq, marker='x', color='blue', s=100, 
                           label=f"CŨ-Freq: {len(old_freqs_freq)} peak(s)", zorder=4, linewidths=2)
                if result_old_freq['peak']:
                    ax1.scatter(result_old_freq['peak'][0], result_old_freq['peak'][1], 
                               color='blue', s=200, edgecolors='darkblue', 
                               marker='o', label='CŨ-Freq: Chọn', zorder=6, linewidths=2)
                    ax1.annotate(f"CŨ-F: {result_old_freq['peak'][0]:.3f}Hz", 
                               (result_old_freq['peak'][0], result_old_freq['peak'][1]), 
                               textcoords="offset points", xytext=(0, 20), ha='center',
                               fontsize=9, color='blue', weight='bold')
            
            # Vẽ peaks của phương pháp cũ - sort theo amplitude
            if result_old_amp and result_old_amp['all_peaks']:
                old_freqs_amp = [p[0] for p in result_old_amp['all_peaks']]
                old_amps_amp = [p[1] for p in result_old_amp['all_peaks']]
                ax1.scatter(old_freqs_amp, old_amps_amp, marker='s', color='cyan', s=80, 
                           label=f"CŨ-Amp: {len(old_freqs_amp)} peak(s)", zorder=4, linewidths=2, alpha=0.7)
                if result_old_amp['peak']:
                    ax1.scatter(result_old_amp['peak'][0], result_old_amp['peak'][1], 
                               color='cyan', s=200, edgecolors='darkcyan', 
                               marker='s', label='CŨ-Amp: Chọn', zorder=6, linewidths=2)
                    ax1.annotate(f"CŨ-A: {result_old_amp['peak'][0]:.3f}Hz", 
                               (result_old_amp['peak'][0], result_old_amp['peak'][1]), 
                               textcoords="offset points", xytext=(0, -25), ha='center',
                               fontsize=9, color='darkcyan', weight='bold')
            
            # Vẽ peaks của phương pháp mới
            if result_new and result_new['all_peaks']:
                new_freqs = [p[0] for p in result_new['all_peaks']]
                new_amps = [p[1] for p in result_new['all_peaks']]
                ax1.scatter(new_freqs, new_amps, marker='+', color='red', s=100, 
                           label=f"MỚI: {len(new_freqs)} peak(s)", zorder=5, linewidths=2)
                if result_new['peak']:
                    ax1.scatter(result_new['peak'][0], result_new['peak'][1], 
                               color='red', s=200, edgecolors='darkred', 
                               marker='o', label='MỚI: Chọn', zorder=6, linewidths=2)
                    ax1.annotate(f"MỚI: {result_new['peak'][0]:.3f}Hz", 
                               (result_new['peak'][0], result_new['peak'][1]), 
                               textcoords="offset points", xytext=(0, -35), ha='center',
                               fontsize=9, color='red', weight='bold')
            
            ax1.set_xlabel("Frequency (Hz)", fontsize=11)
            ax1.set_ylabel("PSD (m/s2)^2/Hz", fontsize=11)
            ax1.set_title(f"PSD Comparison: {column_name}\nVSI: {vsi_rms:.3f} mm/s | File: {base_name}", 
                         fontsize=12, weight='bold')
            ax1.grid(True, which='both', alpha=0.3)
            ax1.legend(loc='best', fontsize=9)
            ax1.set_xlim(min_freq, max_freq)
            
            # Subplot 2: So sánh chi tiết các metrics
            ax2.axis('off')
            comparison_text = "SO SÁNH CHI TIẾT (3 PHƯƠNG PHÁP):\n" + "="*60 + "\n\n"
            
            # Phương pháp cũ - sort theo frequency
            if result_old_freq and result_old_freq['peak']:
                comparison_text += "1. CŨ-Freq (sort theo frequency):\n"
                comparison_text += f"   Frequency: {result_old_freq['peak'][0]:.6f} Hz\n"
                comparison_text += f"   Amplitude: {result_old_freq['peak'][1]:.6e}\n"
                if result_old_freq['details']:
                    comparison_text += f"   SNR: {result_old_freq['details']['snr_db']:.2f} dB\n"
                comparison_text += f"   Số peaks: {len(result_old_freq['all_peaks'])}\n"
                comparison_text += "\n"
            
            # Phương pháp cũ - sort theo amplitude
            if result_old_amp and result_old_amp['peak']:
                comparison_text += "2. CŨ-Amp (sort theo amplitude):\n"
                comparison_text += f"   Frequency: {result_old_amp['peak'][0]:.6f} Hz\n"
                comparison_text += f"   Amplitude: {result_old_amp['peak'][1]:.6e}\n"
                if result_old_amp['details']:
                    comparison_text += f"   SNR: {result_old_amp['details']['snr_db']:.2f} dB\n"
                comparison_text += f"   Số peaks: {len(result_old_amp['all_peaks'])}\n"
                comparison_text += "\n"
            
            # Phương pháp mới
            if result_new and result_new['peak']:
                comparison_text += "3. MỚI (improved criteria):\n"
                comparison_text += f"   Frequency: {result_new['peak'][0]:.6f} Hz\n"
                comparison_text += f"   Amplitude: {result_new['peak'][1]:.6e}\n"
                if result_new['details']:
                    comparison_text += f"   SNR: {result_new['details']['snr_db']:.2f} dB\n"
                    comparison_text += f"   Prominence: {result_new['details']['prominence_db']:.2f} dB\n"
                    if result_new['details']['fwhm_hz']:
                        comparison_text += f"   FWHM: {result_new['details']['fwhm_hz']:.4f} Hz ({result_new['details']['fwhm_bins']:.1f} bins)\n"
                comparison_text += f"   Số peaks: {len(result_new['all_peaks'])}\n"
                comparison_text += "\n"
            
            # Tính chênh lệch giữa các phương pháp
            comparison_text += "CHÊNH LỆCH:\n"
            if result_old_freq and result_old_amp and result_old_freq['peak'] and result_old_amp['peak']:
                diff_old = abs(result_old_freq['peak'][0] - result_old_amp['peak'][0])
                comparison_text += f"  CŨ-Freq vs CŨ-Amp: {diff_old:.6f} Hz\n"
            if result_old_freq and result_new and result_old_freq['peak'] and result_new['peak']:
                diff_old_new = abs(result_old_freq['peak'][0] - result_new['peak'][0])
                comparison_text += f"  CŨ-Freq vs MỚI: {diff_old_new:.6f} Hz\n"
            if result_old_amp and result_new and result_old_amp['peak'] and result_new['peak']:
                diff_amp_new = abs(result_old_amp['peak'][0] - result_new['peak'][0])
                comparison_text += f"  CŨ-Amp vs MỚI: {diff_amp_new:.6f} Hz\n"
            
            comparison_text += "\n" + "="*50 + "\n"
            comparison_text += "THAM SỐ PHƯƠNG PHÁP MỚI:\n"
            comparison_text += f"  Prominence ≥ {prominence_db_min} dB\n"
            comparison_text += f"  SNR ≥ {snr_db_min} dB\n"
            comparison_text += f"  Amplitude ≥ {amplitude_factor}x median\n"
            comparison_text += f"  FWHM ≥ {fwhm_bins} bins\n"
            
            ax2.text(0.05, 0.95, comparison_text, transform=ax2.transAxes, 
                    fontsize=9, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"   📊 Đã lưu PSD comparison plot:")
            print(f"      📁 {filepath}")
            print(f"      📝 {out_name}")
        except Exception as e:
            print(f"   ⚠️ Không thể lưu PSD comparison plot cho {column_name}: {e}")
    
    def save_fft_plot(self, column_name, freqs, magnitude, dominant_freq, dominant_amplitude,
                     segment_timestamp, min_freq, max_freq, mode_code=None, output_dir=None):
        """Lưu FFT plot với tên file dễ hiểu hơn"""
        if not MATPLOTLIB_AVAILABLE:
            return
        
        try:
            if output_dir is None:
                output_dir = "."
            
            # Tổ chức theo thư mục: plots/FFT/
            plots_dir = os.path.join(output_dir, "plots", "FFT")
            os.makedirs(plots_dir, exist_ok=True)
            
            # Tạo tên file dễ hiểu: ColumnName_Freq_FFT_Mode_Timestamp.png
            clean_column = column_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
            freq_str = f"{dominant_freq:.3f}Hz"
            
            timestamp_str = segment_timestamp.strftime('%Y%m%d_%H%M%S')
            mode_str = f"_mode{mode_code}" if mode_code else ""
            
            filename = f"{clean_column}_{freq_str}_FFT{mode_str}_{timestamp_str}.png"
            filepath = os.path.join(plots_dir, filename)
            
            plt.figure(figsize=(10, 6))
            plt.plot(freqs, magnitude, 'b-', alpha=0.7)
            plt.plot(dominant_freq, dominant_amplitude, 'ro', markersize=8, label=f'{dominant_freq:.2f} Hz')
            
            plt.xlabel('Frequency (Hz)')
            plt.ylabel('Amplitude')
            plt.title(f'FFT Analysis: {column_name}\nTime: {segment_timestamp.strftime("%Y-%m-%d %H:%M:%S")}')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.xlim(min_freq, max_freq)
            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"   📊 Đã lưu FFT plot:")
            print(f"      📁 {filepath}")
            print(f"      📝 {filename}")
        except Exception as e:
            print(f"   ⚠️ Không thể lưu FFT plot cho {column_name}: {e}")
    
    def analyze_folder(self, folder_path, output_dir=None, mode_code="01", save_plots=True,
                      use_improved_psd=True, compare_methods=False, prominence_db_min=6.0,
                      snr_db_min=5.0, amplitude_median_factor=5.0, fwhm_min_bins=2,
                      save_combined_plot=True):
        """
        Phân tích tất cả CSV files trong một folder và vẽ tất cả PSD trong một biểu đồ
        
        Args:
            folder_path: Đường dẫn đến folder chứa CSV files
            output_dir: Thư mục output (mặc định: cùng thư mục với folder_path)
            mode_code: Mã mode để lấy cấu hình (mặc định: "01")
            save_plots: Có lưu plots riêng lẻ không (mặc định: True)
            use_improved_psd: Sử dụng phương pháp PSD cải thiện (mặc định: True)
            compare_methods: So sánh cả phương pháp cũ và mới (mặc định: False)
            prominence_db_min: Ngưỡng prominence tối thiểu trong dB (mặc định: 6.0)
            snr_db_min: Ngưỡng SNR tối thiểu trong dB (mặc định: 5.0)
            amplitude_median_factor: Hệ số amplitude so với median PSD (mặc định: 5.0)
            fwhm_min_bins: FWHM tối thiểu tính bằng bins (mặc định: 2.0)
            save_combined_plot: Có lưu biểu đồ kết hợp không (mặc định: True)
            
        Returns:
            dict: Kết quả phân tích tổng hợp cho tất cả files
        """
        if not os.path.exists(folder_path) or not os.path.isdir(folder_path):
            print(f"❌ Không tìm thấy folder: {folder_path}")
            return None
        
        # Tìm tất cả CSV files trong folder
        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        csv_files.sort()
        
        if not csv_files:
            print(f"⚠️ Không tìm thấy CSV files trong folder: {folder_path}")
            return None
        
        print(f"\n{'='*60}")
        print(f"📁 PHÂN TÍCH FOLDER MODE")
        print(f"{'='*60}")
        print(f"📂 Folder: {folder_path}")
        print(f"📄 Số lượng files: {len(csv_files)}")
        print(f"{'='*60}\n")
        
        # Xác định output directory
        if output_dir is None:
            output_dir = folder_path
        
        # Lưu trữ tất cả PSD data để vẽ biểu đồ kết hợp
        all_psd_data = []  # List of dicts: {'file': filename, 'column': col, 'f': f, 'Pxx': Pxx, 'peak': peak, 'vsi': vsi}
        all_results = {}  # Tổng hợp kết quả từ tất cả files
        
        # Phân tích từng file
        for idx, csv_file in enumerate(csv_files, 1):
            print(f"\n[{idx}/{len(csv_files)}] Đang phân tích: {os.path.basename(csv_file)}")
            
            # Phân tích file này (không lưu plots riêng lẻ nếu save_plots=False)
            results = self.analyze_csv(
                csv_file=csv_file,
                output_dir=output_dir if save_plots else None,
                mode_code=mode_code,
                save_plots=save_plots,
                use_improved_psd=use_improved_psd,
                compare_methods=compare_methods,
                prominence_db_min=prominence_db_min,
                snr_db_min=snr_db_min,
                amplitude_median_factor=amplitude_median_factor,
                fwhm_min_bins=fwhm_min_bins
            )
            
            if results:
                # Lưu kết quả với prefix là tên file
                file_basename = os.path.splitext(os.path.basename(csv_file))[0]
                for column_name, res in results.items():
                    key = f"{file_basename}_{column_name}"
                    all_results[key] = res
                
                # Thu thập PSD data từ file này (cần đọc lại để lấy f và Pxx)
                # Tạm thời lưu thông tin để vẽ sau
                all_psd_data.append({
                    'file': csv_file,
                    'file_basename': file_basename,
                    'results': results
                })
        
        # Vẽ biểu đồ kết hợp nếu có yêu cầu
        if save_combined_plot and all_psd_data and MATPLOTLIB_AVAILABLE:
            print(f"\n{'='*60}")
            print(f"📊 Đang tạo biểu đồ kết hợp...")
            print(f"{'='*60}")
            
            # Group PSD data theo column_name (thay vì theo file)
            # Structure: {column_name: [{'file': ..., 'file_basename': ..., 'timestamp': ..., 'f': ..., 'Pxx': ..., 'peak': ..., 'vsi': ...}, ...]}
            column_psd_data = {}
            
            # Cần tính lại PSD cho từng file để có f và Pxx
            for psd_info in all_psd_data:
                csv_file = psd_info['file']
                file_basename = psd_info['file_basename']
                
                # Cố gắng lấy timestamp từ filename (format: ..._YYYYMMDD_HHMMSS.csv hoặc tương tự)
                file_timestamp = None
                try:
                    # Thử parse timestamp từ filename
                    # Tìm pattern YYYYMMDD_HHMMSS hoặc YYYY-MM-DD_HH-MM-SS
                    timestamp_match = re.search(r'(\d{8}_\d{6}|\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', file_basename)
                    if timestamp_match:
                        ts_str = timestamp_match.group(1).replace('-', '')
                        file_timestamp = datetime.strptime(ts_str, '%Y%m%d_%H%M%S')
                    else:
                        # Fallback: dùng modification time của file
                        file_timestamp = datetime.fromtimestamp(os.path.getmtime(csv_file))
                except Exception:
                    # Fallback: dùng modification time của file
                    try:
                        file_timestamp = datetime.fromtimestamp(os.path.getmtime(csv_file))
                    except Exception:
                        file_timestamp = datetime.now()
                
                # Đọc lại file để tính PSD
                try:
                    skip_rows = []
                    if self.config and "skip_rows" in self.config:
                        skip_rows = self.config["skip_rows"]
                    
                    if skip_rows:
                        data = pd.read_csv(csv_file, sep=',', engine="python", skiprows=skip_rows, on_bad_lines='skip')
                    else:
                        data = pd.read_csv(csv_file, sep=',', engine="python", on_bad_lines='skip')
                    
                    timestamp_col = self.get_timestamp_column_name()
                    if timestamp_col not in data.columns:
                        timestamp_col = data.columns[0]
                    
                    # Lấy mode config
                    mode_cfg = None
                    if self.config and "modes" in self.config and mode_code in self.config["modes"]:
                        mode_cfg = self.config["modes"][mode_code]
                    
                    # Tính PSD cho mỗi cột
                    for column_name in data.columns:
                        if column_name == timestamp_col:
                            continue
                        
                        if column_name not in psd_info['results']:
                            continue
                        
                        sig_raw = data[column_name].values
                        sig_raw = sig_raw[~np.isnan(sig_raw)]
                        
                        if len(sig_raw) < 10:
                            continue
                        
                        # Pre-processing
                        sig_detrended = detrend(sig_raw)
                        nyq = 0.5 * self.sampling_rate
                        actual_highcut = min(20.0, nyq * 0.95)
                        
                        if len(sig_detrended) > 31:
                            b, a = butter(4, [0.2/nyq, actual_highcut/nyq], btype='band')
                            sig_clean = filtfilt(b, a, sig_detrended)
                        else:
                            sig_clean = sig_detrended
                        
                        # Tính VSI (đúng cách - không tích phân dưới 0.1 Hz)
                        vsi_result = self.calculate_vsi_corrected(sig_clean, self.sampling_rate, vsi_min_freq=0.1)
                        vsi_rms = vsi_result['vsi_rms']
                        
                        # PSD via Welch
                        nperseg = min(int(self.sampling_rate * 20), len(sig_clean))
                        f, Pxx = welch(sig_clean, fs=self.sampling_rate, nperseg=nperseg,
                                       noverlap=int(nperseg * 0.75), window="hann", scaling="density")
                        
                        # Filter toàn bộ phổ
                        valid_full_spectrum = (f >= 0.1) & (f <= actual_highcut)
                        f_v = f[valid_full_spectrum]
                        Pxx_v = Pxx[valid_full_spectrum]
                        
                        # Lấy peak từ results
                        result = psd_info['results'][column_name]
                        peak = None
                        peak_freq = None
                        if result and 'frequency' in result:
                            peak_freq = result['frequency']
                            # Tìm index gần nhất trong f_v
                            idx = np.argmin(np.abs(f_v - peak_freq))
                            peak = (f_v[idx], Pxx_v[idx])
                        
                        # Group theo column_name
                        if column_name not in column_psd_data:
                            column_psd_data[column_name] = []
                        
                        column_psd_data[column_name].append({
                            'file': csv_file,
                            'file_basename': file_basename,
                            'timestamp': file_timestamp,
                            'f': f_v,
                            'Pxx': Pxx_v,
                            'peak': peak,
                            'peak_freq': peak_freq,
                            'vsi': vsi_rms,
                            'result': result
                        })
                
                except Exception as e:
                    print(f"   ⚠️ Lỗi khi tính PSD cho {csv_file}: {e}")
                    continue
            
            # Vẽ biểu đồ kết hợp cho từng column
            self.save_combined_psd_plot(
                column_psd_data=column_psd_data,
                output_dir=output_dir,
                mode_code=mode_code
            )
        
        print(f"\n{'='*60}")
        print(f"✅ Hoàn thành phân tích folder")
        print(f"📊 Tổng số files đã phân tích: {len(csv_files)}")
        print(f"📈 Tổng số kết quả: {len(all_results)}")
        print(f"{'='*60}\n")
        
        return all_results
    
    def save_combined_psd_plot(self, column_psd_data, output_dir=None, mode_code="01"):
        """
        Vẽ biểu đồ kết hợp cho từng cột qua thời gian
        
        Args:
            column_psd_data: Dict {column_name: [{'file': ..., 'timestamp': ..., 'f': ..., 'Pxx': ..., 'peak': ...}, ...]}
            output_dir: Thư mục output
            mode_code: Mã mode
        """
        if not MATPLOTLIB_AVAILABLE:
            return
        
        try:
            if output_dir is None:
                output_dir = "."
            
            plots_dir = os.path.join(output_dir, "plots", "PSD", "Combined")
            os.makedirs(plots_dir, exist_ok=True)
            
            timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
            mode_str = f"_mode{mode_code}" if mode_code else ""
            
            # Vẽ một biểu đồ cho mỗi column
            for column_name, psd_list in column_psd_data.items():
                if not psd_list:
                    continue
                
                # Sắp xếp theo timestamp (thời gian)
                psd_list_sorted = sorted(psd_list, key=lambda x: x['timestamp'])
                
                # Tạo figure cho column này
                fig, ax = plt.subplots(figsize=(16, 10))
                
                # Màu sắc gradient theo thời gian (từ xanh đến đỏ)
                n_files = len(psd_list_sorted)
                colors = plt.cm.viridis(np.linspace(0, 1, n_files))
                markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 'x', '+']
                
                legend_entries = []
                
                for idx, psd_data in enumerate(psd_list_sorted):
                    file_basename = psd_data['file_basename']
                    timestamp = psd_data['timestamp']
                    f = psd_data['f']
                    Pxx = psd_data['Pxx']
                    peak = psd_data.get('peak')
                    peak_freq = psd_data.get('peak_freq')
                    vsi = psd_data.get('vsi', 0)
                    
                    color = colors[idx]
                    marker = markers[idx % len(markers)]
                    
                    # Label cho legend: timestamp + filename
                    timestamp_label = timestamp.strftime('%Y-%m-%d %H:%M:%S')
                    label = f"{timestamp_label}"
                    if len(file_basename) < 30:
                        label += f" ({file_basename})"
                    
                    # Vẽ PSD line
                    line = ax.semilogy(f, Pxx, alpha=0.7, linewidth=1.5, 
                                      color=color, label=label)[0]
                    legend_entries.append(line)
                    
                    # Vẽ peak nếu có
                    if peak:
                        ax.scatter(peak[0], peak[1], color=color, s=150,
                                 marker=marker, edgecolors='black', 
                                 linewidths=1.5, zorder=5, alpha=0.9)
                        
                        # Annotation cho peak với timestamp ngắn
                        ts_short = timestamp.strftime('%H:%M:%S')
                        ax.annotate(f"{peak_freq:.3f}Hz\n{ts_short}", 
                                   (peak[0], peak[1]),
                                   textcoords="offset points", xytext=(0, 10),
                                   ha='center', fontsize=7, color=color, weight='bold',
                                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                           edgecolor=color, alpha=0.8))
                
                # Format x-axis
                ax.set_xlabel("Frequency (Hz)", fontsize=12)
                ax.set_ylabel("PSD (m/s²)²/Hz", fontsize=12)
                
                # Title với thông tin về số lượng files và thời gian
                time_range = ""
                if len(psd_list_sorted) > 1:
                    first_time = psd_list_sorted[0]['timestamp']
                    last_time = psd_list_sorted[-1]['timestamp']
                    time_range = f" ({first_time.strftime('%Y-%m-%d %H:%M')} - {last_time.strftime('%H:%M')})"
                
                ax.set_title(f"Combined PSD Analysis: {column_name}\n{n_files} files{time_range} | Mode: {mode_code}", 
                            fontsize=14, weight='bold')
                ax.grid(True, which='both', alpha=0.3)
                ax.set_xlim(0.1, 20)
                
                # Legend với nhiều cột
                ncol = max(1, min(2, n_files // 15 + 1))
                ax.legend(handles=legend_entries, loc='upper right', fontsize=7, 
                         ncol=ncol, framealpha=0.9)
                
                plt.tight_layout()
                
                # Lưu file cho column này
                clean_column = column_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
                filename = f"{clean_column}_Combined{mode_str}_{timestamp_str}.png"
                filepath = os.path.join(plots_dir, filename)
                
                plt.savefig(filepath, dpi=150, bbox_inches='tight')
                plt.close()
                
                print(f"   ✅ Đã lưu biểu đồ kết hợp cho {column_name}:")
                print(f"      📁 {filepath}")
                print(f"      📝 {filename} ({n_files} files)")
            
        except Exception as e:
            print(f"   ⚠️ Không thể lưu biểu đồ kết hợp: {e}")
            import traceback
            traceback.print_exc()
    
    def save_results_to_csv(self, results, output_dir=None, mode_code="01"):
        """
        Lưu kết quả phân tích ra CSV files
        
        Args:
            results: Dictionary chứa kết quả phân tích
            output_dir: Thư mục output
            mode_code: Mã mode
        """
        if not results:
            print("⚠️ Không có kết quả để lưu")
            return
        
        if output_dir is None:
            output_dir = "."
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Tạo timestamp cho output
        output_timestamp = datetime.now()
        
        # Tạo DataFrame cho frequency và amplitude
        freq_data = {}
        amp_data = {}
        
        for column_name, res in results.items():
            freq_data[f"{column_name}_freq"] = [res['frequency']]
            amp_data[f"{column_name}_amp"] = [res['amplitude']]
        
        freq_df = pd.DataFrame(freq_data, index=[output_timestamp])
        amp_df = pd.DataFrame(amp_data, index=[output_timestamp])
        
        # Lưu ra CSV
        output_a = os.path.join(output_dir, f"output_a_{mode_code}.csv")
        output_f = os.path.join(output_dir, f"output_f_{mode_code}.csv")
        
        # Merge với file hiện có nếu có
        if os.path.exists(output_f):
            try:
                existing_f = pd.read_csv(output_f, index_col=0)
                existing_f.index = pd.to_datetime(existing_f.index)
                freq_df = pd.concat([existing_f, freq_df])
                freq_df = freq_df[~freq_df.index.duplicated(keep='last')]
                freq_df = freq_df.sort_index()
            except Exception as e:
                print(f"⚠️ Không thể merge với file frequency hiện có: {e}")
        
        if os.path.exists(output_a):
            try:
                existing_a = pd.read_csv(output_a, index_col=0)
                existing_a.index = pd.to_datetime(existing_a.index)
                amp_df = pd.concat([existing_a, amp_df])
                amp_df = amp_df[~amp_df.index.duplicated(keep='last')]
                amp_df = amp_df.sort_index()
            except Exception as e:
                print(f"⚠️ Không thể merge với file amplitude hiện có: {e}")
        
        freq_df.to_csv(output_f)
        amp_df.to_csv(output_a)
        
        print(f"✅ Đã lưu kết quả:")
        print(f"   📄 Frequency: {output_f}")
        print(f"   📄 Amplitude: {output_a}")


def main():
    """Hàm main để chạy từ command line"""
    parser = argparse.ArgumentParser(description='Phân tích CSV file theo cơ chế của process.py')
    parser.add_argument('csv_file', type=str, nargs='?', default=None,
                       help='Đường dẫn đến file CSV cần phân tích (bỏ qua nếu dùng --folder)')
    parser.add_argument('--folder', type=str, default=None,
                       help='Đường dẫn đến folder chứa CSV files (mode xử lý toàn bộ folder)')
    parser.add_argument('--config', type=str, default='control.json',
                       help='Đường dẫn đến file control.json (mặc định: control.json)')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Thư mục output (mặc định: cùng thư mục với csv_file hoặc folder)')
    parser.add_argument('--mode', type=str, default='01',
                       help='Mã mode để lấy cấu hình (mặc định: 01)')
    parser.add_argument('--no-plots', action='store_true',
                       help='Không lưu plots riêng lẻ (vẫn lưu biểu đồ kết hợp nếu dùng --folder)')
    parser.add_argument('--no-combined-plot', action='store_true',
                       help='Không lưu biểu đồ kết hợp (chỉ khi dùng --folder)')
    parser.add_argument('--no-save', action='store_true',
                       help='Không lưu kết quả ra CSV, chỉ in ra màn hình')
    parser.add_argument('--use-old-psd', action='store_true',
                       help='Sử dụng phương pháp PSD cũ (để so sánh)')
    parser.add_argument('--compare', action='store_true',
                       help='So sánh cả 2 phương pháp cũ và mới (plot cả 2 kết quả)')
    parser.add_argument('--prominence-db', type=float, default=6.0,
                       help='Ngưỡng prominence tối thiểu (dB) (mặc định: 6.0)')
    parser.add_argument('--snr-db', type=float, default=5.0,
                       help='Ngưỡng SNR tối thiểu (dB) (mặc định: 5.0)')
    parser.add_argument('--amplitude-factor', type=float, default=5.0,
                       help='Hệ số amplitude so với median (mặc định: 5.0)')
    parser.add_argument('--fwhm-bins', type=float, default=2.0,
                       help='FWHM tối thiểu (bins) (mặc định: 2.0)')
    
    args = parser.parse_args()
    
    # Kiểm tra arguments
    if not args.folder and not args.csv_file:
        parser.error("Phải cung cấp csv_file hoặc --folder")
    
    if args.folder and args.csv_file:
        print("⚠️ Cả csv_file và --folder đều được cung cấp, sẽ sử dụng --folder mode")
    
    # Tạo Analyzer
    analyzer = Analyzer(config_file=args.config)
    
    # Xác định output directory
    if args.output_dir is None:
        if args.folder:
            args.output_dir = os.path.abspath(args.folder)
        elif args.csv_file:
            args.output_dir = os.path.dirname(os.path.abspath(args.csv_file))
        else:
            args.output_dir = "."
        if not args.output_dir:
            args.output_dir = "."
    
    # In thông tin về phương pháp phân tích
    print("\n" + "="*60)
    print("⚙️ CẤU HÌNH PHÂN TÍCH PSD:")
    print("="*60)
    if args.compare:
        print("📌 Chế độ: SO SÁNH (TEST MODE)")
        print("   - Sẽ chạy cả phương pháp cũ và mới để so sánh")
        print("   - Plot cả 2 kết quả để so sánh")
        print("\n   Phương pháp CŨ:")
        print("     - Prominence: noise_floor * 0.5 (≈1.76 dB)")
        print("     - Height: max(Pxx) * 0.01")
        print("     - SNR threshold: ≥5.0 dB")
        print("     - Không kiểm tra FWHM")
        print("\n   Phương pháp CHÍNH (Production):")
        print(f"     - Prominence threshold: ≥{args.prominence_db} dB")
        print(f"     - SNR threshold: ≥{args.snr_db} dB")
        print(f"     - Amplitude factor: ≥{args.amplitude_factor}x median")
        print(f"     - FWHM minimum: ≥{args.fwhm_bins} bins")
        print("     - Logic chọn peak: SNR cao nhất từ toàn bộ phổ (không giới hạn dải tần số)")
    elif args.use_old_psd:
        print("📌 Phương pháp: CŨ (DEPRECATED)")
        print("   - Prominence: noise_floor * 0.5 (≈1.76 dB)")
        print("   - Height: max(Pxx) * 0.01")
        print("   - SNR threshold: ≥5.0 dB")
        print("   - Không kiểm tra FWHM")
        print("   ⚠️ Khuyến nghị: Sử dụng phương pháp mới (mặc định)")
    else:
        print("📌 Phương pháp: PRODUCTION (Improved)")
        print(f"   - Prominence threshold: ≥{args.prominence_db} dB (so với median PSD)")
        print(f"   - SNR threshold: ≥{args.snr_db} dB (so với local noise ±0.5 Hz)")
        print(f"   - Amplitude factor: ≥{args.amplitude_factor}x median")
        print(f"   - FWHM minimum: ≥{args.fwhm_bins} bins")
        print("   - Logic chọn peak:")
        print("     • Scan toàn bộ phổ (0.1 - 20 Hz) để tìm peaks")
        print("     • Chọn peak có SNR cao nhất từ toàn bộ phổ")
        print("     • Không giới hạn dải tần số")
        print("     • Kiểm tra cả 3 tiêu chí: SNR, Prominence, FWHM")
    print("="*60 + "\n")
    
    # Phân tích CSV hoặc Folder
    if args.folder:
        # Mode xử lý toàn bộ folder
        results = analyzer.analyze_folder(
            folder_path=args.folder,
            output_dir=args.output_dir,
            mode_code=args.mode,
            save_plots=not args.no_plots,
            use_improved_psd=not args.use_old_psd,
            compare_methods=args.compare,
            prominence_db_min=args.prominence_db,
            snr_db_min=args.snr_db,
            amplitude_median_factor=args.amplitude_factor,
            fwhm_min_bins=args.fwhm_bins,
            save_combined_plot=not args.no_combined_plot
        )
    else:
        # Mode xử lý single file
        results = analyzer.analyze_csv(
            csv_file=args.csv_file,
            output_dir=args.output_dir,
            mode_code=args.mode,
            save_plots=not args.no_plots,
            use_improved_psd=not args.use_old_psd,
            compare_methods=args.compare,
            prominence_db_min=args.prominence_db,
            snr_db_min=args.snr_db,
            amplitude_median_factor=args.amplitude_factor,
            fwhm_min_bins=args.fwhm_bins
        )
    
    if results:
        print("\n" + "="*60)
        print("📊 KẾT QUẢ PHÂN TÍCH:")
        print("="*60)
        for column_name, res in results.items():
            print(f"\n{column_name}:")
            print(f"  Frequency: {res['frequency']:.6f} Hz")
            print(f"  Amplitude: {res['amplitude']:.6f}")
        print("="*60)
        
        # Lưu kết quả ra CSV nếu không có flag --no-save
        if not args.no_save:
            analyzer.save_results_to_csv(results, args.output_dir, args.mode)
    else:
        print("❌ Không có kết quả phân tích")


if __name__ == "__main__":
    main()
