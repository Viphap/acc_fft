from datetime import timedelta
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ftplib import FTP
import paho.mqtt.client as mqtt
import json

class FFT:
  def __init__(self, in_dir, file_batches=1):
    self.in_dir = in_dir
    self.file_batches = file_batches  # Number of batches of 30 files to fetch (None for infinite)
    os.makedirs(in_dir + 'data', exist_ok=True)
    self.filter_filenames = []
    
  def file_check(self):
    path = self.in_dir + 'tracking.txt'
    if not os.path.exists(path):
      with open(path, 'w') as f:
        f.write('')
        f.close()
    with open(path, 'r') as f:
      latest_merged_files = f.readline().strip()
      
      # If tracking file is empty, process all files (first run - fetch everything)
      if not latest_merged_files:
        self.filter_filenames = [self.in_dir + 'data/' + f for f in self.files]
      else:
        # Get files newer than the last tracked file
        newer_files = [self.in_dir + 'data/' + f for f in self.files if f > latest_merged_files]
        
        # If file_batches is None, fetch all newer files (infinite batch)
        if self.file_batches is None:
          self.filter_filenames = newer_files
        else:
          self.filter_filenames = newer_files[:30 * self.file_batches]

  def ftp_fetch(self, credentials: list):
    host, port, user, passwd, directory = credentials

    # Connect to FTP
    ftp = FTP()
    ftp.connect(host, int(port))
    ftp.login(user=user, passwd=passwd)
    ftp.cwd(directory)

    # Get file list and check which files to download
    self.files = ftp.nlst()
    self.file_check()  # This must set self.filter_filenames

    # Download filtered files
    for filename in self.filter_filenames:
      with open(filename, 'wb') as f:
        ftp.retrbinary(f'RETR {os.path.split(filename)[-1]}', f.write)

    # Only update tracking file if there are files to process
    if self.filter_filenames:
      with open(self.in_dir + '/tracking.txt', 'w') as f:
        f.write(f'{os.path.split(self.filter_filenames[-1])[-1]}\n')
        f.close()

    ftp.quit()
    print(f"Downloaded {len(self.filter_filenames)} new file(s) to 'data/' folder.")


  def merge_files(self, segment_size, preserve_existing=True):
    segment_dir = self.in_dir + 'segment'
    os.makedirs(segment_dir, exist_ok=True)
    
    # Only delete existing segment files if preserve_existing is False
    if not preserve_existing and os.path.exists(segment_dir):
      for file in os.listdir(segment_dir):
        if file.endswith('.csv'):
          os.remove(os.path.join(segment_dir, file))
      print(f"Cleaned up existing segment files in {segment_dir}")
    elif preserve_existing and os.path.exists(segment_dir):
      existing_files = [f for f in os.listdir(segment_dir) if f.endswith('.csv')]
      if existing_files:
        print(f"Preserving {len(existing_files)} existing segment files in {segment_dir}")

    for i in range(0, len(self.filter_filenames), segment_size):
      segment_files = self.filter_filenames[i : i+segment_size]
      print(f"Processing segment {i//segment_size + 1}: {segment_files[0]} to {segment_files[-1]}")

      # Read and concatenate the files in the current segment
      segment_data_list = []
      for file in segment_files:
        try:
          # Load CSV file, skip first header row, and drop the unit row
          data = pd.read_csv(file, skiprows=1, engine='python')
          try:
            data = data.drop(index='[%Y-%m-%d %H:%M:%S]')
          except:
            data = data.drop(index='["%Y-%m-%d %H:%M:%S"]')
          segment_data_list.append(data)
        except Exception as e:
          print(f"Error reading file {file}: {e}")
          continue  # Skip to the next file if there's an error

      if segment_data_list:  # Only process if there's data to concatenate
        concatenated_segment = pd.concat(segment_data_list)

        # Extract timestamps from the first and last rows of the segment
        try:
          start_time = concatenated_segment.index[0].replace(' ', '_').replace(':', '-')
          end_time = concatenated_segment.index[-1].replace(' ', '_').replace(':', '-')
        except Exception as e:
          print(f"Error extracting timestamps: {e}")
          start_time = f'segment_{i}'
          end_time = f'segment_{i+segment_size}'

        # Create the output filename
        output_filename = f'{end_time}.csv'
        output_filepath = os.path.join(self.in_dir + 'segment', output_filename)

        # Save to file immediately
        concatenated_segment.to_csv(output_filepath, index=True)
        print(f"Saved segment to {output_filepath}")
      else:
        print(f"No valid data found for segment starting with {segment_files[0]}.")

      # Update tracking file with the last processed file in this segment
      with open(self.in_dir + '/tracking.txt', 'w') as f:
        f.write(f'{os.path.split(segment_files[-1])[-1]}\n')
        f.close()

    # Clean up downloaded files
    for file in self.filter_filenames:
      os.unlink(file)

  def compute_fft(self, sampling_rate=100, freq_min=0.5, freq_max=1.0, output_a="output_a.csv", output_f="output_f.csv", save_plots=True, reprocess_all=False):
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
    segment_dir = self.in_dir + 'segment'
    
    if not os.path.exists(segment_dir):
      print("No segment directory found. Run merge_files() first.")
      return None
    
    # Get all CSV files in segment directory
    all_csv_files = [f for f in os.listdir(segment_dir) if f.endswith(".csv")]
    all_csv_files.sort()
    
    if not all_csv_files:
      print("No CSV files found in segment directory.")
      return None
    
    # If reprocessing all data, clear existing output files
    if reprocess_all:
      if os.path.exists(output_a):
        os.remove(output_a)
      if os.path.exists(output_f):
        os.remove(output_f)
      print("Cleared existing output files for reprocessing")
    
    # Initialize a dictionary to store the results
    fft_results = {}
    
    print(f"Processing {len(all_csv_files)} segment files for FFT analysis...")
    
    # Process each CSV file
    for filename in all_csv_files:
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
        numeric_signal = pd.to_numeric(data[column], errors='coerce').dropna()
        
        if len(numeric_signal) == 0:
          print(f"   ⛔ Skipping column '{column}' (no valid numeric data).")
          continue
        
        signal = numeric_signal.values
        detrended_signal = signal - np.mean(signal)
        
        n = len(detrended_signal)
        fft_result = np.fft.fft(detrended_signal)
        freq = np.fft.fftfreq(n, d=1 / sampling_rate)[:n // 2]
        
        amplitudes = np.abs(fft_result)[:n // 2] / n
        
        # Filter frequencies and corresponding amplitudes between freq_min and freq_max
        # Only apply frequency filtering to specific columns
        if 'SC' in column or 'HL_var_1' in column or 'HL_var_2' in column:
          mask = (freq >= freq_min) & (freq <= freq_max)
          filtered_freq = freq[mask]
          filtered_amplitudes = amplitudes[mask]
        else:
          # For other columns, use full frequency range
          filtered_freq = freq
          filtered_amplitudes = amplitudes
        
        # Find the maximum amplitude and its corresponding frequency in the filtered range
        if len(filtered_amplitudes) > 0:
          max_amplitude_idx = np.argmax(filtered_amplitudes)
          max_frequency = filtered_freq[max_amplitude_idx]
          max_amplitude = filtered_amplitudes[max_amplitude_idx]
        
        fft_results[filename][column + '_freq'] = max_frequency
        fft_results[filename][column + '_amp'] = max_amplitude
        valid_column_count += 1
        
        # Create and save plot if requested
        if save_plots and len(filtered_amplitudes) > 0:
          # Create plots directory if it doesn't exist
          plots_dir = os.path.join(self.in_dir, 'plots')
          os.makedirs(plots_dir, exist_ok=True)
          
          # Create plot filename (remove .csv extension and clean up)
          plot_filename = filename.replace('.csv', '').replace(' ', '_').replace(':', '-')
          plot_path = os.path.join(plots_dir, f'fft_{plot_filename}_{column}.png')
          
          # Create the plot
          plt.figure(figsize=(12, 6))
          plt.plot(filtered_freq, filtered_amplitudes, 'b-', linewidth=2)
          plt.axvline(x=max_frequency, color='red', linestyle='--', 
                     label=f'Max Frequency: {max_frequency:.4f} Hz')
          plt.title(f'FFT Analysis: {column} in {filename}\n'
                   f'Max Frequency: {max_frequency:.4f} Hz, Amplitude: {max_amplitude:.4f}')
          plt.xlabel('Frequency (Hz)')
          plt.ylabel('Amplitude')
          plt.grid(True, alpha=0.3)
          plt.legend()
          # Only limit x-axis for specific columns
          if 'SC' in column or 'HL_var_1' in column or 'HL_var_2' in column:
            plt.xlim(freq_min, freq_max)
          
          # Save plot
          plt.savefig(plot_path, dpi=300, bbox_inches='tight')
          plt.close()  # Close to free memory
          
          print(f"   📊 Plot saved: {plot_path}")
      
      print(f"   ✅ Processed {valid_column_count} valid columns")
    
    # Create DataFrames for frequencies and amplitudes
    df = pd.DataFrame.from_dict(fft_results, orient='index')  # index = filenames
    df.index.name = 'Timestamp'
    
    # Clean up index names (remove '.csv' and replace '_' with '/' and '-' with ':')
    df.index = pd.to_datetime(df.index.str.replace('.csv', '', regex=False).str.replace('_', ' '), format='%Y-%m-%d %H-%M-%S').strftime('%Y-%m-%d %H:%M:%S')
    
    # Separate frequencies and amplitudes
    freq_columns = [col for col in df.columns if col.endswith('_freq')]
    amp_columns = [col for col in df.columns if col.endswith('_amp')]
    
    df_freq = df[freq_columns] if freq_columns else pd.DataFrame()
    df_amp = df[amp_columns] if amp_columns else pd.DataFrame()
    
    # Display the results
    print("\nFFT Analysis Results:")
    print("Frequencies:")
    print(df_freq.head())
    print("\nAmplitudes:")
    print(df_amp.head())
    
    # Append results to output files
    if not df_freq.empty:
      # Clean up column names (remove _freq suffix)
      df_freq_clean = df_freq.copy()
      df_freq_clean.columns = [col.replace('_freq', '') for col in df_freq_clean.columns]
      
      # Check if output_f file exists to determine if we should write header
      header_f = not os.path.exists(output_f)
      df_freq_clean.to_csv(output_f, mode='a', header=header_f)
      print(f"Frequencies appended to: {output_f}")
    
    if not df_amp.empty:
      # Clean up column names (remove _amp suffix)
      df_amp_clean = df_amp.copy()
      df_amp_clean.columns = [col.replace('_amp', '') for col in df_amp_clean.columns]
      
      # Check if output_a file exists to determine if we should write header
      header_a = not os.path.exists(output_a)
      df_amp_clean.to_csv(output_a, mode='a', header=header_a)
      print(f"Amplitudes appended to: {output_a}")
    
    return df

if __name__ == "__main__":
  credentials = ["171.244.60.189", "21", "FTP_DongViet", "HpHWP_p]^xvn2@]", "ACC_RM2/data/"]
  in_dir = "D:/projects/acc/"

  fft = FFT(in_dir, 1)
  fft.ftp_fetch(credentials)
  fft.merge_files(30, preserve_existing=True)  # preserve_existing=True keeps all segment data
  df = fft.compute_fft(save_plots=False, reprocess_all=False)  # Set reprocess_all=True to recompute FFT for all segment data

  with open("control.json", "r") as f:
    control = json.load(f)

  # Publish to MQTT
  try:
    mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, client_id=control["mqtt"]["client_id"])
    mqtt_client.username_pw_set(control["mqtt"]["access_token"], None)
    mqtt_client.connect(control["mqtt"]["broker"], control["mqtt"]["port"])
    mqtt_client.loop_start()  # Start the MQTT network loop
    
    for file in ["output_a.csv", "output_f.csv"]:
      df = pd.read_csv(file)
      df.set_index("Timestamp", inplace=True)
      df.index = pd.to_datetime(df.index).strftime('%Y-%m-%d %H:%M:%S')
      
      # Add suffix based on file type
      suffix = "_amp" if "output_a" in file else "_freq"
      df.columns = [col + suffix for col in df.columns]

      for index, row in df.iterrows():
        message = {
          "ts": int((pd.to_datetime(index).timestamp()) * 1000),
          "values": {
            "timestamp": (pd.to_datetime(index) + pd.Timedelta(hours=7, minutes=4, seconds=29)).strftime('%Y-%m-%d %H:%M:%S'),
            **{col: float(row[col]) for col in row.index}
          }
        }
        result = mqtt_client.publish(control["mqtt"]["topic"], json.dumps(message))
        result.wait_for_publish()
        if result.is_published():
          print(f"Successfully published {file} data to MQTT")
        else:
          print(f"Failed to publish {file} data")

    mqtt_client.loop_stop()
    mqtt_client.disconnect()
  except Exception as e:
    print(f"Error publishing to MQTT: {e}")
