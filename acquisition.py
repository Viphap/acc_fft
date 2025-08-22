import nidaqmx
from nidaqmx.constants import AcquisitionType, READ_ALL_AVAILABLE
import time
import pandas as pd
from datetime import datetime, timedelta
import os
import csv
import threading
import queue
import paho.mqtt.client as mqtt
import json


class DataAcquisition:
    """
    Class-based data acquisition system for NI DAQ with continuous reading,
    local CSV storage, and MQTT publishing capabilities.
    """
    
    def __init__(self, device_name, channels_to_read, sample_rate=None, 
                 buffer_read_interval=None, data_dir=None, raw_mqtt=None,
                 mqtt_host=None, mqtt_port=None, mqtt_username=None,
                 mqtt_client_id=None,
                 mqtt_password=None, mqtt_topic=None, mqtt_enable=False):
        """
        Initialize the DataAcquisition system.
        
        Args:
            device_name (str): NI DAQ device name
            channels_to_read (list): List of channel names to read
            sample_rate (float): Sampling rate in Hz
            buffer_read_interval (float): Buffer read interval in seconds
            data_dir (str): Directory to store CSV files
            raw_mqtt (bool): Enable/disable raw MQTT publishing
            mqtt_host (str): MQTT broker host
            mqtt_port (int): MQTT broker port
            mqtt_username (str): MQTT username/token
            mqtt_client_id (str): MQTT client id
            mqtt_password (str): MQTT password
            mqtt_topic (str): MQTT topic to publish to
            mqtt_enable (bool): Enable/disable MQTT publishing
        """
        # DAQ Configuration
        self.device_name = device_name
        self.channels_to_read = channels_to_read
        self.sample_rate = sample_rate
        self.buffer_read_interval = buffer_read_interval
        
        # File Management
        self.root_dir = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/')
        self.data_dir = os.path.join(self.root_dir, data_dir).replace('\\', '/')
        self.current_csv_file = None
        self.current_csv_writer = None
        self.current_minute_for_file = None
        
        # MQTT Configuration
        self.mqtt_enable = mqtt_enable
        self.raw_mqtt = raw_mqtt
        self.mqtt_host = mqtt_host
        self.mqtt_port = mqtt_port
        self.mqtt_username = mqtt_username
        self.mqtt_client_id = mqtt_client_id
        self.mqtt_password = mqtt_password
        self.mqtt_topic = mqtt_topic
        self.mqtt_client = None
        self.mqtt_connected = False
        
        # Threading and Control
        self.data_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.daq_thread = None
        self.processing_thread = None
        
        # Create data directory
        os.makedirs(self.data_dir, exist_ok=True)
    
    def _read_daq_continuously(self):
        """Internal method to continuously read DAQ data."""
        print(f"DAQ: Bắt đầu luồng đọc DAQ liên tục. Tốc độ lấy mẫu: {self.sample_rate} Hz.")
        
        while not self.stop_event.is_set():
            try:
                with nidaqmx.Task() as task:
                    # Configure channels
                    for ch in self.channels_to_read:
                        full_ch_name = f"{self.device_name}{ch}"
                        task.ai_channels.add_ai_current_chan(
                            physical_channel=full_ch_name,
                            min_val=0.004,
                            max_val=0.020,
                        )
                    
                    # Configure timing
                    task.timing.cfg_samp_clk_timing(
                        rate=self.sample_rate,
                        sample_mode=AcquisitionType.CONTINUOUS,
                        samps_per_chan=int(self.sample_rate * self.buffer_read_interval * 10)
                    )
                    
                    task.start()
                    print("DAQ: Task DAQ đã khởi động thành công và đang đọc dữ liệu.")
                    
                    while not self.stop_event.is_set():
                        try:
                            num_samples_to_read = int(self.sample_rate * self.buffer_read_interval)
                            data_read = task.read(
                                number_of_samples_per_channel=num_samples_to_read, 
                                timeout=self.buffer_read_interval + 1
                            )
                            
                            if not data_read or not any(data_read):
                                continue
                            
                            if len(data_read) == 0 or len(data_read[0]) == 0:
                                print("DAQ: Đã đọc nhưng không có mẫu nào trong lần này.")
                                continue
                            
                            # Calculate timestamps
                            end_time_of_read = datetime.now()
                            actual_num_samples = len(data_read[0])
                            start_time_of_read = end_time_of_read - timedelta(seconds=actual_num_samples / self.sample_rate)
                            
                            time_values_raw = []
                            time_step = timedelta(seconds=1 / self.sample_rate)
                            for i in range(actual_num_samples):
                                time_values_raw.append(start_time_of_read + i * time_step)
                            
                            # Convert to milliamps
                            data_in_milli_amps = []
                            for channel_data_amps in data_read:
                                converted_data = [val * 1000 for val in channel_data_amps]
                                data_in_milli_amps.append(converted_data)
                            
                            self.data_queue.put((data_in_milli_amps, time_values_raw))
                            
                        except nidaqmx.errors.DaqReadError:
                            pass
                        except nidaqmx.DaqTimeoutError:
                            pass
                        except nidaqmx.DaqError as e:
                            print(f"DAQ Error (trong luồng đọc dữ liệu): {e}")
                            break
                        except Exception as e:
                            print(f"DAQ Unexpected Error (trong luồng đọc dữ liệu): {e}")
                            break
                
                print("DAQ: Task DAQ đã dừng hoặc gặp lỗi, đang thử kết nối lại...")
                time.sleep(5)
                
            except nidaqmx.DaqError as e:
                print(f"DAQ Error (Khởi tạo Task): {e}")
                print("Vui lòng kiểm tra kết nối thiết bị và cấu hình trong NI MAX. Đang thử kết nối lại sau 5 giây...")
                time.sleep(5)
            except Exception as e:
                print(f"DAQ Unexpected Error (Khởi tạo Task): {e}")
                print("Đang thử kết nối lại sau 5 giây...")
                time.sleep(5)
        
        print("DAQ: Luồng đọc DAQ đã dừng hẳn.")
    
    def _connect_mqtt(self):
        """Internal method to connect to MQTT broker."""
        self.mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=self.mqtt_client_id)
        self.mqtt_client.username_pw_set(self.mqtt_username, self.mqtt_password if self.mqtt_password != None else "")
        
        while not self.stop_event.is_set() and not self.mqtt_connected:
            try:
                self.mqtt_client.connect(self.mqtt_host, self.mqtt_port, 60)
                self.mqtt_client.loop_start()
                self.mqtt_connected = True
                print(f"File Processor: Đã kết nối tới MQTT Broker tại {self.mqtt_host}:{self.mqtt_port}")
            except Exception as e:
                print(f"File Processor: Lỗi khi kết nối tới MQTT Broker: {e}. Đang thử lại sau 5 giây...")
                time.sleep(5)
    
    def _reconnect_mqtt(self):
        """Internal method to reconnect to MQTT broker."""
        try:
            self.mqtt_client.reconnect()
            self.mqtt_client.loop_start()
            self.mqtt_connected = True
            print(f"File Processor: Đã kết nối lại thành công tới MQTT Broker.")
        except Exception as e:
            print(f"File Processor: Không thể kết nối lại tới MQTT Broker: {e}. Đang chờ để thử lại...")
            time.sleep(1)
    
    def _publish_mqtt_data(self, timestamp_dt, timestamp_str, data_row):
        """Internal method to publish data to MQTT."""
        if self.mqtt_connected:
            try:
                # Round timestamp to 15-minute interval
                minute = timestamp_dt.minute
                interval = minute // 15
                rounded_minute = interval * 15
                rounded_timestamp_dt = timestamp_dt.replace(minute=rounded_minute, second=0, microsecond=0)
                rounded_timestamp_str = rounded_timestamp_dt.strftime('%Y-%m-%d %H:%M:%S')
                
                # Adjust timestamp (subtract 7 hours)
                timestamp_dt_adjusted = rounded_timestamp_dt - timedelta(hours=7)
                value_ts_millis = int(timestamp_dt_adjusted.timestamp() * 1000)
                
                values_dict = {"timestamp": rounded_timestamp_str}
                for ch in self.channels_to_read:
                    channel_name_for_column = ch.replace('/', '')
                    values_dict[f'Current_(mA)_{channel_name_for_column}'] = data_row[f'Current_(mA)_{channel_name_for_column}']
                
                mqtt_payload = {
                    "ts": value_ts_millis,
                    "values": values_dict
                }
                
                json_payload = json.dumps(mqtt_payload)
                self.mqtt_client.publish(self.mqtt_topic, json_payload)
            except Exception as mqtt_e:
                print(f"File Processor: Lỗi khi gửi dữ liệu lên MQTT: {mqtt_e}. Vẫn tiếp tục...")
                self.mqtt_connected = False
        else:
            self._reconnect_mqtt()
    
    def _manage_csv_file(self, timestamp_dt):
        """Internal method to manage CSV file creation and switching."""
        # Round to 15-minute interval
        minute = timestamp_dt.minute
        interval = minute // 15
        rounded_minute = interval * 15
        minute_of_data = timestamp_dt.replace(minute=rounded_minute, second=0, microsecond=0)
        
        if self.current_minute_for_file is None or minute_of_data > self.current_minute_for_file:
            if self.current_csv_file:
                self.current_csv_file.close()
                print(f"File Processor: Đã đóng file cũ cho phút {self.current_minute_for_file.strftime('%Y-%m-%d %H:%M')}.")
            
            self.current_minute_for_file = minute_of_data
            
            # Create year/month/day/hour folder structure
            year_folder = str(self.current_minute_for_file.year)
            month_folder = f"{self.current_minute_for_file.month:02d}"
            day_folder = f"{self.current_minute_for_file.day:02d}"
            hour_folder = f"{self.current_minute_for_file.hour:02d}"
            
            # Create the full path: data_dir/year/month/day/hour/
            folder_path = os.path.join(self.data_dir, year_folder, month_folder, day_folder, hour_folder)
            os.makedirs(folder_path, exist_ok=True)
            
            filename = f"daq_data_{self.current_minute_for_file.strftime('%Y%m%d_%H%M%S')}.csv"
            filepath = os.path.join(folder_path, filename)
            
            self.current_csv_file = open(filepath, 'a', newline='', encoding='utf-8')
            self.current_csv_writer = csv.writer(self.current_csv_file, quoting=csv.QUOTE_NONNUMERIC)
            
            if self.current_csv_file.tell() == 0:
                header = ['TIMESTAMP'] + [f'Current_(mA)_{ch.replace("/", "")}' for ch in self.channels_to_read]
                self.current_csv_writer.writerow(header)
                print(f"File Processor: Đã tạo file mới '{filename}' trong thư mục '{folder_path}' và ghi header.")
            else:
                print(f"File Processor: Đã mở file '{filename}' trong thư mục '{folder_path}' để nối thêm.")
            return folder_path
    
    def _process_and_save_data(self):
        """Internal method to process data and save to CSV files."""
        print(f"File Processor: Bắt đầu luồng xử lý và lưu file. Dữ liệu sẽ được lưu vào: '{self.data_dir}' và chia theo phút.")
        
        # Connect to MQTT only if enabled
        if self.raw_mqtt:
            self._connect_mqtt()
            
            if not self.mqtt_connected and self.stop_event.is_set():
                print("File Processor: Chương trình dừng trước khi kết nối MQTT thành công.")
                print("File Processor: Luồng xử lý và lưu file đã dừng.")
                return
        else:
            print("File Processor: MQTT publishing is disabled.")
        
        while not self.stop_event.is_set() or not self.data_queue.empty():
            try:
                data_in_milli_amps, time_values_raw = self.data_queue.get(timeout=1.0)
                
                if not data_in_milli_amps or not time_values_raw:
                    continue
                
                # Prepare data for DataFrame
                data_for_df = {'TIMESTAMP': [dt.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3] for dt in time_values_raw]}
                for i, channel_data in enumerate(data_in_milli_amps):
                    channel_name_for_column = self.channels_to_read[i].replace('/', '')
                    data_for_df[f'Current_(mA)_{channel_name_for_column}'] = channel_data
                
                df_segment = pd.DataFrame(data_for_df)
                df_segment['TIMESTAMP_DT'] = time_values_raw
                
                # Process each row
                for index, row in df_segment.iterrows():
                    timestamp_dt = row['TIMESTAMP_DT']
                    
                    # Round timestamp to 15-minute interval
                    minute = timestamp_dt.minute
                    interval = minute // 15
                    rounded_minute = interval * 15
                    rounded_timestamp_dt = timestamp_dt.replace(minute=rounded_minute, second=0, microsecond=0)
                    rounded_timestamp_str = rounded_timestamp_dt.strftime('%Y-%m-%d %H:%M:%S')
                    
                    data_row_to_save = row.drop(labels=['TIMESTAMP_DT']).to_dict()
                    data_row_to_save['TIMESTAMP'] = rounded_timestamp_str  # Update with rounded timestamp
                    
                    # Manage CSV file first
                    data_file_path = self._manage_csv_file(timestamp_dt)
                    
                    # Update control.json with the current data file path
                    self._update_control_json_with_path(data_file_path, timestamp_dt)
                    
                    # Write to CSV first (save before publishing)
                    row_values = [rounded_timestamp_str] + \
                                 [data_row_to_save[f'Current_(mA)_{ch.replace("/", "")}'] for ch in self.channels_to_read]
                    self.current_csv_writer.writerow(row_values)
                    self.current_csv_file.flush()
                    
                    # Publish to MQTT after saving (only if enabled)
                    if self.raw_mqtt:
                        self._publish_mqtt_data(timestamp_dt, rounded_timestamp_str, data_row_to_save)
                
                self.data_queue.task_done()
                
            except queue.Empty:
                if not self.stop_event.is_set():
                    time.sleep(0.01)
                continue
            except Exception as e:
                print(f"File Processor Error: Đã xảy ra lỗi trong luồng xử lý file: {e}")
                self.stop_event.set()
        
        # Cleanup
        if self.current_csv_file:
            self.current_csv_file.close()
            print(f"File Processor: Đã đóng file cuối cùng.")
        
        # Cleanup MQTT only if it was enabled
        if self.raw_mqtt and self.mqtt_client and self.mqtt_connected:
            try:
                self.mqtt_client.loop_stop()
                self.mqtt_client.disconnect()
                print("File Processor: Đã ngắt kết nối MQTT.")
            except Exception as e:
                print(f"File Processor: Lỗi khi ngắt kết nối MQTT: {e}")
        
        print("File Processor: Luồng xử lý và lưu file đã dừng.")
    
    def _update_control_json_with_path(self, data_file_path, timestamp_dt):
        """Update control.json with the current data file path for tracking."""
        try:
            control_file = self.root_dir + "/control.json"
            
            # Read existing control.json or create new structure
            if os.path.exists(control_file):
                with open(control_file, 'r') as f:
                    control = json.load(f)
            else:
                control = {}
            
            # Update with current streaming data info
            if "streaming" not in control:
                control["streaming"] = {}
            
            control["streaming"]["current_data_path"] = data_file_path
            control["streaming"]["last_updated"] = timestamp_dt.strftime('%Y-%m-%d %H:%M:%S')
            control["streaming"]["description"] = "Current data directory being written by acquisition system"
            
            # Write back to control.json
            with open(control_file, 'w') as f:
                json.dump(control, f, indent=4)
                
        except Exception as e:
            print(f"File Processor: Lỗi khi cập nhật control.json: {e}")
    
    def start(self):
        """Start the data acquisition system."""
        print(f"Bắt đầu chương trình DAQ Logger (liên tục, lưu cục bộ, chia file theo phút).")
        
        # Start DAQ reading thread
        self.daq_thread = threading.Thread(
            target=self._read_daq_continuously,
            daemon=True
        )
        self.daq_thread.start()
        
        # Start data processing thread
        self.processing_thread = threading.Thread(
            target=self._process_and_save_data,
            daemon=True
        )
        self.processing_thread.start()
    
    def stop(self):
        """Stop the data acquisition system."""
        print("Đang dừng các luồng...")
        self.stop_event.set()
        
        if self.daq_thread:
            self.daq_thread.join(timeout=5)
        if self.processing_thread:
            self.processing_thread.join(timeout=5)
        
        print("Tất cả các luồng đã dừng. Chương trình kết thúc.")
    
    def run(self):
        """Run the data acquisition system with proper cleanup."""
        try:
            self.start()
            
            while not self.stop_event.is_set():
                time.sleep(1)
                
        except KeyboardInterrupt:
            print("\nChương trình chính đã nhận lệnh dừng (Ctrl+C).")
        except Exception as e:
            print(f"Đã xảy ra lỗi nghiêm trọng trong chương trình chính: {e}")
        finally:
            self.stop()

# --- MAIN ENTRY POINT ---
if __name__ == "__main__":
    with open('fetch.json', 'r') as f:
        fetch_config = json.load(f)

    with open('control.json', 'r') as f:
        control_config = json.load(f)

    # Create and run the data acquisition system
    daq_system = DataAcquisition(
        device_name=fetch_config['device_name'],
        channels_to_read=fetch_config['channels'],
        sample_rate=fetch_config['sample_rate'],
        buffer_read_interval=fetch_config['interval'],
        data_dir=fetch_config['archive_dir'],
        mqtt_host=control_config['mqtt']['broker'],
        mqtt_port=control_config['mqtt']['port'],
        mqtt_username=control_config['mqtt']['access_token']['raw_acc'],
        mqtt_client_id=control_config['mqtt']['client_id'],
        mqtt_topic=control_config['mqtt']['topic'],
        mqtt_enable=control_config['mqtt']['enabled'],
        raw_mqtt=fetch_config['mqtt_enable']
    )
    
    daq_system.run()