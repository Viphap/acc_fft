import argparse
import json
import os
import time
import pandas as pd
from datetime import datetime, timedelta

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False
    print("WARNING: paho-mqtt not available")

class Publisher:
    def __init__(self, config_path="control.json"):
        self.config_path = config_path
        self.control = self.load_config()
        self.in_dir = self.control.get("in_dir", "./")

    def load_config(self):
        try:
            with open(self.config_path, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"❌ Error loading {self.config_path}: {e}")
            return {}

    def get_unpublished_data(self, output_f, output_a, mode_code):
        """
        Read CSV files and get unpublished data for MQTT publishing.
        """
        try:
            # Get latest published timestamp
            mqtt_config = self.control.get("mqtt", {})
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

    def update_mqtt_tracking(self, mode_code, latest_timestamp=None):
        """
        Update the latest published timestamp in control.json
        """
        try:
            # Reload config to ensure we have latest state
            self.control = self.load_config()
            
            # Use the latest timestamp from published data, or current time as fallback
            if latest_timestamp:
                timestamp_str = latest_timestamp.strftime("%Y-%m-%d %H:%M:%S")
            else:
                timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            if "mqtt" not in self.control:
                self.control["mqtt"] = {}
                
            self.control["mqtt"][f"latest_published_{mode_code}"] = timestamp_str
            
            # Write updated control.json
            with open(self.config_path, "w") as f:
                json.dump(self.control, f, indent=4)
            
            print(f"📝 Updated MQTT tracking for mode {mode_code}: {timestamp_str}")
            
        except Exception as e:
            print(f"⚠️ Failed to update MQTT tracking: {e}")

    def publish_to_mqtt(self, data, mode_code):
        """
        Publish results to MQTT broker.
        """
        if not MQTT_AVAILABLE:
            print("⚠️ MQTT not available - skipping publish")
            return False

        if not self.control or "mqtt" not in self.control:
            print("⚠️ No MQTT configuration found - skipping publish")
            return False

        mqtt_config = self.control["mqtt"]
        if not mqtt_config.get("enabled", False):
            print("ℹ️ MQTT publishing disabled in configuration")
            return False

        try:
            # Get MQTT settings
            broker = mqtt_config.get("broker", "localhost")
            port = mqtt_config.get("port", 1883)
            client_id = mqtt_config.get("client_id", "acc_fft_publisher")
            topic = mqtt_config.get("topic", "v1/devices/me/telemetry")
            
            # Get access token for this mode
            access_tokens = mqtt_config.get("access_token", {})
            access_token = access_tokens.get(f"acc_fft_{mode_code}")
            
            if not access_token:
                print(f"⚠️ No access token found for mode {mode_code} - skipping publish")
                return False

            # Create MQTT client
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id)
            client.username_pw_set(access_token, "")
            
            def on_connect(client, userdata, flags, reason_code, properties):
                if reason_code == 0:
                    print(f"✅ Connected to MQTT broker: {broker}:{port}")
                else:
                    print(f"❌ Failed to connect to MQTT broker: {reason_code}")
            
            client.on_connect = on_connect
            
            print(f"🔗 Connecting to MQTT broker: {broker}:{port}")
            client.connect(broker, port, 60)
            client.loop_start()
            
            # Process data
            new_freq_data = data.get("frequency", {})
            new_amp_data = data.get("amplitude", {})
            
            # Collect all unique timestamps
            all_timestamps = set()
            for column, col_data in new_freq_data.items():
                if isinstance(col_data, dict):
                    all_timestamps.update(col_data.keys())
            for column, col_data in new_amp_data.items():
                if isinstance(col_data, dict):
                    all_timestamps.update(col_data.keys())
            
            sorted_timestamps = sorted(all_timestamps)
            print(f"📊 Publishing {len(sorted_timestamps)} records...")

            for record_timestamp in sorted_timestamps:
                values = {}
                
                # Add frequency data
                for column, col_data in new_freq_data.items():
                    if isinstance(col_data, dict) and record_timestamp in col_data:
                        values[column] = col_data[record_timestamp]
                
                # Add amplitude data
                for column, col_data in new_amp_data.items():
                    if isinstance(col_data, dict) and record_timestamp in col_data:
                        values[column] = col_data[record_timestamp]
                
                # Format timestamp
                values["timestamp"] = str(record_timestamp)
                
                # timestamp to int milliseconds
                ts_dt = record_timestamp
                # if record_timestamp is string, convert it
                if isinstance(record_timestamp, str):
                    try:
                        ts_dt = pd.to_datetime(record_timestamp)
                    except:
                        pass
                
                # Add 7 hours if needed per original logic, or keep as is? 
                # Original logic: record_timestamp_plus_7h = record_timestamp + timedelta(hours=7)
                # But 'ts' for ThingsBoard usually expects UTC millis. 
                # Assuming record_timestamp is local/data time. 
                # I will follow process.py logic exactly: record_timestamp is used for ts (millis).
                
                if isinstance(ts_dt, pd.Timestamp) or isinstance(ts_dt, datetime):
                     ts_int = int((ts_dt - timedelta(hours=7)).timestamp() * 1000)
                else:
                     # Fallback
                     ts_int = int((time.time() - timedelta(hours=7)).timestamp() * 1000)

                mqtt_data = {
                    "ts": ts_int,
                    "values": values
                }
                
                json_data = json.dumps(mqtt_data)
                
                result = client.publish(topic, json_data, qos=1)
                if result.rc != mqtt.MQTT_ERR_SUCCESS:
                     print(f"❌ Publish failed for {record_timestamp}")
                
                time.sleep(0.1) # Rate limit

            # Update tracking
            if sorted_timestamps:
                latest_ts = max(sorted_timestamps)
                # Ensure latest_ts is datetime
                if isinstance(latest_ts, str):
                     latest_ts = pd.to_datetime(latest_ts)
                self.update_mqtt_tracking(mode_code, latest_ts)
                
            client.loop_stop()
            client.disconnect()
            return True

        except Exception as e:
            print(f"❌ Publish error: {e}")
            return False

def main():
    parser = argparse.ArgumentParser(description='Publish ACC FFT results to MQTT')
    parser.add_argument('--config', type=str, default='control.json', help='Path to control.json')
    parser.add_argument('--mode', type=str, help='Specific mode to publish (optional)')
    args = parser.parse_args()

    publisher = Publisher(args.config)
    
    # Determined modes
    if args.mode:
        modes = [args.mode]
    else:
        # Get from config
        modes_raw = publisher.control.get("mode_to_process", [])
        modes = []
        for m in modes_raw:
             try:
                 modes.append(f"{int(m):02d}")
             except:
                 modes.append(str(m))

    print(f"🚀 Starting Publisher for modes: {modes}")

    for mode in modes:
        print(f"\n📡 Processing mode {mode}...")
        output_f = os.path.join(publisher.in_dir, f"output_f_{mode}.csv")
        output_a = os.path.join(publisher.in_dir, f"output_a_{mode}.csv")
        
        data = publisher.get_unpublished_data(output_f, output_a, mode)
        if data:
            publisher.publish_to_mqtt(data, mode)
        else:
            print(f"✅ Nothing new to publish for mode {mode}")

    print("\n🎉 Publish completed")

if __name__ == "__main__":
    main()
