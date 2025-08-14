#!/usr/bin/env python3
"""
Standalone Simulation Data Generator for FFT System Testing

This script creates simulated sensor data with configurable parameters:
- Filename prefix and datetime format
- Column name prefix and specific column names
- Number of files (in minutes)
- Sample rate and file time interval
- Folder structure: year/month/day/hour/

Usage:
    python simulate_data.py [config_file.json]

If no config file is provided, it will use default settings.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import sys

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
sys.path.append(project_dir)

class DataSimulator:
    def __init__(self, config=project_dir + "/simulation.json"):
        """
        Initialize the data simulator with configuration.
        
        Args:
            config (str or dict): Configuration file path or dictionary with simulation parameters
        """
        if isinstance(config, str):
            # Load config from file
            self.config = self.load_config_from_file(config)
        else:
            self.config = config or self.get_default_config()
        
        # Update start_time to continue from the latest generated file
        self.update_start_time_from_latest_file()
        self.validate_config()
        
    def get_default_config(self):
        """Get default configuration for simulation."""
        return {
            "output_dir": "simulated_data",
            "filename": {
                "prefix": "daq_data",
                "datetime_format": "%Y%m%d_%H%M%S",
                "extension": ".csv"
            },
            "columns": {
                "prefix": "",
                "names": ["Current_(mA)_ai0", "Current_(mA)_ai1", "Current_(mA)_ai2", "Current_(mA)_ai3"]
            },
            "simulation": {
                "start_time": "2024-12-01 00:00:00",
                "duration_seconds": 3600,  # Total simulation duration in seconds
                "file_interval_seconds": 600,  # Time per file in seconds
                "sample_rate": 100,  # Hz
                "noise_level": 0.1,
                "signal_amplitude": 1.0
            },
            "signals": {
                "Current_(mA)_ai0": {
                    "base_value": 10.0,
                    "frequency": 0.8,  # Hz
                    "amplitude": 2.0,
                    "noise_std": 0.5
                },
                "Current_(mA)_ai1": {
                    "base_value": 12.0,
                    "frequency": 1.0,  # Hz
                    "amplitude": 1.5,
                    "noise_std": 0.3
                },
                "Current_(mA)_ai2": {
                    "base_value": 8.0,
                    "frequency": 0.6,  # Hz
                    "amplitude": 2.5,
                    "noise_std": 0.4
                },
                "Current_(mA)_ai3": {
                    "base_value": 15.0,
                    "frequency": 1.2,  # Hz
                    "amplitude": 1.8,
                    "noise_std": 0.6
                }
            }
        }
    
    def validate_config(self):
        """Validate the configuration parameters."""
        required_keys = ["output_dir", "filename", "columns", "simulation", "signals"]
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Missing required config key: {key}")
        
        # Validate simulation parameters
        sim = self.config["simulation"]
        if sim["duration_seconds"] <= 0:
            raise ValueError("duration_seconds must be positive")
        if sim["file_interval_seconds"] <= 0:
            raise ValueError("file_interval_seconds must be positive")
        if sim["sample_rate"] <= 0:
            raise ValueError("sample_rate must be positive")
        if sim["file_interval_seconds"] > sim["duration_seconds"]:
            raise ValueError("file_interval_seconds cannot be greater than duration_seconds")
    
    def generate_signal_data(self, column_name, time_points, start_time):
        """
        Generate signal data for a specific column.
        
        Args:
            column_name (str): Name of the column
            time_points (int): Number of time points
            start_time (datetime): Start time for the signal
            
        Returns:
            np.ndarray: Generated signal data
        """
        if column_name not in self.config["signals"]:
            # Generate random data for unknown columns
            return np.random.normal(0, 1, time_points)
        
        signal_config = self.config["signals"][column_name]
        
        # Create time array
        time_array = np.arange(time_points) / self.config["simulation"]["sample_rate"]
        
        # Generate base signal
        base_signal = signal_config["base_value"]
        
        # Add periodic component
        if signal_config["frequency"] > 0:
            periodic = signal_config["amplitude"] * np.sin(2 * np.pi * signal_config["frequency"] * time_array)
        else:
            periodic = 0
        
        # Add noise
        noise = np.random.normal(0, signal_config["noise_std"], time_points)
        
        # Combine all components
        signal = base_signal + periodic + noise
        
        return signal
    
    def load_config_from_file(self, config_file):
        """Load configuration from JSON file."""
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
            print(f"✅ Loaded configuration from: {config_file}")
            return config
        except FileNotFoundError:
            print(f"❌ Configuration file not found: {config_file}")
            return self.get_default_config()
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON in configuration file: {e}")
            return self.get_default_config()
    
    def find_latest_generated_file(self):
        """
        Find the latest generated file in the output directory.
        
        Returns:
            datetime or None: Latest file timestamp or None if no files found
        """
        if not os.path.exists(self.config["output_dir"]):
            return None
        
        latest_time = None
        latest_file = None
        
        # Walk through all subdirectories
        for root, dirs, files in os.walk(self.config["output_dir"]):
            for file in files:
                if file.endswith(self.config["filename"]["extension"]):
                    # Try to extract timestamp from filename
                    try:
                        # Remove prefix and extension to get timestamp part
                        timestamp_str = file.replace(self.config["filename"]["prefix"] + "_", "").replace(self.config["filename"]["extension"], "")
                        file_time = datetime.strptime(timestamp_str, self.config["filename"]["datetime_format"])
                        
                        if latest_time is None or file_time > latest_time:
                            latest_time = file_time
                            latest_file = file
                    except ValueError:
                        # Skip files that don't match the expected format
                        continue
        
        if latest_file:
            print(f"📁 Found latest file: {latest_file} at {latest_time}")
        
        return latest_time
    
    def update_start_time_from_latest_file(self):
        """Update the start_time to continue from the latest generated file."""
        latest_time = self.find_latest_generated_file()
        
        if latest_time is not None:
            # Calculate the end time of the latest file
            file_duration = self.config["simulation"]["file_interval_seconds"]
            latest_file_end = latest_time + timedelta(seconds=file_duration)
            
            # Update the start_time to continue from where the last file ended
            self.config["simulation"]["start_time"] = latest_file_end.strftime("%Y-%m-%d %H:%M:%S")
            print(f"🔄 Updated start_time to continue from: {self.config['simulation']['start_time']}")
            
            # Save the updated configuration back to the file
            self.save_config_to_file()
    
    def save_config_to_file(self, config_file=None):
        """Save the current configuration to a JSON file."""
        if config_file is None:
            config_file = project_dir + "/simulation.json"
        
        try:
            with open(config_file, 'w') as f:
                json.dump(self.config, f, indent=4)
            print(f"💾 Configuration saved to: {config_file}")
        except Exception as e:
            print(f"❌ Error saving configuration: {e}")
    
    def create_folder_structure(self, timestamp):
        """
        Create folder structure: year/month/day/hour/
        
        Args:
            timestamp (datetime): Timestamp for folder structure
            
        Returns:
            str: Path to the created folder
        """
        year_dir = os.path.join(self.config["output_dir"], str(timestamp.year))
        month_dir = os.path.join(year_dir, f"{timestamp.month:02d}")
        day_dir = os.path.join(month_dir, f"{timestamp.day:02d}")
        hour_dir = os.path.join(day_dir, f"{timestamp.hour:02d}")
        
        os.makedirs(hour_dir, exist_ok=True)
        return hour_dir
    
    def generate_file_data(self, start_time, duration_seconds):
        """
        Generate data for a single file.
        
        Args:
            start_time (datetime): Start time for the file
            duration_seconds (int): Duration of the file in seconds
            
        Returns:
            tuple: (filepath, filename, data_points)
        """
        # Calculate number of samples
        time_points = int(duration_seconds * self.config["simulation"]["sample_rate"])
        
        # Create timestamps
        timestamps = [start_time + timedelta(seconds=i/self.config["simulation"]["sample_rate"]) 
                     for i in range(time_points)]
        
        # Create folder structure
        folder_path = self.create_folder_structure(start_time)
        
        # Generate filename
        filename = (f"{self.config['filename']['prefix']}_"
                   f"{start_time.strftime(self.config['filename']['datetime_format'])}"
                   f"{self.config['filename']['extension']}")
        
        filepath = os.path.join(folder_path, filename)
        
        # Generate data for each column
        data = {'TIMESTAMP': timestamps}
        
        for column_name in self.config["columns"]["names"]:
            signal_data = self.generate_signal_data(column_name, time_points, start_time)
            data[column_name] = signal_data
        
        return filepath, filename, data
    
    def simulate_data(self):
        """
        Generate the complete simulation dataset.
        
        Returns:
            list: List of generated file paths
        """
        print("Starting data simulation...")
        print(f"Output directory: {self.config['output_dir']}")
        print(f"Duration: {self.config['simulation']['duration_seconds']} seconds")
        print(f"File interval: {self.config['simulation']['file_interval_seconds']} seconds")
        print(f"Sample rate: {self.config['simulation']['sample_rate']} Hz")
        print(f"Columns: {self.config['columns']['names']}")
        print()
        
        # Create output directory
        os.makedirs(self.config["output_dir"], exist_ok=True)
        
        # Calculate number of files
        total_seconds = self.config["simulation"]["duration_seconds"]
        interval_seconds = self.config["simulation"]["file_interval_seconds"]
        num_files = total_seconds // interval_seconds
        
        print(f"Generating {num_files} files...")
        
        # Parse start time
        start_time = datetime.strptime(self.config["simulation"]["start_time"], "%Y-%m-%d %H:%M:%S")
        
        generated_files = []
        
        for i in range(num_files):
            file_start_time = start_time + timedelta(seconds=i * interval_seconds)
            
            filepath, filename, data = self.generate_file_data(file_start_time, interval_seconds)
            
            # Create DataFrame and save
            df = pd.DataFrame(data)
            df.to_csv(filepath, index=False)
            
            generated_files.append(filepath)
            
            print(f"Generated: {filename} ({len(data['TIMESTAMP'])} samples)")
        
        print(f"\n✅ Simulation complete! Generated {len(generated_files)} files.")
        print(f"📁 Data location: {os.path.abspath(self.config['output_dir'])}")
        
        return generated_files
    
    def create_sample_config(self, filename="sample_config.json"):
        """
        Create a sample configuration file.
        
        Args:
            filename (str): Name of the configuration file
        """
        config = self.get_default_config()
        
        with open(filename, 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"✅ Sample configuration saved to: {filename}")
        print("You can modify this file and use it with: python simulate_data.py sample_config.json")



def main():
    """Main function to run the data simulator."""
    parser = argparse.ArgumentParser(description="Generate simulated sensor data for FFT testing")
    parser.add_argument("config_file", nargs="?", help="JSON configuration file (optional)")
    parser.add_argument("--create-config", action="store_true", help="Create a sample configuration file")
    
    args = parser.parse_args()
    
    if args.create_config:
        simulator = DataSimulator()
        simulator.create_sample_config()
        return
    
    # Create simulator and generate data
    try:
        if args.config_file:
            simulator = DataSimulator(args.config_file)
        else:
            print("No configuration file provided. Using default settings.")
            simulator = DataSimulator()
        generated_files = simulator.simulate_data()
        
        # Print summary
        print("\n📊 Simulation Summary:")
        print(f"   Total files: {len(generated_files)}")
        print(f"   Total duration: {simulator.config['simulation']['duration_seconds']} seconds")
        print(f"   File interval: {simulator.config['simulation']['file_interval_seconds']} seconds")
        print(f"   Sample rate: {simulator.config['simulation']['sample_rate']} Hz")
        print(f"   Columns: {', '.join(simulator.config['columns']['names'])}")
        
        if generated_files:
            print(f"\n📁 First file: {os.path.basename(generated_files[0])}")
            print(f"📁 Last file: {os.path.basename(generated_files[-1])}")
        
    except Exception as e:
        print(f"❌ Error during simulation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
