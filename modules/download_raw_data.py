#!/usr/bin/env python3
"""
Standalone script to download all raw data and organize it into folder structure.

This script downloads all available CSV files from the FTP server and organizes them
into a folder structure based on their timestamps: raw/YYYY/MM/DD/HH/

Usage:
    python download_raw_data.py [--max-files-per-hour N] [--raw-dir DIR]
    
Arguments:
    --max-files-per-hour N: Limit files per hour folder (for testing)
    --raw-dir DIR: Base directory for raw data (default: raw)
"""

import json
import argparse
from fft import FFT


def main():
    parser = argparse.ArgumentParser(description='Download and organize raw data')
    parser.add_argument('--max-files-per-hour', type=int, default=None,
                       help='Maximum files to download per hour folder (for testing)')
    parser.add_argument('--raw-dir', type=str, default='raw',
                       help='Base directory for raw data storage (default: raw)')
    parser.add_argument('--control-file', type=str, default='control.json',
                       help='Path to control.json file (default: control.json)')
    
    args = parser.parse_args()
    
    print("🚀 Starting Raw Data Download Tool")
    print("=" * 50)
    
    # Load control settings
    try:
        with open(args.control_file, "r") as f:
            control = json.load(f)
        print(f"✅ Loaded configuration from {args.control_file}")
    except Exception as e:
        print(f"❌ Error loading {args.control_file}: {e}")
        return 1
    
    # Extract FTP credentials
    try:
        credentials = [
            control["ftp"]["host"],
            control["ftp"]["port"],
            control["ftp"]["user"],
            control["ftp"]["password"],
            control["ftp"]["directory"]
        ]
        print(f"🔌 FTP Server: {credentials[0]}:{credentials[1]}")
        print(f"📂 Remote Directory: {credentials[4]}")
    except KeyError as e:
        print(f"❌ Missing FTP configuration in control.json: {e}")
        return 1
    
    # Create FFT instance (we only need it for the download method)
    fft = FFT(control.get("in_dir", "./"), file_batches=1, n_files=90)
    
    print(f"📥 Raw data will be stored in: {args.raw_dir}/")
    if args.max_files_per_hour:
        print(f"🔢 Limited to {args.max_files_per_hour} files per hour folder (testing mode)")
    print()
    
    # Start the bulk download
    try:
        stats = fft.download_all_raw_data(
            credentials=credentials,
            raw_dir=args.raw_dir,
            max_files_per_hour=args.max_files_per_hour
        )
        
        # Display final summary
        print("\n" + "=" * 50)
        print("📊 DOWNLOAD SUMMARY")
        print("=" * 50)
        print(f"📋 Total files found: {stats['total_files_found']}")
        print(f"📥 Files downloaded: {stats['total_files_downloaded']}")
        print(f"⏭️ Files skipped (existing): {stats['skipped_existing']}")
        print(f"📁 New folders created: {stats['folders_created']}")
        print(f"🕒 Hours with data: {len(stats['hours_processed'])}")
        print(f"❌ Errors encountered: {len(stats['errors'])}")
        
        if stats['hours_processed']:
            print(f"\n📅 Date range covered:")
            sorted_hours = sorted(stats['hours_processed'])
            print(f"   📅 From: {sorted_hours[0]}")
            print(f"   📅 To:   {sorted_hours[-1]}")
        
        if stats['total_files_downloaded'] > 0:
            print(f"\n✅ Download completed successfully!")
            print(f"📂 Data organized in: {args.raw_dir}/")
            print(f"📁 Folder structure: YYYY/MM/DD/HH/")
        else:
            print(f"\nℹ️ No new files were downloaded (all files already exist)")
        
        return 0
        
    except KeyboardInterrupt:
        print(f"\n⚠️ Download interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Fatal error during download: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
