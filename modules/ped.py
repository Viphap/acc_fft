import os
import shutil

project_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/") + "/"

def delete_old_data_keep_last_days(base_folder, keep_last_days=3):
    """
    Keep only the latest `keep_last_days` day folders across all months and years.
    Folder structure: base/year/month/day/hour
    """
    all_days = []

    # Step 1: Collect all available day folder paths
    for year in sorted(os.listdir(base_folder)):
        year_path = os.path.join(base_folder, year)
        if not (os.path.isdir(year_path) and year.isdigit()):
            continue

        for month in sorted(os.listdir(year_path)):
            month_path = os.path.join(year_path, month)
            if not (os.path.isdir(month_path) and month.isdigit()):
                continue

            for day in sorted(os.listdir(month_path)):
                day_path = os.path.join(month_path, day)
                if not (os.path.isdir(day_path) and day.isdigit()):
                    continue

                try:
                    # Create comparable integer key, e.g. 20251024
                    date_key = int(f"{year}{month.zfill(2)}{day.zfill(2)}")
                    all_days.append((date_key, day_path))
                except ValueError:
                    continue

    # Step 2: Sort all day folders by their date key
    all_days.sort(key=lambda x: x[0])

    # Step 3: Determine which to keep and delete
    to_keep = all_days[-keep_last_days:]
    to_delete = all_days[:-keep_last_days]

    print("=== 🧹 Cleanup Summary ===")
    for _, path in to_delete:
        print(f"🗑️ Deleting: {path}")
        shutil.rmtree(path, ignore_errors=True)

    for _, path in to_keep:
        print(f"✅ Keeping: {path}")

    print(f"\nCleanup complete — kept {keep_last_days} latest date folders globally.")

# Example usage
if __name__ == "__main__":
    base_folder = project_dir + "raw/"  # e.g., /data
    delete_old_data_keep_last_days(base_folder, keep_last_days=3)
