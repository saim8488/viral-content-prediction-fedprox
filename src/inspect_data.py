"""Quick inspection of the YouTube Trending dataset to confirm schema."""
import pandas as pd
import json
from pathlib import Path

DATA = Path(r"D:\Downloads\CNET\project\data")

for c in ["US", "GB", "CA"]:
    df = pd.read_csv(DATA / f"{c}videos.csv", encoding="utf-8", on_bad_lines="skip")
    print(f"\n=== {c}videos.csv ===")
    print(f"shape: {df.shape}")
    print(f"columns: {list(df.columns)}")
    print(f"dtypes:\n{df.dtypes}")
    print(f"trending_date range: {df['trending_date'].min()} .. {df['trending_date'].max()}")
    print(f"publish_time range: {df['publish_time'].min()} .. {df['publish_time'].max()}")
    print(f"missing per col:\n{df.isna().sum()}")
    print(f"unique videos: {df['video_id'].nunique()}")
    print(f"sample row 0:\n{df.iloc[0].to_dict()}")

with open(DATA / "US_category_id.json", "r", encoding="utf-8") as f:
    cats = json.load(f)
print(f"\n=== US categories ===\n{[(it['id'], it['snippet']['title']) for it in cats['items']]}")
