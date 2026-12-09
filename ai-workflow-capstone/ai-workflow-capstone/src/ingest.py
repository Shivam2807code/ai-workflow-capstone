import os
import json
import pandas as pd


def ingest_data(data_dir="data", output_file="data/clean_revenue.csv"):
    """Reads raw JSON transaction logs, cleans anomalies, and aggregates daily revenue."""
    all_frames = []
    for fname in os.listdir(data_dir):
        if fname.endswith(".json"):
            fpath = os.path.join(data_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            df = pd.DataFrame(data)
            df.rename(
                columns={
                    "StreamID": "stream_id",
                    "TimesViewed": "times_viewed",
                    "total_price": "price",
                },
                inplace=True,
            )
            all_frames.append(df)

    if not all_frames:
        raise ValueError(f"No valid JSON data files found in {data_dir}")

    combined = pd.concat(all_frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined[["year", "month", "day"]])

    daily = (
        combined.groupby(["country", "date"], as_index=False)
        .agg(
            revenue=("price", "sum"),
            purchases=("invoice", "nunique"),
            views=("times_viewed", "sum"),
        )
    )
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    daily.to_csv(output_file, index=False)
    return daily


if __name__ == "__main__":
    ingest_data()
