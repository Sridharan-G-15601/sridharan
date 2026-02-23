import pandas as pd
import numpy as np

def clean_india_city_dataset(file_path="Indian Cities Geo Data.csv", save_path="Cleaned_India_Cities_Data.csv"):
    # 1️⃣ Load dataset
    df = pd.read_csv(file_path)

    # 2️⃣ Standardize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    # 3️⃣ Rename columns (professional naming)
    df.rename(columns={
        "location": "city"
    }, inplace=True)

    # 4️⃣ Clean city names
    df["city"] = (
        df["city"]
        .str.replace("Latitude and Longitude", "", regex=False)
        .str.strip()
    )

    # 5️⃣ Remove duplicates (safety step)
    df.drop_duplicates(inplace=True)

    # 6️⃣ Sort data in alphabetical order
    df.sort_values(by=["state", "city"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ==================================================
    # 7️⃣ 🔥 COST INDEX FEATURE ENGINEERING
    # ==================================================
    # Raw cost score using geo influence
    df["raw_cost_score"] = (
        abs(df["latitude"]) * 0.6 +
        abs(df["longitude"]) * 0.4
    )

    # Normalize cost index to 0–100
    df["cost_index"] = (
        (df["raw_cost_score"] - df["raw_cost_score"].min()) /
        (df["raw_cost_score"].max() - df["raw_cost_score"].min())
    ) * 100

    df["cost_index"] = df["cost_index"].round(2)

    # Drop helper column
    df.drop(columns=["raw_cost_score"], inplace=True)

    # 8️⃣ Save cleaned dataset
    df.to_csv(save_path, index=False)

    print("✅ Dataset cleaned, sorted alphabetically & cost index added!")
    print("📁 Saved as:", save_path)

    return df


# 🔹 Run the function
cleaned_df = clean_india_city_dataset(
    "Indian Cities Geo Data.csv"
)

# Preview
print(cleaned_df.head(10))
