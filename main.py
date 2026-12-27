import requests
import pandas as pd
import matplotlib.pyplot as plt

URL = "https://mars.nasa.gov/rss/api/?feed=weather&category=msl&feedtype=json"

response = requests.get(URL, timeout=30)

print("Status Code:", response.status_code)

response.raise_for_status()

data = response.json()

print(data.keys())

df = pd.DataFrame(data['soles'])

print(df.head())
print("\nShape:", df.shape)
print("\nColumns:", df.columns.tolist())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DATASET INFORMATION ---")
df.info()

print("\n--- PLACEHOLDER VALUES ---")

for col in df.columns:
    count = (df[col] == "--").sum()

    if count > 0:
        print(col, ":", count)

num_cols = [
    'sol',
    'ls',
    'min_temp',
    'max_temp',
    'pressure',
    'min_gts_temp',
    'max_gts_temp'
]

for col in num_cols:
    print(f"\n{col}")
    print(df[col].value_counts().head(10))

# Preserve original data
raw_df = df.copy()

# Replace missing-value markers
df = df.replace("--", pd.NA)

# Remove columns with no usable observations
empty_cols = df.columns[df.isna().all()].tolist()

print("Completely empty columns:", empty_cols)

df = df.drop(columns=empty_cols)

num_cols = [
    'sol', 'ls', 'min_temp', 'max_temp',
    'pressure', 'min_gts_temp', 'max_gts_temp'
]

df[num_cols] = df[num_cols].apply(
    pd.to_numeric,
    errors='coerce'
)

df['terrestrial_date'] = pd.to_datetime(
    df['terrestrial_date'],
    errors='coerce'
)

print("\n--- UPDATED DATA TYPES ---")
print(df.dtypes)

print("\n--- MISSING VALUES ---")
print(df.isna().sum())

print("\n--- SOL RANGE ---")
print("Minimum:", df['sol'].min())
print("Maximum:", df['sol'].max())

print("\n--- DUPLICATE SOLS ---")
print(df['sol'].duplicated().sum())

print("\n--- DATASET SHAPE ---")
print(df.shape)

df = df.sort_values('sol').reset_index(drop=True)

print(df[['sol', 'terrestrial_date', 'ls']].head())
print("\nLast 5 observations:")
print(df[['sol', 'terrestrial_date', 'ls']].tail())

rolling = df['min_temp'].rolling(
    window=15,
    center=True,
    min_periods=5
).median()

df['min_temp_outlier'] = (
    (df['min_temp'] - rolling).abs() > 15
)

print("Suspicious readings:",
      df['min_temp_outlier'].sum())

print("\nFlagged observations:")
print(
    df.loc[
        df['min_temp_outlier'],
        ['sol', 'terrestrial_date', 'min_temp']
    ]
)

# Examine observations around flagged readings

flagged_indices = df.index[df['min_temp_outlier']]

for idx in flagged_indices[:10]:

    print("\n----------------------------")
    print("Flagged observation at index:", idx)

    start = max(0, idx - 2)
    end = min(len(df), idx + 3)

    print(
        df.loc[
            start:end,
            ['sol', 'min_temp', 'max_temp',
             'pressure', 'min_gts_temp', 'max_gts_temp']
        ]
    )  

print("\n--- OUTLIER DISTRIBUTION ---")

print(
    df.loc[df['min_temp_outlier']]
      .groupby('min_temp')
      .size()
      .sort_values(ascending=False)
)

print("\n--- OUTLIERS BY YEAR ---")

print(
    df.loc[df['min_temp_outlier']]
      .groupby(df['terrestrial_date'].dt.year)
      .size()
)

# Preserve all original observations
df_analysis = df.copy()

# Count flagged readings
flagged_count = df_analysis['min_temp_outlier'].sum()

# Mark suspicious minimum temperatures as missing
df_analysis.loc[
    df_analysis['min_temp_outlier'],
    'min_temp'
] = float('nan')

print("Original observations:", len(df))
print("Flagged min temperature readings:", flagged_count)
print("Remaining valid min temperatures:", df_analysis['min_temp'].notna().sum())
print("Rows retained:", len(df_analysis))

plt.figure(figsize=(12, 5))

plt.plot(
    df['sol'],
    df['min_temp'],
    label='Original minimum temperature',
    alpha=0.5
)

plt.scatter(
    df.loc[df['min_temp_outlier'], 'sol'],
    df.loc[df['min_temp_outlier'], 'min_temp'],
    color='red',
    label='Flagged observations',
    s=20
)

plt.xlabel('Martian sol')
plt.ylabel('Minimum temperature (°C)')
plt.title('Curiosity Mars Weather: Minimum Temperature Anomalies')

plt.legend()
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(12, 5))

plt.scatter(
    df_analysis['ls'],
    df_analysis['pressure'],
    s=8,
    alpha=0.5
)

plt.xlabel('Solar longitude (degrees)')
plt.ylabel('Atmospheric pressure (Pa)')
plt.title('Gale Crater Atmospheric Pressure Across Martian Seasons')

plt.grid(alpha=0.3)
plt.show()

df_analysis['temp_range'] = (
    df_analysis['max_temp'] - df_analysis['min_temp']
)

plt.figure(figsize=(12, 5))

plt.scatter(
    df_analysis['sol'],
    df_analysis['temp_range'],
    s=8,
    alpha=0.5
)

plt.xlabel('Martian sol')
plt.ylabel('Daily Temperature Range (°C)')
plt.title('Curiosity Mars Weather: Daily Temperature Range')
plt.grid(alpha=0.3)
plt.show()

small_ranges = df_analysis[
    df_analysis['temp_range'] < 25
]

print("Unusually low temperature ranges:")
print(
    small_ranges[
        ['sol', 'terrestrial_date', 'min_temp',
         'max_temp', 'temp_range']
    ]
)

print("\nTotal observations:", len(small_ranges))


print(
    small_ranges[
        ['sol', 'terrestrial_date', 'ls',
         'min_temp', 'max_temp', 'temp_range',
         'pressure', 'min_temp_outlier']
    ].to_string(index=False)
)

df_analysis.to_csv(
    "mars_weather_cleaned.csv",
    index=False
)

print("Cleaned dataset exported successfully!")