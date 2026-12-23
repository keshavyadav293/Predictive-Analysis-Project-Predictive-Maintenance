from src.components.data_ingestion import load_data

data_path = "data/raw/train_FD001.txt"

df = load_data(data_path)

print("\nTraining data loaded successfully!")
print("Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())
