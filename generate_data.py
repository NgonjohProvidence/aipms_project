from data.data_generator import DataGenerator

# Generate with custom parameters
generator = DataGenerator(num_servers=10, days=7)
df = generator.generate_dataset()
df.to_csv('data.csv', index=False)

print(f"✅ Generated {len(df)} records")
print(f"   Columns: {list(df.columns)}")
print(f"   Sample data:")
print(df.head())