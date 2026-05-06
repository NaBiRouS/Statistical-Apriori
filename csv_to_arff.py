import pandas as pd

def csv_to_arff(csv_file, arff_file, relation_name="dataset"):
    # Load CSV file
    df = pd.read_csv(csv_file, encoding="ISO-8859-1")
    
    # Open the ARFF file for writing
    with open(arff_file, "w") as f:
        # Write the relation name
        f.write(f"@RELATION {relation_name}\n\n")
        
        # Write attribute declarations
        for column in df.columns:
            unique_vals = df[column].dropna().unique()
            
            # Check if column is categorical or numeric
            if df[column].dtype == 'object' or len(unique_vals) < 20:  # Assume categorical if few unique values
                categories = ", ".join(f"'{val}'" for val in unique_vals)
                f.write(f"@ATTRIBUTE {column} {{{categories}}}\n")
            else:
                f.write(f"@ATTRIBUTE {column} NUMERIC\n")
        
        # Write data section
        f.write("\n@DATA\n")
        for _, row in df.iterrows():
            f.write(",".join(map(str, row.values)) + "\n")

# Convert CSV to ARFF
csv_to_arff("Medicalpremium_binary_fr.csv", "Medicalpremium_binary_fr.arff")
print("Conversion complete! ✅")
