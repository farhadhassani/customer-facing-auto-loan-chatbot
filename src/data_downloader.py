"""
CFPB Consumer Complaint Data Downloader
Downloads and filters auto loan complaint data from CFPB Consumer Complaint Database
"""

import requests
import pandas as pd
import os
from pathlib import Path

def download_cfpb_complaints(output_dir="data", product_filter="Auto loan"):
    """
    Download CFPB consumer complaint data and filter for auto loans
    
    Args:
        output_dir: Directory to save the downloaded data
        product_filter: Product type to filter (default: "Auto loan")
    """
    # CFPB Consumer Complaint Database API endpoint
    # Note: The actual API endpoint may vary. This is a placeholder.
    # Users should download from: https://www.consumerfinance.gov/data-research/consumer-complaints/
    
    url = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading CFPB complaint data...")
    try:
        # Download the file
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        zip_path = output_path / "complaints.csv.zip"
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"Downloaded to {zip_path}")
        
        # Extract and filter
        import zipfile
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_path)
        
        # Read the CSV
        csv_path = output_path / "complaints.csv"
        if csv_path.exists():
            print("Loading and filtering data...")
            df = pd.read_csv(csv_path, low_memory=False)
            
            # Filter for auto loans
            if 'Product' in df.columns:
                auto_loans = df[df['Product'].str.contains(product_filter, case=False, na=False)]
                output_file = output_path / "auto_loan_complaints.csv"
                auto_loans.to_csv(output_file, index=False)
                print(f"Filtered {len(auto_loans)} auto loan complaints saved to {output_file}")
                return output_file
            else:
                print("Warning: 'Product' column not found. Saving full dataset.")
                return csv_path
        else:
            print(f"Warning: Could not find extracted CSV file")
            return None
            
    except Exception as e:
        print(f"Error downloading data: {e}")
        print("\nAlternative: Manually download from:")
        print("https://www.consumerfinance.gov/data-research/consumer-complaints/")
        print("Filter for 'Auto loan' product and save as 'auto_loan_complaints.csv'")
        return None

if __name__ == "__main__":
    download_cfpb_complaints()

