import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_sales_data(num_samples=1000, random_seed=42):
    """
    Generate synthetic advertising spend and sales data for regression modeling.
    
    Args:
        num_samples (int): Number of data points to generate
        random_seed (int): Random seed for reproducibility
    
    Returns:
        pd.DataFrame: DataFrame with advertising spend and sales data
    """
    np.random.seed(random_seed)
    random.seed(random_seed)
    
    # Generate base advertising spend values
    tv_spend = np.random.uniform(0, 300, num_samples)
    radio_spend = np.random.uniform(0, 50, num_samples)
    social_media_spend = np.random.uniform(0, 100, num_samples)
    newspaper_spend = np.random.uniform(0, 80, num_samples)
    
    # Generate sales with some realistic relationships
    # Base sales + weighted advertising effects + noise
    base_sales = 50
    tv_effect = tv_spend * 0.45
    radio_effect = radio_spend * 0.35
    social_effect = social_media_spend * 0.25
    newspaper_effect = newspaper_spend * 0.15
    
    # Add some interaction effects
    tv_radio_interaction = (tv_spend * radio_spend) * 0.001
    
    # Add random noise
    noise = np.random.normal(0, 20, num_samples)
    
    # Calculate total sales
    sales = (base_sales + tv_effect + radio_effect + social_effect + 
             newspaper_effect + tv_radio_interaction + noise)
    
    # Ensure sales are positive
    sales = np.maximum(sales, 0)
    
    # Create dates
    start_date = datetime(2020, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(num_samples)]
    
    # Create DataFrame
    data = pd.DataFrame({
        'date': dates,
        'tv_spend': tv_spend,
        'radio_spend': radio_spend,
        'social_media_spend': social_media_spend,
        'newspaper_spend': newspaper_spend,
        'total_sales': sales
    })
    
    # Add some categorical features
    data['season'] = data['date'].dt.month % 12 // 3 + 1
    data['season'] = data['season'].map({1: 'Winter', 2: 'Spring', 3: 'Summer', 4: 'Fall'})
    
    # Add promotion indicator
    data['promotion'] = np.random.choice([0, 1], num_samples, p=[0.7, 0.3])
    
    return data

def save_data(data, filename='sales_data.csv'):
    """Save the generated data to a CSV file."""
    data.to_csv(filename, index=False)
    print(f"Data saved to {filename}")
    print(f"Shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    print("\nFirst few rows:")
    print(data.head())
    print("\nData summary:")
    print(data.describe())

if __name__ == "__main__":
    # Generate and save the data
    sales_data = generate_sales_data(1000)
    save_data(sales_data, 'sales_data.csv')
