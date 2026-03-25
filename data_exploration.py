import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class SalesDataExplorer:
    def __init__(self, data_path='sales_data.csv'):
        """Initialize the data explorer with sales data."""
        self.data = pd.read_csv(data_path)
        self.data['date'] = pd.to_datetime(self.data['date'])
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def basic_info(self):
        """Display basic information about the dataset."""
        print("=== DATASET OVERVIEW ===")
        print(f"Shape: {self.data.shape}")
        print(f"\nColumns: {list(self.data.columns)}")
        print(f"\nData types:")
        print(self.data.dtypes)
        print(f"\nMissing values:")
        print(self.data.isnull().sum())
        print(f"\nFirst few rows:")
        print(self.data.head())
        
    def descriptive_statistics(self):
        """Display descriptive statistics for numerical columns."""
        print("\n=== DESCRIPTIVE STATISTICS ===")
        numerical_cols = ['tv_spend', 'radio_spend', 'social_media_spend', 
                         'newspaper_spend', 'total_sales']
        print(self.data[numerical_cols].describe())
        
    def correlation_analysis(self):
        """Analyze correlations between features and target."""
        print("\n=== CORRELATION ANALYSIS ===")
        numerical_cols = ['tv_spend', 'radio_spend', 'social_media_spend', 
                         'newspaper_spend', 'total_sales']
        correlation_matrix = self.data[numerical_cols].corr()
        
        print("Correlation with Total Sales:")
        print(correlation_matrix['total_sales'].sort_values(ascending=False))
        
        return correlation_matrix
    
    def visualize_correlations(self, correlation_matrix):
        """Create correlation heatmap."""
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f')
        plt.title('Correlation Matrix of Advertising Spend and Sales')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def visualize_distributions(self):
        """Create distribution plots for all numerical variables."""
        numerical_cols = ['tv_spend', 'radio_spend', 'social_media_spend', 
                         'newspaper_spend', 'total_sales']
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, col in enumerate(numerical_cols):
            sns.histplot(self.data[col], kde=True, ax=axes[i])
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel('')
            
        # Remove empty subplot
        axes[-1].remove()
        
        plt.tight_layout()
        plt.savefig('distributions.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def visualize_relationships(self):
        """Create scatter plots to show relationships with sales."""
        numerical_cols = ['tv_spend', 'radio_spend', 'social_media_spend', 
                         'newspaper_spend']
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for i, col in enumerate(numerical_cols):
            sns.scatterplot(data=self.data, x=col, y='total_sales', ax=axes[i])
            axes[i].set_title(f'{col} vs Total Sales')
            
        plt.tight_layout()
        plt.savefig('relationships.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def seasonal_analysis(self):
        """Analyze sales by season and promotion."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Seasonal analysis
        seasonal_sales = self.data.groupby('season')['total_sales'].mean()
        sns.barplot(x=seasonal_sales.index, y=seasonal_sales.values, ax=ax1)
        ax1.set_title('Average Sales by Season')
        ax1.set_xlabel('Season')
        ax1.set_ylabel('Average Sales')
        
        # Promotion analysis
        promotion_sales = self.data.groupby('promotion')['total_sales'].mean()
        sns.barplot(x=promotion_sales.index, y=promotion_sales.values, ax=ax2)
        ax2.set_title('Average Sales by Promotion')
        ax2.set_xlabel('Promotion (0=No, 1=Yes)')
        ax2.set_ylabel('Average Sales')
        
        plt.tight_layout()
        plt.savefig('seasonal_promotion_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def preprocess_data(self):
        """Preprocess data for modeling."""
        # Create a copy for preprocessing
        processed_data = self.data.copy()
        
        # Encode categorical variables
        processed_data['season_encoded'] = self.label_encoder.fit_transform(processed_data['season'])
        
        # Select features for modeling
        feature_columns = ['tv_spend', 'radio_spend', 'social_media_spend', 
                          'newspaper_spend', 'promotion', 'season_encoded']
        
        X = processed_data[feature_columns]
        y = processed_data['total_sales']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale numerical features
        numerical_features = ['tv_spend', 'radio_spend', 'social_media_spend', 'newspaper_spend']
        
        X_train[numerical_features] = self.scaler.fit_transform(X_train[numerical_features])
        X_test[numerical_features] = self.scaler.transform(X_test[numerical_features])
        
        print(f"\n=== DATA PREPROCESSING ===")
        print(f"Training set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        print(f"Features: {list(X.columns)}")
        
        return X_train, X_test, y_train, y_test, feature_columns
    
    def run_full_exploration(self):
        """Run complete data exploration pipeline."""
        self.basic_info()
        self.descriptive_statistics()
        
        correlation_matrix = self.correlation_analysis()
        self.visualize_correlations(correlation_matrix)
        self.visualize_distributions()
        self.visualize_relationships()
        self.seasonal_analysis()
        
        return self.preprocess_data()

if __name__ == "__main__":
    # Run data exploration
    explorer = SalesDataExplorer()
    X_train, X_test, y_train, y_test, features = explorer.run_full_exploration()
