#!/usr/bin/env python3
"""
Sales Prediction Using Python
Main script to run the complete sales prediction pipeline
"""

import sys
import os
from data_exploration import SalesDataExplorer
from model_training import SalesPredictionModel
from prediction_interface import SalesPredictionInterface

def main():
    """Main function to run the complete sales prediction pipeline."""
    
    print("=" * 60)
    print("SALES PREDICTION USING PYTHON")
    print("Complete Machine Learning Pipeline")
    print("=" * 60)
    
    # Step 1: Data Exploration and Preprocessing
    print("\n🔍 STEP 1: DATA EXPLORATION AND PREPROCESSING")
    print("-" * 50)
    
    explorer = SalesDataExplorer()
    X_train, X_test, y_train, y_test, feature_names = explorer.run_full_exploration()
    
    # Step 2: Model Training and Evaluation
    print("\n🤖 STEP 2: MODEL TRAINING AND EVALUATION")
    print("-" * 50)
    
    model_trainer = SalesPredictionModel()
    results_df, importance_df, best_model = model_trainer.run_complete_training(
        X_train, X_test, y_train, y_test, feature_names
    )
    
    # Display final results
    print("\n📊 FINAL RESULTS SUMMARY")
    print("-" * 50)
    print("\nModel Performance Comparison:")
    print(results_df.to_string(index=False))
    
    print(f"\nBest Model: Tuned Random Forest")
    print(f"Features used: {feature_names}")
    
    # Step 3: Launch Prediction Interface
    print("\n💡 STEP 3: INTERACTIVE PREDICTION INTERFACE")
    print("-" * 50)
    
    # Create and launch the prediction interface
    interface = SalesPredictionInterface(best_model, feature_names)
    interface.launch_interface()
    
    print("\n✅ PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    main()
