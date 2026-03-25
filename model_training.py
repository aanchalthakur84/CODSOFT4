import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import warnings
warnings.filterwarnings('ignore')

class SalesPredictionModel:
    def __init__(self):
        """Initialize the sales prediction model."""
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        self.trained_models = {}
        self.model_scores = {}
        
    def train_models(self, X_train, y_train):
        """Train all models and store results."""
        print("=== TRAINING MODELS ===")
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train the model
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            # Perform cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                      scoring='neg_mean_squared_error')
            cv_rmse = np.sqrt(-cv_scores)
            
            print(f"  Cross-validation RMSE: {cv_rmse.mean():.2f} (+/- {cv_rmse.std() * 2:.2f})")
            
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models on test set."""
        print("\n=== MODEL EVALUATION ===")
        
        results = []
        
        for name, model in self.trained_models.items():
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Store results
            self.model_scores[name] = {
                'MSE': mse,
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2
            }
            
            results.append({
                'Model': name,
                'RMSE': rmse,
                'MAE': mae,
                'R²': r2
            })
            
            print(f"\n{name}:")
            print(f"  RMSE: {rmse:.2f}")
            print(f"  MAE: {mae:.2f}")
            print(f"  R²: {r2:.4f}")
            
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        
        # Visualize results
        self._visualize_model_comparison(results_df)
        
        return results_df
    
    def _visualize_model_comparison(self, results_df):
        """Create comparison plots for model performance."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # RMSE comparison
        sns.barplot(data=results_df, x='Model', y='RMSE', ax=ax1)
        ax1.set_title('Model Comparison - RMSE')
        ax1.set_ylabel('Root Mean Squared Error')
        ax1.tick_params(axis='x', rotation=45)
        
        # R² comparison
        sns.barplot(data=results_df, x='Model', y='R²', ax=ax2)
        ax2.set_title('Model Comparison - R² Score')
        ax2.set_ylabel('R² Score')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def analyze_feature_importance(self, X_train, feature_names):
        """Analyze and visualize feature importance for tree-based models."""
        print("\n=== FEATURE IMPORTANCE ===")
        
        # Get feature importance from Random Forest
        rf_model = self.trained_models['Random Forest']
        rf_importance = rf_model.feature_importances_
        
        # Get feature importance from Gradient Boosting
        gb_model = self.trained_models['Gradient Boosting']
        gb_importance = gb_model.feature_importances_
        
        # Create DataFrame for visualization
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Random Forest': rf_importance,
            'Gradient Boosting': gb_importance
        })
        
        # Sort by Random Forest importance
        importance_df = importance_df.sort_values('Random Forest', ascending=False)
        
        print("Feature Importance (Random Forest):")
        for _, row in importance_df.iterrows():
            print(f"  {row['Feature']}: {row['Random Forest']:.4f}")
        
        # Visualize feature importance
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Random Forest importance
        sns.barplot(data=importance_df, x='Random Forest', y='Feature', ax=ax1)
        ax1.set_title('Feature Importance - Random Forest')
        
        # Gradient Boosting importance
        importance_df_gb = importance_df.sort_values('Gradient Boosting', ascending=False)
        sns.barplot(data=importance_df_gb, x='Gradient Boosting', y='Feature', ax=ax2)
        ax2.set_title('Feature Importance - Gradient Boosting')
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance_df
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Perform hyperparameter tuning for the best performing model."""
        print("\n=== HYPERPARAMETER TUNING ===")
        
        # Focus on Random Forest (usually performs well)
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = RandomForestRegressor(random_state=42)
        grid_search = GridSearchCV(rf, param_grid, cv=5, 
                                 scoring='neg_mean_squared_error', n_jobs=-1)
        
        print("Tuning Random Forest hyperparameters...")
        grid_search.fit(X_train, y_train)
        
        best_params = grid_search.best_params_
        best_score = np.sqrt(-grid_search.best_score_)
        
        print(f"Best parameters: {best_params}")
        print(f"Best CV RMSE: {best_score:.2f}")
        
        # Train the best model
        best_model = RandomForestRegressor(**best_params, random_state=42)
        best_model.fit(X_train, y_train)
        
        self.trained_models['Tuned Random Forest'] = best_model
        
        return best_model, best_params
    
    def visualize_predictions(self, X_test, y_test, model_name='Random Forest'):
        """Visualize predictions vs actual values."""
        model = self.trained_models[model_name]
        y_pred = model.predict(X_test)
        
        # Create prediction vs actual plot
        plt.figure(figsize=(10, 6))
        
        plt.scatter(y_test, y_pred, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Sales')
        plt.ylabel('Predicted Sales')
        plt.title(f'Actual vs Predicted Sales - {model_name}')
        plt.grid(True, alpha=0.3)
        
        # Add R² score to plot
        r2 = r2_score(y_test, y_pred)
        plt.text(0.05, 0.95, f'R² = {r2:.4f}', transform=plt.gca().transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('predictions_vs_actual.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Residual plot
        residuals = y_test - y_pred
        
        plt.figure(figsize=(10, 6))
        plt.scatter(y_pred, residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Sales')
        plt.ylabel('Residuals')
        plt.title(f'Residual Plot - {model_name}')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('residual_plot.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_best_model(self, model_name='Random Forest', filename='best_sales_model.pkl'):
        """Save the best performing model."""
        if model_name in self.trained_models:
            joblib.dump(self.trained_models[model_name], filename)
            print(f"\nModel saved as {filename}")
        else:
            print(f"Model {model_name} not found in trained models.")
    
    def run_complete_training(self, X_train, X_test, y_train, y_test, feature_names):
        """Run complete model training and evaluation pipeline."""
        # Train all models
        self.train_models(X_train, y_train)
        
        # Evaluate models
        results_df = self.evaluate_models(X_test, y_test)
        
        # Analyze feature importance
        importance_df = self.analyze_feature_importance(X_train, feature_names)
        
        # Hyperparameter tuning
        best_model, best_params = self.hyperparameter_tuning(X_train, y_train)
        
        # Evaluate the tuned model
        y_pred_tuned = best_model.predict(X_test)
        tuned_r2 = r2_score(y_test, y_pred_tuned)
        tuned_rmse = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
        
        print(f"\nTuned Random Forest Performance:")
        print(f"  RMSE: {tuned_rmse:.2f}")
        print(f"  R²: {tuned_r2:.4f}")
        
        # Visualize predictions
        self.visualize_predictions(X_test, y_test, 'Tuned Random Forest')
        
        # Save the best model
        self.save_best_model('Tuned Random Forest')
        
        return results_df, importance_df, best_model

if __name__ == "__main__":
    # This would be called from the main script
    pass
