# Sales Prediction Using Python

A comprehensive machine learning project for predicting sales based on advertising spend data using various regression models.

## 📊 Project Overview

This project demonstrates a complete machine learning pipeline for sales prediction, including:
- Data generation and preprocessing
- Exploratory data analysis and visualization
- Multiple regression model training and evaluation
- Hyperparameter tuning
- Interactive prediction interface

## 🚀 Features

- **Multiple Regression Models**: Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting
- **Comprehensive Data Analysis**: Correlation analysis, feature importance, seasonal trends
- **Interactive GUI**: User-friendly interface for making predictions
- **Model Evaluation**: Cross-validation, hyperparameter tuning, performance metrics
- **Visualization**: Charts and graphs for data exploration and results

## 📁 Project Structure

```
sales_prediction/
├── main.py                 # Main script to run the complete pipeline
├── data_generator.py       # Generate synthetic advertising and sales data
├── data_exploration.py     # Data preprocessing and exploratory analysis
├── model_training.py       # Model training, evaluation, and tuning
├── prediction_interface.py # GUI and CLI interfaces for predictions
├── requirements.txt        # Python dependencies
├── sales_data.csv         # Generated dataset (auto-created)
└── README.md              # This file
```

## 🛠️ Installation

1. Clone or download the project
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## 🎯 Usage

### Run Complete Pipeline

To run the entire machine learning pipeline from data generation to model training:

```bash
python main.py
```

This will:
1. Generate synthetic advertising and sales data
2. Perform exploratory data analysis
3. Train and evaluate multiple regression models
4. Tune the best model
5. Launch the interactive prediction interface

### Individual Components

You can also run individual components:

```bash
# Generate data only
python data_generator.py

# Run data exploration only
python data_exploration.py

# Use command-line prediction interface
python prediction_interface.py
```

## 📈 Models and Performance

The project implements and compares several regression models:

1. **Linear Regression**: Baseline model
2. **Ridge Regression**: Linear model with L2 regularization
3. **Lasso Regression**: Linear model with L1 regularization
4. **Random Forest**: Ensemble tree-based model
5. **Gradient Boosting**: Boosting ensemble model

### Performance Metrics

Each model is evaluated using:
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score (Coefficient of Determination)
- Cross-validation scores

## 🎨 Features and Variables

The dataset includes the following features:

- **tv_spend**: Amount spent on TV advertising ($)
- **radio_spend**: Amount spent on radio advertising ($)
- **social_media_spend**: Amount spent on social media advertising ($)
- **newspaper_spend**: Amount spent on newspaper advertising ($)
- **promotion**: Binary indicator for promotional activities (0=No, 1=Yes)
- **season**: Categorical variable for seasons (Fall, Spring, Summer, Winter)

**Target Variable:**
- **total_sales**: Total sales revenue ($)

## 🖥️ Interactive Interface

The project includes both GUI and CLI interfaces:

### GUI Interface
- User-friendly input forms
- Real-time prediction visualization
- Advertising spend breakdown charts
- Sample data loading for testing

### CLI Interface
- Command-line prediction tool
- Batch prediction capability
- Integration with other scripts

## 📊 Visualizations

The project generates various visualizations:

- **Correlation Heatmap**: Shows relationships between variables
- **Distribution Plots**: Displays data distributions
- **Scatter Plots**: Relationships between advertising spend and sales
- **Feature Importance**: Most important predictors
- **Model Comparison**: Performance comparison across models
- **Prediction vs Actual**: Model accuracy visualization
- **Residual Plots**: Error analysis

## 🔧 Customization

### Adding New Models

To add a new regression model:

1. Import the model in `model_training.py`
2. Add it to the `models` dictionary
3. The framework will automatically train and evaluate it

### Modifying Features

To add or modify features:

1. Update the `generate_sales_data()` function in `data_generator.py`
2. Adjust the preprocessing pipeline in `data_exploration.py`
3. Update the feature list in the prediction interface

### Hyperparameter Tuning

Modify the `param_grid` in `model_training.py` to customize hyperparameter search space.

## 📋 Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- tkinter (usually included with Python)

## 🎓 Learning Objectives

This project demonstrates:
- Complete ML pipeline development
- Data preprocessing and feature engineering
- Model selection and evaluation
- Hyperparameter optimization
- Interactive application development
- Data visualization techniques

## 🔍 Sample Output

When you run the complete pipeline, you'll see:

1. **Data Exploration**: Statistical summaries and visualizations
2. **Model Training**: Training progress and cross-validation scores
3. **Performance Comparison**: Model ranking and metrics
4. **Feature Importance**: Key predictors identification
5. **Interactive Interface**: GUI for making predictions

## 🤝 Contributing

Feel free to:
- Report issues or bugs
- Suggest improvements
- Add new features
- Share your modifications

## 📄 License

This project is open-source and available under the MIT License.

---

**Happy Predicting! 🚀**
