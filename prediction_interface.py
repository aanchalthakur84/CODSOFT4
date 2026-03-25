import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class SalesPredictionInterface:
    def __init__(self, model, feature_names):
        """Initialize the prediction interface."""
        self.model = model
        self.feature_names = feature_names
        self.scaler = StandardScaler()
        
        # Create the main window
        self.root = tk.Tk()
        self.root.title("Sales Prediction Interface")
        self.root.geometry("800x600")
        
        # Store input variables
        self.input_vars = {}
        
    def create_input_widgets(self):
        """Create input widgets for all features."""
        # Title
        title_label = ttk.Label(self.root, text="Sales Prediction System", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=3, pady=20)
        
        # Input frame
        input_frame = ttk.LabelFrame(self.root, text="Input Advertising Spend", padding=10)
        input_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        
        # Feature descriptions and input fields
        features_info = {
            'tv_spend': ('TV Advertising Spend ($)', 'Enter amount spent on TV advertising'),
            'radio_spend': ('Radio Advertising Spend ($)', 'Enter amount spent on radio advertising'),
            'social_media_spend': ('Social Media Spend ($)', 'Enter amount spent on social media'),
            'newspaper_spend': ('Newspaper Spend ($)', 'Enter amount spent on newspaper advertising'),
            'promotion': ('Promotion (0=No, 1=Yes)', 'Is there a promotion running?'),
            'season_encoded': ('Season', 'Select the current season')
        }
        
        row = 0
        for feature, (label, tooltip) in features_info.items():
            # Label
            ttk.Label(input_frame, text=label + ":").grid(row=row, column=0, sticky="w", pady=5)
            
            if feature == 'season_encoded':
                # Dropdown for season
                self.input_vars[feature] = tk.StringVar(value="1")
                season_combo = ttk.Combobox(input_frame, textvariable=self.input_vars[feature], 
                                          values=["0", "1", "2", "3"], state="readonly", width=15)
                season_combo.grid(row=row, column=1, pady=5, padx=5)
                ttk.Label(input_frame, text="(0=Fall, 1=Spring, 2=Summer, 3=Winter)", 
                         font=('Arial', 8)).grid(row=row, column=2, sticky="w")
            elif feature == 'promotion':
                # Dropdown for promotion
                self.input_vars[feature] = tk.StringVar(value="0")
                promo_combo = ttk.Combobox(input_frame, textvariable=self.input_vars[feature], 
                                         values=["0", "1"], state="readonly", width=15)
                promo_combo.grid(row=row, column=1, pady=5, padx=5)
                ttk.Label(input_frame, text="(0=No, 1=Yes)", font=('Arial', 8)).grid(row=row, column=2, sticky="w")
            else:
                # Entry field for numerical inputs
                self.input_vars[feature] = tk.StringVar(value="0")
                entry = ttk.Entry(input_frame, textvariable=self.input_vars[feature], width=20)
                entry.grid(row=row, column=1, pady=5, padx=5)
                
                # Add default value suggestions
                if feature == 'tv_spend':
                    entry.insert(0, "100")
                elif feature == 'radio_spend':
                    entry.insert(0, "25")
                elif feature == 'social_media_spend':
                    entry.insert(0, "50")
                elif feature == 'newspaper_spend':
                    entry.insert(0, "20")
            
            row += 1
        
        # Buttons frame
        button_frame = ttk.Frame(self.root)
        button_frame.grid(row=2, column=0, pady=20)
        
        # Predict button
        predict_btn = ttk.Button(button_frame, text="Predict Sales", command=self.predict_sales)
        predict_btn.grid(row=0, column=0, padx=5)
        
        # Clear button
        clear_btn = ttk.Button(button_frame, text="Clear", command=self.clear_inputs)
        clear_btn.grid(row=0, column=1, padx=5)
        
        # Sample data button
        sample_btn = ttk.Button(button_frame, text="Load Sample Data", command=self.load_sample_data)
        sample_btn.grid(row=0, column=2, padx=5)
        
        # Results frame
        self.results_frame = ttk.LabelFrame(self.root, text="Prediction Results", padding=10)
        self.results_frame.grid(row=3, column=0, padx=20, pady=10, sticky="ew")
        
        # Result label
        self.result_label = ttk.Label(self.results_frame, text="Enter values and click 'Predict Sales'", 
                                     font=('Arial', 12))
        self.result_label.grid(row=0, column=0, pady=10)
        
        # Visualization frame
        self.viz_frame = ttk.LabelFrame(self.root, text="Sales Breakdown", padding=10)
        self.viz_frame.grid(row=4, column=0, padx=20, pady=10, sticky="ew")
        
    def predict_sales(self):
        """Make prediction based on input values."""
        try:
            # Collect input values
            input_values = []
            feature_order = ['tv_spend', 'radio_spend', 'social_media_spend', 
                           'newspaper_spend', 'promotion', 'season_encoded']
            
            for feature in feature_order:
                value = float(self.input_vars[feature].get())
                input_values.append(value)
            
            # Convert to DataFrame
            input_df = pd.DataFrame([input_values], columns=feature_order)
            
            # Scale numerical features (same as training)
            numerical_features = ['tv_spend', 'radio_spend', 'social_media_spend', 'newspaper_spend']
            
            # Fit scaler on the current input (for demonstration)
            # In practice, you should use the same scaler from training
            input_df[numerical_features] = self.scaler.fit_transform(input_df[numerical_features])
            
            # Make prediction
            prediction = self.model.predict(input_df)[0]
            
            # Display result
            self.result_label.config(text=f"Predicted Sales: ${prediction:,.2f}")
            
            # Create visualization
            self.create_visualization(input_values, prediction)
            
        except ValueError as e:
            messagebox.showerror("Input Error", "Please enter valid numerical values for all fields.")
        except Exception as e:
            messagebox.showerror("Prediction Error", f"An error occurred: {str(e)}")
    
    def create_visualization(self, input_values, prediction):
        """Create a bar chart showing the advertising spend breakdown."""
        # Clear previous visualization
        for widget in self.viz_frame.winfo_children():
            widget.destroy()
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 4))
        
        # Categories and values
        categories = ['TV', 'Radio', 'Social Media', 'Newspaper']
        spends = input_values[:4]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
        # Create bar chart
        bars = ax.bar(categories, spends, color=colors, alpha=0.7)
        
        # Customize the plot
        ax.set_title('Advertising Spend Breakdown', fontsize=12, fontweight='bold')
        ax.set_ylabel('Spend ($)', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, spends):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(spends)*0.01,
                   f'${value:.0f}', ha='center', va='bottom', fontsize=9)
        
        # Add total spend
        total_spend = sum(spends)
        ax.text(0.5, 0.95, f'Total Ad Spend: ${total_spend:.2f}\nPredicted Sales: ${prediction:.2f}', 
               transform=ax.transAxes, ha='center', va='top', fontsize=10,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        # Embed in tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.viz_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def clear_inputs(self):
        """Clear all input fields."""
        for feature, var in self.input_vars.items():
            if feature in ['tv_spend', 'radio_spend', 'social_media_spend', 'newspaper_spend']:
                var.set("0")
            elif feature == 'promotion':
                var.set("0")
            elif feature == 'season_encoded':
                var.set("1")
        
        self.result_label.config(text="Enter values and click 'Predict Sales'")
        
        # Clear visualization
        for widget in self.viz_frame.winfo_children():
            widget.destroy()
    
    def load_sample_data(self):
        """Load sample data for demonstration."""
        sample_data = {
            'tv_spend': "150",
            'radio_spend': "30",
            'social_media_spend': "75",
            'newspaper_spend': "25",
            'promotion': "1",
            'season_encoded': "2"  # Summer
        }
        
        for feature, value in sample_data.items():
            self.input_vars[feature].set(value)
    
    def launch_interface(self):
        """Launch the GUI interface."""
        self.create_input_widgets()
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(4, weight=1)
        
        # Start the GUI
        self.root.mainloop()

def create_cli_interface():
    """Create a command-line interface for predictions."""
    print("\n" + "="*50)
    print("COMMAND-LINE SALES PREDICTION")
    print("="*50)
    
    try:
        # Load the trained model
        model = joblib.load('best_sales_model.pkl')
        
        print("\nEnter advertising spend values (or 'quit' to exit):")
        
        while True:
            try:
                print("\n" + "-"*30)
                tv_spend = float(input("TV Advertising Spend ($): "))
                radio_spend = float(input("Radio Advertising Spend ($): "))
                social_spend = float(input("Social Media Spend ($): "))
                newspaper_spend = float(input("Newspaper Spend ($): "))
                
                promotion = int(input("Promotion (0=No, 1=Yes): "))
                season = int(input("Season (0=Fall, 1=Spring, 2=Summer, 3=Winter): "))
                
                # Create input array
                input_data = np.array([[tv_spend, radio_spend, social_spend, 
                                      newspaper_spend, promotion, season]])
                
                # Scale numerical features
                scaler = StandardScaler()
                input_data[:, :4] = scaler.fit_transform(input_data[:, :4])
                
                # Make prediction
                prediction = model.predict(input_data)[0]
                
                print(f"\n🎯 PREDICTED SALES: ${prediction:,.2f}")
                print(f"📊 Total Ad Spend: ${tv_spend + radio_spend + social_spend + newspaper_spend:,.2f}")
                
            except ValueError:
                print("Invalid input. Please enter numerical values.")
            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
                
    except FileNotFoundError:
        print("Error: Trained model not found. Please run the main script first.")
    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    # Test the CLI interface
    create_cli_interface()
