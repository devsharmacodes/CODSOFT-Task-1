"""
Titanic Survival Prediction Model
==================================
A comprehensive machine learning model to predict passenger survival on the Titanic
using multiple algorithms and evaluation metrics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)

# Import ML algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

class TitanicSurvivalPredictor:
    """
    A comprehensive Titanic survival prediction system with multiple ML algorithms.
    """
    
    def __init__(self, data_path):
        """Initialize the predictor with data path."""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """Load the Titanic dataset."""
        print("Loading Titanic dataset...")
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df
    
    def explore_data(self):
        """Perform exploratory data analysis."""
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        print("\nDataset Info:")
        print(self.df.info())
        
        print("\nFirst few rows:")
        print(self.df.head())
        
        print("\nStatistical Summary:")
        print(self.df.describe())
        
        print("\nMissing Values:")
        print(self.df.isnull().sum())
        
        print(f"\nSurvival Rate: {self.df['Survived'].mean():.2%}")
        print(f"Survival Count:\n{self.df['Survived'].value_counts()}")
        
    def preprocess_data(self):
        """Clean and preprocess the data."""
        print("\n" + "="*60)
        print("DATA PREPROCESSING")
        print("="*60)
        
        df = self.df.copy()
        
        # Handle missing values
        print("\nHandling missing values...")
        df['Age'].fillna(df['Age'].median(), inplace=True)
        df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
        df['Fare'].fillna(df['Fare'].median(), inplace=True)
        
        # Drop columns that won't be useful for prediction
        df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)
        
        # Feature Engineering
        print("Engineering features...")
        
        # Family size
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        
        # Is alone
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        
        # Age groups
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                                labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
        
        # Fare per person
        df['FarePerPerson'] = df['Fare'] / df['FamilySize']
        
        # Encode categorical variables
        print("Encoding categorical variables...")
        le = LabelEncoder()
        df['Sex'] = le.fit_transform(df['Sex'])
        df['Embarked'] = le.fit_transform(df['Embarked'])
        df['AgeGroup'] = le.fit_transform(df['AgeGroup'])
        
        # Separate features and target
        X = df.drop('Survived', axis=1)
        y = df['Survived']
        
        print(f"\nFinal feature set: {X.columns.tolist()}")
        print(f"Feature shape: {X.shape}")
        
        return X, y
    
    def split_and_scale_data(self, X, y):
        """Split data into train/test sets and scale features."""
        print("\n" + "="*60)
        print("SPLITTING AND SCALING DATA")
        print("="*60)
        
        # Check for any remaining NaN values
        if X.isnull().sum().sum() > 0:
            print(f"Warning: Found {X.isnull().sum().sum()} NaN values. Filling with median...")
            X = X.fillna(X.median(numeric_only=True))
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        
        # Convert to numpy arrays and scale features
        self.X_train = self.scaler.fit_transform(self.X_train.values if hasattr(self.X_train, 'values') else self.X_train)
        self.X_test = self.scaler.transform(self.X_test.values if hasattr(self.X_test, 'values') else self.X_test)
        
        print("Features scaled using StandardScaler")
        
    def train_models(self):
        """Train multiple ML algorithms."""
        print("\n" + "="*60)
        print("TRAINING MACHINE LEARNING MODELS")
        print("="*60)
        
        # Define models
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(probability=True, random_state=42),
            'K-Nearest Neighbors': KNeighborsClassifier(),
            'Naive Bayes': GaussianNB()
        }
        
        # Train each model
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train, self.y_train)
            print(f"{name} trained successfully!")
            
    def evaluate_models(self):
        """Evaluate all models on multiple metrics."""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        results_list = []
        
        for name, model in self.models.items():
            print(f"\n{'='*60}")
            print(f"Evaluating: {name}")
            print('='*60)
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5)
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            # ROC AUC
            roc_auc = roc_auc_score(self.y_test, y_pred_proba) if y_pred_proba is not None else None
            
            # Store results
            result = {
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'CV Mean': cv_mean,
                'CV Std': cv_std,
                'ROC AUC': roc_auc
            }
            results_list.append(result)
            
            # Print metrics
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}")
            print(f"CV Score:  {cv_mean:.4f} (+/- {cv_std:.4f})")
            if roc_auc:
                print(f"ROC AUC:   {roc_auc:.4f}")
            
            # Confusion Matrix
            print("\nConfusion Matrix:")
            cm = confusion_matrix(self.y_test, y_pred)
            print(cm)
            
            print("\nClassification Report:")
            print(classification_report(self.y_test, y_pred))
            
        # Create results DataFrame
        self.results = pd.DataFrame(results_list)
        
        print("\n" + "="*60)
        print("OVERALL RESULTS COMPARISON")
        print("="*60)
        print(self.results.to_string(index=False))
        
        # Find best model
        best_model_name = self.results.loc[self.results['Accuracy'].idxmax(), 'Model']
        best_accuracy = self.results['Accuracy'].max()
        
        print(f"\n🏆 Best Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")
        
        return self.results
    
    def plot_results(self):
        """Create visualizations of model performance."""
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Titanic Survival Prediction - Model Performance', fontsize=16, fontweight='bold')
        
        # 1. Accuracy Comparison
        ax1 = axes[0, 0]
        models_sorted = self.results.sort_values('Accuracy', ascending=True)
        ax1.barh(models_sorted['Model'], models_sorted['Accuracy'], color='steelblue')
        ax1.set_xlabel('Accuracy')
        ax1.set_title('Model Accuracy Comparison')
        ax1.set_xlim([0.7, 0.9])
        for i, v in enumerate(models_sorted['Accuracy']):
            ax1.text(v + 0.005, i, f'{v:.4f}', va='center')
        
        # 2. Metrics Comparison for Best 3 Models
        ax2 = axes[0, 1]
        top3_models = self.results.nlargest(3, 'Accuracy')
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        x = np.arange(len(metrics))
        width = 0.25
        
        for i, (idx, row) in enumerate(top3_models.iterrows()):
            values = [row['Accuracy'], row['Precision'], row['Recall'], row['F1-Score']]
            ax2.bar(x + i*width, values, width, label=row['Model'])
        
        ax2.set_xlabel('Metrics')
        ax2.set_ylabel('Score')
        ax2.set_title('Top 3 Models - Multiple Metrics')
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(metrics)
        ax2.legend()
        ax2.set_ylim([0.7, 0.9])
        
        # 3. Cross-Validation Scores with Error Bars
        ax3 = axes[1, 0]
        models_cv = self.results.sort_values('CV Mean', ascending=True)
        ax3.barh(models_cv['Model'], models_cv['CV Mean'], xerr=models_cv['CV Std'], 
                color='coral', capsize=5)
        ax3.set_xlabel('Cross-Validation Score')
        ax3.set_title('Cross-Validation Performance (5-Fold)')
        ax3.set_xlim([0.7, 0.9])
        
        # 4. ROC AUC Comparison
        ax4 = axes[1, 1]
        roc_data = self.results[self.results['ROC AUC'].notna()].sort_values('ROC AUC', ascending=True)
        ax4.barh(roc_data['Model'], roc_data['ROC AUC'], color='mediumseagreen')
        ax4.set_xlabel('ROC AUC Score')
        ax4.set_title('ROC AUC Comparison')
        ax4.set_xlim([0.7, 0.95])
        for i, v in enumerate(roc_data['ROC AUC']):
            ax4.text(v + 0.005, i, f'{v:.4f}', va='center')
        
        plt.tight_layout()
        plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-1\model_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Model comparison plot saved: model_comparison.png")
        
        # Create confusion matrix plot for best model
        best_model_name = self.results.loc[self.results['Accuracy'].idxmax(), 'Model']
        best_model = self.models[best_model_name]
        y_pred = best_model.predict(self.X_test)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title(f'Confusion Matrix - {best_model_name}')
        ax.set_xticklabels(['Not Survived', 'Survived'])
        ax.set_yticklabels(['Not Survived', 'Survived'])
        
        plt.tight_layout()
        plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-1\confusion_matrix_best_model.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrix saved: confusion_matrix_best_model.png")
        
        plt.close('all')
        
    def save_results(self):
        """Save evaluation results to CSV."""
        self.results.to_csv(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-1\model_evaluation_results.csv', index=False)
        print("\n✓ Results saved to: model_evaluation_results.csv")
        
    def run_complete_pipeline(self):
        """Execute the complete ML pipeline."""
        print("\n" + "="*60)
        print("TITANIC SURVIVAL PREDICTION - COMPLETE PIPELINE")
        print("="*60)
        
        # Load data
        self.load_data()
        
        # Explore data
        self.explore_data()
        
        # Preprocess
        X, y = self.preprocess_data()
        
        # Split and scale
        self.split_and_scale_data(X, y)
        
        # Train models
        self.train_models()
        
        # Evaluate models
        self.evaluate_models()
        
        # Plot results
        self.plot_results()
        
        # Save results
        self.save_results()
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nFiles created:")
        print("  • model_evaluation_results.csv")
        print("  • model_comparison.png")
        print("  • confusion_matrix_best_model.png")


def main():
    """Main execution function."""
    # Initialize predictor
    predictor = TitanicSurvivalPredictor(r'C:\Users\as330\OneDrive\Desktop\GIT\Titanic-Dataset (1).csv')
    
    # Run complete pipeline
    predictor.run_complete_pipeline()


if __name__ == "__main__":
    main()
