# 🚢 Titanic Survival Prediction Model

A comprehensive machine learning project that predicts passenger survival on the Titanic using multiple ML algorithms with detailed evaluation metrics.

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Features](#features)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Models Implemented](#models-implemented)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Findings](#key-findings)
- [Future Improvements](#future-improvements)

## 🎯 Project Overview

This project implements a complete machine learning pipeline to predict whether a passenger on the Titanic survived or not. The model uses historical passenger data including demographics, ticket class, family information, and embarkation details to make predictions.

**Goal**: Build and compare multiple ML models to find the best predictor of survival with comprehensive evaluation metrics.

## 📊 Dataset

**Source**: Titanic Dataset (891 passengers)

**Features**:
- `PassengerId`: Unique identifier
- `Survived`: Target variable (0 = No, 1 = Yes)
- `Pclass`: Ticket class (1st, 2nd, 3rd)
- `Name`: Passenger name
- `Sex`: Gender
- `Age`: Age in years
- `SibSp`: Number of siblings/spouses aboard
- `Parch`: Number of parents/children aboard
- `Ticket`: Ticket number
- `Fare`: Passenger fare
- `Cabin`: Cabin number
- `Embarked`: Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)

**Dataset Statistics**:
- Total passengers: 891
- Survivors: 342 (38.38%)
- Non-survivors: 549 (61.62%)

## 🔧 Features

### Data Preprocessing
- **Missing Value Handling**:
  - Age: Filled with median age
  - Embarked: Filled with mode (most common port)
  - Cabin: Dropped (too many missing values)

### Feature Engineering
1. **FamilySize**: Total family members aboard (SibSp + Parch + 1)
2. **IsAlone**: Binary indicator if passenger traveled alone
3. **AgeGroup**: Categorized age into groups (Child, Teen, Adult, Middle, Senior)
4. **FarePerPerson**: Fare divided by family size

### Encoding
- Label Encoding for categorical variables (Sex, Embarked, AgeGroup)
- Standard Scaling for numerical features

## 🤖 Machine Learning Pipeline

The project implements a complete ML pipeline:

1. **Data Loading**: Load and inspect the Titanic dataset
2. **Exploratory Data Analysis**: Understand data distribution and patterns
3. **Data Preprocessing**: Clean, transform, and engineer features
4. **Train-Test Split**: 80% training, 20% testing (stratified)
5. **Feature Scaling**: StandardScaler normalization
6. **Model Training**: Train 7 different ML algorithms
7. **Model Evaluation**: Comprehensive metrics on test set
8. **Cross-Validation**: 5-fold CV for robust performance estimation
9. **Visualization**: Generate comparison plots
10. **Results Export**: Save metrics and visualizations

## 🎓 Models Implemented

| Model | Description |
|-------|-------------|
| **Logistic Regression** | Linear model for binary classification |
| **Decision Tree** | Tree-based model with interpretable rules |
| **Random Forest** | Ensemble of decision trees |
| **Gradient Boosting** | Sequential ensemble learning |
| **Support Vector Machine (SVM)** | Maximum margin classifier |
| **K-Nearest Neighbors (KNN)** | Distance-based lazy learner |
| **Naive Bayes** | Probabilistic classifier |

## 📈 Evaluation Metrics

Each model is evaluated on multiple metrics:

1. **Accuracy**: Overall correctness of predictions
2. **Precision**: Ratio of correct positive predictions
3. **Recall**: Ability to find all positive cases
4. **F1-Score**: Harmonic mean of precision and recall
5. **Cross-Validation Score**: 5-fold CV mean and standard deviation
6. **ROC AUC**: Area under ROC curve
7. **Confusion Matrix**: True/False positives and negatives

## 🏆 Results

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | CV Mean | ROC AUC |
|-------|----------|-----------|--------|----------|---------|---------|
| **Random Forest** ⭐ | **0.8212** | 0.7761 | 0.7536 | 0.7647 | 0.7951 | 0.8184 |
| **SVM** | **0.8212** | **0.8246** | 0.6812 | 0.7460 | **0.8231** | **0.8503** |
| **Decision Tree** | 0.8156 | 0.7571 | 0.7681 | 0.7626 | 0.7655 | 0.7960 |
| **Logistic Regression** | 0.8045 | 0.7742 | 0.6957 | 0.7328 | 0.7950 | 0.8610 |
| **Gradient Boosting** | 0.8045 | 0.7931 | 0.6667 | 0.7244 | 0.8260 | 0.8211 |
| **K-Nearest Neighbors** | 0.7821 | 0.7500 | 0.6522 | 0.6977 | 0.8062 | 0.8356 |
| **Naive Bayes** | 0.7486 | 0.7308 | 0.5507 | 0.6281 | 0.7683 | 0.8320 |

### 🥇 Best Model: **Random Forest**
- **Accuracy**: 82.12%
- **Key Strengths**: 
  - Best overall accuracy
  - Good balance between precision and recall
  - Robust ensemble method
  - Handles feature interactions well

### Key Insights
- **SVM** achieved the highest ROC AUC (0.8503) and precision (0.8246)
- **Gradient Boosting** had the best cross-validation score (0.8260)
- All models achieved >74% accuracy
- Ensemble methods (Random Forest, Gradient Boosting) performed consistently well

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Required Libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Or install from requirements file:
```bash
pip install -r requirements.txt
```

## 💻 Usage

### Basic Usage

```bash
python titanic_survival_model.py
```

### What the Script Does

1. Loads the Titanic dataset
2. Performs exploratory data analysis
3. Preprocesses and engineers features
4. Trains 7 ML models
5. Evaluates each model with multiple metrics
6. Generates visualization plots
7. Saves results to CSV

### Output Files

After running the script, you'll get:

```
outputs/
├── model_evaluation_results.csv      # Detailed metrics for all models
├── model_comparison.png               # Performance comparison charts
└── confusion_matrix_best_model.png    # Confusion matrix for best model
```

### Using the Model in Your Code

```python
from titanic_survival_model import TitanicSurvivalPredictor

# Initialize predictor
predictor = TitanicSurvivalPredictor('path/to/titanic.csv')

# Run complete pipeline
predictor.run_complete_pipeline()

# Or run step by step
predictor.load_data()
predictor.explore_data()
X, y = predictor.preprocess_data()
predictor.split_and_scale_data(X, y)
predictor.train_models()
results = predictor.evaluate_models()
```

## 📁 Project Structure

```
titanic-survival-prediction/
│
├── titanic_survival_model.py      # Main model script
├── README.md                       # This file
├── requirements.txt                # Python dependencies
│
├── data/
│   └── Titanic-Dataset__1_.csv    # Dataset
│
└── outputs/
    ├── model_evaluation_results.csv
    ├── model_comparison.png
    └── confusion_matrix_best_model.png
```

## 🔍 Key Findings

### Survival Factors
Based on the model analysis:

1. **Gender**: Strong predictor (females had higher survival rate)
2. **Passenger Class**: 1st class passengers had better survival
3. **Age**: Children had higher survival rates
4. **Family Size**: Small families (2-4 members) had advantages
5. **Fare**: Higher fares correlated with survival

### Model Insights
- **Ensemble methods** (Random Forest, Gradient Boosting) performed best
- **SVM** achieved highest precision but required more tuning
- **Decision Tree** provided good interpretability
- **Cross-validation** showed consistent performance across folds

## 🔮 Future Improvements

### Model Enhancements
- [ ] Hyperparameter tuning with GridSearchCV/RandomizedSearchCV
- [ ] Feature selection using recursive feature elimination
- [ ] Ensemble voting classifier combining top models
- [ ] Deep learning approach (Neural Networks)
- [ ] Handle class imbalance with SMOTE

### Feature Engineering
- [ ] Extract title from passenger names (Mr., Mrs., Miss.)
- [ ] Create deck feature from cabin number
- [ ] Polynomial features for numeric variables
- [ ] Interaction features between important variables

### Analysis Extensions
- [ ] SHAP values for feature importance
- [ ] Learning curves to diagnose bias/variance
- [ ] ROC curves for all models
- [ ] Calibration curves for probability predictions
- [ ] Error analysis on misclassified examples

### Deployment
- [ ] Create web interface with Flask/Streamlit
- [ ] Save best model with joblib/pickle
- [ ] Build API for predictions
- [ ] Docker containerization

## 📚 References

- [Titanic Dataset on Kaggle](https://www.kaggle.com/c/titanic)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/)

## 👨‍💻 Author

Created as a comprehensive machine learning project demonstrating:
- Complete ML pipeline implementation
- Multiple algorithm comparison
- Rigorous evaluation methodology
- Professional code structure and documentation

## 📝 License

This project is open source and available for educational purposes.

---

**Note**: This model is built for educational purposes. The Titanic dataset is a classic ML problem for learning classification techniques.
