# Seattle Housing Price Prediction

This project builds a machine learning model to predict house prices in Seattle, WA using property features scraped from Zillow. The workflow covers data cleaning, exploratory analysis, feature engineering, model selection, hyperparameter tuning, and deployment via a serialized model.

## Features
- Predict Seattle house prices from property attributes (living area, lot size, bedrooms, bathrooms, zip code, etc.).
- Data preprocessing pipeline:
  - Duplicate removal and property type filtering.
  - KNN imputation for missing lot/land area values.
  - Square root transformation and StandardScaler normalization for skewed numerical features.
  - OrdinalEncoder and OneHotEncoder for categorical features (property type, zip code, price cut flag).
- Three models compared: Linear Regression, Decision Tree, and Random Forest.
- Hyperparameter tuning with RandomizedSearchCV (up to 100,000 iterations).
- Serialized model for inference (`SeattleHousingModel.pkl`).

## Project Structure
```
SeattleHousingPredictionML/
├── ML-Flow-Template-Copy1.ipynb   # Main notebook (full ML pipeline)
├── SeattleHousingModel.pkl        # Trained Random Forest model
└── data/
    └── HousingDataSeattle.csv     # Zillow housing dataset (~2,600 records)
```

## Project Workflow
1. **Frame the Problem**: Define the goal of predicting Seattle house prices from Zillow listing data.
2. **Get the Data**: Combine and filter Zillow exports, removing lots/land, manufactured homes, and new construction listings.
3. **Explore the Data**: Analyze distributions, correlations, missing values, and duplicates. Identify skewed features and low-sample zip codes.
4. **Prepare the Data**:
   - Remove duplicates and irrelevant property types.
   - Drop zip codes with fewer than 5 listings.
   - Convert acres to square feet.
   - Impute missing lot/land area with KNN (n_neighbors=20).
   - Apply sqrt transformation + StandardScaler to numerical features.
   - Encode categoricals (OrdinalEncoder for binary, OneHotEncoder for multi-class).
5. **Model the Data**: Train and evaluate via 10-fold cross-validation:
   - Linear Regression (baseline, underfitting).
   - Decision Tree (overfitting).
   - Random Forest (best cross-validation RMSE).
6. **Fine-Tune**: RandomizedSearchCV over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, and `bootstrap`. Diminishing returns observed past 1,000 iterations.
7. **Evaluate**: 80/20 train-test split. Test RMSE closely matches training RMSE, indicating no overfitting.
8. **Deploy**: Model serialized with `joblib` to `SeattleHousingModel.pkl`. An `inference()` function accepts property features and returns a predicted price.

## Usage

### Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### Run the Notebook
Open and run `ML-Flow-Template-Copy1.ipynb` to reproduce the full pipeline (data exploration through model training and evaluation).

### Inference
```python
import joblib

model = joblib.load("SeattleHousingModel.pkl")

# Parameters: [Price was cut, Days on Zillow, Living area (sqft),
#              Lot area (sqft), Bedrooms, Bathrooms, Property type, Zip]
prediction = inference(["Yes", 49, 2460, 3524, 5.0, 4.0, "Single Family", 98122])
```

## Dataset
- **Source**: Zillow (Seattle, WA)
- **Records**: ~2,600 (after filtering)
- **Features used**: Number of days on Zillow, living area, lot/land area, bedrooms, bathrooms, property type, zip code, price was cut

## Limitations
- Small dataset (~1,800 unique properties after deduplication) limits generalization.
- Zillow listing data may not reflect actual sale prices.
- Zip codes with few listings were dropped, reducing geographic coverage.
- Feature set is limited to what Zillow exposes publicly.
