# Spotify Track Genre Classification - Competition Solution

## 🎯 Target: 98%+ Accuracy

## Overview
Advanced machine learning solution for Spotify track genre classification using ensemble methods and feature engineering.

## Features
- ✅ Advanced feature engineering (interaction features, polynomial features, statistical aggregations)
- ✅ Ensemble of 5 state-of-the-art models (XGBoost, LightGBM, CatBoost, RandomForest, GradientBoosting)
- ✅ Weighted voting classifier for optimal predictions
- ✅ Cross-validation for robust performance estimation
- ✅ Comprehensive evaluation metrics and visualizations

## Project Structure
```
Problem3_Spotify_Genre/
├── data/                    # Dataset folder
│   ├── train.csv
│   └── test.csv
├── notebooks/              # Solution scripts
│   └── spotify_genre_classification.py
├── models/                 # Saved models
│   └── spotify_genre_model.pkl
├── outputs/                # Results and visualizations
│   ├── submission.csv
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── genre_distribution.png
├── download_data.py        # Dataset download helper
└── README.md              # This file
```

## Quick Start

### 1. Install Dependencies
```bash
pip install numpy pandas scikit-learn xgboost lightgbm catboost matplotlib seaborn
```

### 2. Download Dataset
```bash
python download_data.py
```

Or manually from: https://www.kaggle.com/competitions/spotify-track-genre-classification-challenge

### 3. Run Solution
```bash
cd notebooks
python spotify_genre_classification.py
```

## Model Architecture

### Ensemble Components:
1. **XGBoost** - Gradient boosting with optimized hyperparameters
2. **LightGBM** - Fast gradient boosting framework
3. **CatBoost** - Categorical boosting algorithm
4. **Random Forest** - Ensemble of decision trees
5. **Gradient Boosting** - Traditional gradient boosting

### Feature Engineering:
- Interaction features (energy × valence, danceability × energy, etc.)
- Polynomial features (squared terms for key audio features)
- Statistical aggregations (mean, std, max, min, range)
- Normalized loudness features

### Optimization Techniques:
- RobustScaler for handling outliers
- Stratified train-validation split
- 5-fold cross-validation
- Weighted soft voting based on individual model performance

## Expected Performance
- **Target Accuracy**: 98%+
- **Cross-Validation**: Robust performance across folds
- **F1-Score**: High weighted F1 for balanced performance

## Output Files
- `submission.csv` - Predictions for test set (ready for Kaggle submission)
- `confusion_matrix.png` - Visual representation of model performance
- `feature_importance.png` - Top 20 most important features
- `genre_distribution.png` - Distribution of genres in training data
- `spotify_genre_model.pkl` - Saved model and artifacts

## Submission
1. Check `outputs/submission.csv`
2. Upload to Kaggle competition
3. Monitor leaderboard score

## Tips for Further Improvement
- Hyperparameter tuning with Optuna or GridSearchCV
- Additional feature engineering (tempo bins, key modes, etc.)
- Stacking ensemble with meta-learner
- Deep learning models for audio features

## Author
Bhuvaneshwari Rebba

## Competition Link
https://www.kaggle.com/competitions/spotify-track-genre-classification-challenge

---
Good luck! 🚀🎵
