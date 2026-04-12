# DataSprint 2026 - Problem Statement Selection

## ✅ Problem 1: COMPLETED
**Meme Context Clustering**
- Status: ✅ Completed
- Location: `Problem1_Meme_Clustering/`
- Submission: Ready for Kaggle Writeup

---

## 🔄 Problem 2: IN PROGRESS
**DataSprint Competition**
- Competition: https://www.kaggle.com/competitions/datasprint
- Location: `Problem2_BrainTumor/`
- Status: Solution ready, waiting for dataset

---

## 📥 DOWNLOAD DATASET FOR PROBLEM 2:

### Option 1: Run the batch file (Easiest)
```
RUN_PROBLEM2.bat
```

### Option 2: Manual download
1. Go to: https://www.kaggle.com/competitions/datasprint
2. Join the competition
3. Download the dataset
4. Extract files to `Problem2_BrainTumor/data/`

### Option 3: Use Kaggle API
```bash
cd Problem2_BrainTumor
py download_data.py
```

---

## � AFTER DOWNLOADING DATASET:

Run the solution:
```bash
cd Problem2_BrainTumor
py notebooks/brain_tumor_cnn.py
```

The solution will:
- Load and preprocess the data
- Train an advanced CNN model
- Generate predictions
- Create visualizations
- Save results to `outputs/` folder
