# Quick Setup Guide

## Method 1: Download Dataset Manually (Recommended)

1. **Go to Kaggle Competition:**
   - https://www.kaggle.com/competitions/meme-context-clustering
   - OR https://www.kaggle.com/competitions/datasprint

2. **Accept Competition Rules:**
   - Click "Join Competition"
   - Accept the rules

3. **Download Dataset:**
   - Go to "Data" tab
   - Click "Download All"
   - Extract the zip file

4. **Place Files:**
   - Copy `train.csv` and `test.csv` to the `data/` folder

---

## Method 2: Use Kaggle API (Automated)

### Step 1: Install Kaggle API
```bash
pip install kaggle
```

### Step 2: Setup Kaggle Credentials
1. Go to https://www.kaggle.com/settings
2. Scroll to "API" section
3. Click "Create New API Token"
4. This downloads `kaggle.json`

5. Place `kaggle.json` in:
   - **Windows:** `C:\Users\<username>\.kaggle\kaggle.json`
   - **Linux/Mac:** `~/.kaggle/kaggle.json`

6. Set permissions (Linux/Mac only):
   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```

### Step 3: Run Download Script
```bash
python download_dataset.py
```

---

## Verify Dataset

After downloading, check that you have:
```
data/
├── train.csv
└── test.csv
```

Run this to verify:
```bash
# Windows
dir data

# Linux/Mac
ls -la data/
```

---

## Next Steps

Once dataset is ready:

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the solution:**
   ```bash
   jupyter notebook notebooks/meme_clustering_solution.ipynb
   ```

3. **Or use Python script:**
   ```bash
   python notebooks/clustering_script.py
   ```

---

## Troubleshooting

**Issue:** Kaggle API not working
- **Solution:** Make sure you've accepted competition rules on Kaggle website first

**Issue:** Permission denied on kaggle.json
- **Solution:** Run `chmod 600 ~/.kaggle/kaggle.json` (Linux/Mac)

**Issue:** Competition not found
- **Solution:** Check the competition URL and make sure it's active

---

**Need help?** Check the competition discussion forum or WhatsApp group!
