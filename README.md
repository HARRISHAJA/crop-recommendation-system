# Crop Recommendation System

A machine-learning system that recommends the most suitable crop from soil nutrients and weather conditions. A Random Forest model is trained on a public dataset and served through a FastAPI prediction endpoint.

## Problem

Choosing which crop to plant is often based on guesswork. This project uses measurable soil and climate values to give a data-backed suggestion.

> This is decision support, not a guarantee. See Limitations below.

## Inputs and output

| Input | Unit |
|---|---|
| Nitrogen (N) | kg/ha |
| Phosphorus (P) | kg/ha |
| Potassium (K) | kg/ha |
| Temperature | °C |
| Humidity | % |
| Soil pH | pH |
| Rainfall | mm |

**Output:** the recommended crop (one of 22) and a confidence score.

## Dataset

- Public Crop Recommendation dataset from Kaggle (`Crop_recommendation.csv`)
- 2,200 rows, 7 input features + 1 label, 22 crops (100 rows each)
- 0 missing values, 0 duplicate rows

## Method

1. Load the data and check for missing values and duplicates.
2. Split into training (1,760 rows) and testing (440 rows), 80/20 and stratified.
3. Train a Random Forest classifier (300 trees).
4. Evaluate with accuracy, macro F1 and a classification report.
5. Save the model with Joblib and serve it with FastAPI.

## Results

Measured on the 440-row test set:

| Metric | Value |
|---|---|
| Accuracy | 99.32% |
| Macro F1 | 0.9932 |

Most important features: rainfall (0.231), humidity (0.219), potassium (0.175).

### Algorithm comparison

`compare_models.py` compares Logistic Regression, KNN, SVM, Naive Bayes, Decision Tree and Random Forest on the same split, plus 5-fold cross-validation.

<!-- After you run compare_models.py, paste your own results table here. -->

## Project files

| File | Purpose |
|---|---|
| `runcode.py` | Loads data, trains and evaluates the model, saves `crop_model.joblib` |
| `compare_models.py` | Compares six algorithms and saves a results table and chart |
| `main.py` | FastAPI app with a `/predict` endpoint |
| `test_api.py` | Sends a sample request to the API |
| `crop_model.joblib` | Saved trained model |
| `Crop_recommendation.csv` | Dataset |

## How to run

1. Install Python 3.10 or newer.
2. Install the libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Train the model:
   ```bash
   python runcode.py
   ```
4. Compare algorithms (optional):
   ```bash
   python compare_models.py
   ```
5. Start the API:
   ```bash
   uvicorn main:app --reload
   ```
6. In a second terminal, test it:
   ```bash
   python test_api.py
   ```

Example request body for `POST /predict`:

```json
{"N": 90, "P": 40, "K": 40, "temperature": 22, "humidity": 80, "ph": 6.5, "rainfall": 200}
```

## Limitations

- The dataset is a clean public benchmark, so the high score shows the model fits this data. It does not guarantee the same accuracy on real farms.
- The model does not consider soil type, season, available water, location or market price.
- Use it as decision support alongside local agricultural advice.

## Future improvements

- Hyperparameter tuning and cross-validation reporting
- A simple web interface for farmers
- Weather API integration for live inputs
- Fertilizer recommendations

## Author

Mohamed Harris H, B.Tech AI & Data Science, Rajalakshmi Engineering College, Chennai
