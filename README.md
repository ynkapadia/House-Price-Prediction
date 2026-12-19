# House Price Prediction System

A small machine learning project that estimates the unit price of a property using details from the Taiwan Real Estate Valuation dataset. The model is Linear Regression and the app is built with Streamlit.

## Dataset

- **Dataset:** Real Estate Valuation Data Set
- **Records:** 414
- **Input columns:** transaction date, house age, distance to the nearest MRT station, number of convenience stores, latitude and longitude
- **Target:** house price of unit area
- **Missing values:** none in the supplied dataset

The target is measured in **10,000 New Taiwan Dollars per Ping**. The dataset is included in the `real+estate+valuation+data+set` folder.

## Model result

The notebook uses an 80/20 train-test split with `random_state=42`.

| Metric | Test result |
|---|---:|
| Mean Absolute Error (MAE) | 5.31 |
| Mean Squared Error (MSE) | 53.50 |
| Root Mean Squared Error (RMSE) | 7.31 |
| R² score | 0.6811 (68.11%) |

These values describe performance on this particular test split. They are not a guarantee of the price of a real property.

## Run the app on your computer

1. Download or clone this repository.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment (recommended).
4. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Start Streamlit:

   ```bash
   streamlit run app.py
   ```

The app and `house_price_model.pkl` must stay in the same folder.

## Project files

```text
House-Price-Prediction/
├── app.py
├── house_price_model.pkl
├── House_Price_Prediction.ipynb
├── requirements.txt
├── README.md
└── real+estate+valuation+data+set/
    └── Real estate valuation data set.xlsx
```

## Tools used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Notes

- The app input ranges are based on the values present in the training dataset.
- The model was saved with Scikit-learn 1.8.0. The version is pinned in `requirements.txt` to avoid loading it with a different Scikit-learn version.
- This is an educational project. It should not be used as a formal property valuation service.
