# LWS Hybrid: train and run directly from repository

1. Use an **IT-approved private GitHub repository**. Upload `app.py`, `requirements.txt`, and your `LWS_Combined_Cleaned_ML_Dataset.xlsx` into the same root folder. Do not commit the workbook to a public repository.
2. In Streamlit Community Cloud, deploy `app.py` from the repository. The app reads the workbook and trains automatically on first startup. No model or Excel uploads in the dashboard.
3. Each restart may retrain the model. Results may differ from the prior Jupyter-trained joblib model; the app trains its own ensemble using Random Forest, Extra Trees, Gradient Boosting, and persistence.
4. To update data, commit a new workbook version in the private repository. The app retrains on restart.
5. Do not use the public cloud for Hindalco process data without organizational authorization. A private repository is not a guarantee of private deployment.
6. This is a research-only **next-day** model, not a seven-day forecast.
