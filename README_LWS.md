# LWS Manual Input Streamlit Dashboard

## Files
- app.py
- requirements.txt
- LWS_Combined_Cleaned_ML_Dataset.xlsx (your original workbook; not included)

## Deployment
1. In your existing GitHub repository replace **app.py** and **requirements.txt** at the root, not inside a subfolder.
2. Place your original Excel workbook beside app.py **only if your company's data-security team authorizes this hosting and repository**. Do not put confidential process data in a public repository.
3. Commit changes to the branch used by Streamlit.
4. In Streamlit Cloud check the app settings: main file path **app.py**, correct branch. Reboot the app to load new code.
5. Enter decanter underflow soda, eight washer underflow soda values, wash water, and optional current observed LWS. Click Predict.
6. View the next-day prediction and five wash-water scenarios. No dashboard file upload is required.

## Notes
- The application retrains a hybrid ensemble on startup from Master Cleaned, using chronological training/validation/test periods.
- The model is next-day only, and accuracy may differ from the original Jupyter run.
- Enter 0 for unavailable washer readings; these become missing values, not a shutdown indicator.
- Today's observed LWS improves the forecast. If unavailable, the latest prior observed LWS is used as a proxy.
- The workbook's provisional last-observed-washer target must be validated before operational use.
