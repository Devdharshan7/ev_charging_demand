# EV Charging Station Demand Analysis & Forecasting

## Project Overview
This project analyzes urban Electric Vehicle (EV) charging station usage data and uses Machine Learning to forecast hourly charging session demand. It is structured for seamless execution in **Google Colab** as well as local Python environments.

## Dataset
- **File:** `ev_charging_clean.csv` (17,544 hourly observations across 2 years)
- **Target Variable:** `cnt` (total hourly charging sessions, broken down into `registered` subscribers and `casual` pay-as-you-go users)
- **Features:** Temporal (`season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`) and meteorological (`weathersit`, `temperature_c`, `feels_like_c`, `humidity_percent`, `wind_speed_kmh`).

## Project Structure
```text
ev_charging_demand_project/
├── app.py                         # Interactive Streamlit prediction & analytics dashboard
├── ev_charging_analysis.ipynb     # Complete Google Colab notebook (EDA, training, & tunnel launcher)
├── ev_charging_clean.csv          # Cleaned hourly EV charging dataset
├── ev_model_compressed.joblib     # Pre-trained compressed Random Forest model
├── README.md                      # Project documentation
└── requirements.txt               # Python dependencies
```

## How to Run in Google Colab
1. Upload `ev_charging_demand_project.zip` to your Google Colab session storage (folder icon on the left sidebar).
2. Open `ev_charging_analysis.ipynb` in Google Colab (or run `!unzip ev_charging_demand_project.zip`).
3. Run the notebook cells sequentially to perform EDA, retrain/evaluate models, and launch the live Streamlit web dashboard via `localtunnel`.

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
