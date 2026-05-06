🛡️ Industrial Sentinel: AI Predictive Maintenance

📌 Project Overview
This project addresses the challenge of unplanned industrial downtime. By leveraging IoT sensor data and Long Short-Term Memory (LSTM) neural networks, we built a system that predicts machine failure before it occurs.

🚀 Key Features
Deep Learning Architecture: Utilizes LSTMs to capture temporal trends in sensor data.

Imbalance Handling: Applied SMOTE to address the 4% failure rate in raw data.

Feature Analysis: Identified Torque and Tool Wear as the leading indicators of failure.

Interactive UI: A modern Sky Blue & Black dashboard built with Streamlit for real-time monitoring.

🛠️ Tech Stack
Languages: Python

Libraries: TensorFlow, Keras, Scikit-learn, Pandas, Plotly

Deployment: Streamlit

📊 Data Flow
The project follows a structured pipeline:

Data Ingestion: 10,000 sensor logs from the AI4I dataset.

Preprocessing: Min-Max scaling and SMOTE balancing.

Modeling: LSTM for trend detection and Random Forest for feature importance.

Dashboard: Live inference using saved .h5 and .joblib assets.
