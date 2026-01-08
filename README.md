# 💳 Credit Card Customer Segmentation

## 🚀 Live Demo
https://creditcardproject.streamlit.app/

An end-to-end Data Science project that performs customer segmentation using unsupervised learning techniques.

## 🧠 Problem Statement
Banks need to understand customer spending behavior to design better products and marketing strategies.  
This project segments credit card users based on their transaction behavior.

## 📊 Dataset
- Balance
- Purchases
- Cash Advance
- Credit Limit
- Payments
- Other financial features

## 🧪 Models Used
This project compares multiple clustering algorithms:

- **KMeans** – Primary clustering method
- **Hierarchical Clustering** – For structural insights
- **DBSCAN** – To identify noise and dense regions
- **PCA** – For dimensionality reduction and visualization

## 🚀 Streamlit Web App
An interactive dashboard that allows:
- Switching between clustering algorithms
- Viewing cluster distributions
- PCA-based visualization
- Feature comparison across clusters
- Silhouette score evaluation (KMeans)

### Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
