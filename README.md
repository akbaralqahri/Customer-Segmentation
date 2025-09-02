# 🛒 Online Retail Customer Segmentation Dashboard
## Complete Setup & Usage Guide

### 📁 Project Structure
```
online-retail-segmentation/
├── app.py                     # Main Streamlit dashboard
├── requirements.txt           # Python dependencies  
├── Online_Retail.xlsx         # Dataset file
├── README.md                  # This file
└── screenshots/               # Dashboard screenshots (optional)
```

### 📋 Requirements File
Create a `requirements.txt` file with the following content:

```text
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
scikit-learn>=1.2.0
scipy>=1.9.0
plotly>=5.15.0
openpyxl>=3.0.0
xlrd>=2.0.0
```

### 🚀 Quick Start Guide

#### 1. **Environment Setup**
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### 2. **File Preparation**
- Save the dashboard code as `app.py`
- Place your `Online Retail.xlsx` file in the same directory
- Ensure the Excel file has the expected columns:
  - InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country

#### 3. **Run the Dashboard**
```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

### 🎯 Dashboard Features

#### **📊 Overview Tab**
- Dataset statistics and key metrics
- Daily sales trends visualization
- Top countries by sales revenue
- Interactive data exploration

#### **💎 RFM Analysis Tab**
- Recency, Frequency, Monetary metrics calculation
- Customer segmentation (Champions, Loyal, At Risk, etc.)
- RFM distribution histograms
- 3D RFM scatter plot visualization

#### **🤖 ML Clustering Tab**
- K-Means, Hierarchical, and DBSCAN clustering
- PCA dimensionality reduction
- t-SNE non-linear visualization
- Clustering performance metrics
- Interactive cluster exploration

#### **🚨 Anomaly Detection Tab**
- Isolation Forest anomaly detection
- Anomalous customer identification
- Comparative analysis of normal vs anomalous customers
- Top anomalous customers ranking

#### **💼 Business Insights Tab**
- Revenue opportunity analysis
- Segment-specific marketing recommendations
- Actionable business strategies
- ROI projections for segment improvements

### 🎨 Dashboard Customization

#### **Modify Color Schemes**
```python
# Update the color palette in the CSS section
st.markdown("""
<style>
    .main-header {
        color: #your-color-here;
    }
</style>
""", unsafe_allow_html=True)
```

#### **Add New Visualizations**
```python
# Example: Add a new chart
fig = px.scatter(data, x='column1', y='column2', 
                color='segment', title='Your Custom Chart')
st.plotly_chart(fig, use_container_width=True)
```

#### **Extend RFM Segments**
```python
# Modify the segment_customers function for custom segments
def segment_customers(row):
    # Add your custom segmentation logic
    if row['RFM_Score_Num'] >= 12:
        return '👑 VIP Champions'
    # ... add more conditions
```

### 📊 Understanding the Analysis

#### **RFM Metrics Explained**
- **Recency (R)**: Days since last purchase (lower is better)
- **Frequency (F)**: Number of transactions (higher is better)  
- **Monetary (M)**: Total spending amount (higher is better)

#### **Customer Segments**
1. **🏆 Champions**: Best customers (high RFM)
2. **💎 Loyal Customers**: Regular buyers with good value
3. **🎯 Potential Loyalists**: Good recent customers
4. **⚠️ At Risk**: Declining engagement
5. **💤 Hibernating**: Inactive but valuable
6. **❌ Lost Customers**: Churned customers

#### **Clustering Algorithms**
- **K-Means**: Partition-based clustering for general segmentation
- **Hierarchical**: Tree-based clustering showing relationships
- **DBSCAN**: Density-based clustering identifying outliers

### 🔧 Troubleshooting

#### **Common Issues**

**Problem**: "ModuleNotFoundError"
```bash
# Solution: Install missing packages
pip install streamlit pandas plotly scikit-learn
```

**Problem**: "Excel file not loading"
```bash
# Solution: Install Excel support
pip install openpyxl xlrd
```

**Problem**: "Clustering fails with small dataset"
```python
# Solution: Adjust parameters in the code
dbscan = DBSCAN(eps=0.3, min_samples=3)  # Reduce min_samples
```

**Problem**: "Memory issues with large datasets"
```python
# Solution: Sample the data
data_sample = data.sample(n=10000, random_state=42)
```

### 📈 Performance Optimization

#### **For Large Datasets (>100K rows)**
```python
# Add data sampling option
@st.cache_data
def load_and_sample_data(file, sample_size=50000):
    df = pd.read_excel(file)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    return df
```

#### **Speed Up Clustering**
```python
# Use faster algorithms for large datasets
from sklearn.cluster import MiniBatchKMeans

# Replace KMeans with MiniBatchKMeans
kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42)
```

### 🚀 Deployment Options

#### **1. Streamlit Cloud (Easiest)**
1. Push code to GitHub repository
2. Connect to [share.streamlit.io](https://share.streamlit.io)
3. Deploy directly from GitHub

#### **2. Heroku Deployment**
```bash
# Create additional files
echo "web: streamlit run app.py --server.port=$PORT --server.enableCORS=false" > Procfile
echo "python-3.9.0" > runtime.txt

# Deploy to Heroku
git add .
git commit -m "Deploy dashboard"
heroku create your-app-name
git push heroku main
```

#### **3. Docker Deployment**
```dockerfile
# Dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY . /app

RUN pip install -r requirements.txt

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

### 📊 Sample Data Format

If you don't have the original dataset, create sample data:

```python
# Generate sample Online Retail data
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

# Create sample transactions
n_transactions = 10000
start_date = datetime(2020, 1, 1)
end_date = datetime(2021, 12, 31)

sample_data = {
    'InvoiceNo': np.random.randint(100000, 999999, n_transactions),
    'StockCode': [f'PROD_{i}' for i in np.random.randint(1000, 9999, n_transactions)],
    'Description': ['Sample Product Description'] * n_transactions,
    'Quantity': np.random.randint(1, 50, n_transactions),
    'InvoiceDate': pd.date_range(start_date, end_date, periods=n_transactions),
    'UnitPrice': np.random.uniform(1, 100, n_transactions),
    'CustomerID': np.random.randint(10000, 20000, n_transactions),
    'Country': np.random.choice(['UK', 'France', 'Germany', 'Netherlands'], n_transactions)
}

df = pd.DataFrame(sample_data)
df.to_excel('Online_Retail_Sample.xlsx', index=False)
```

### 🎓 Learning Outcomes

After working with this project, you'll have demonstrated:

**Technical Skills:**
- Advanced Python programming
- Data preprocessing and cleaning
- Unsupervised machine learning
- Interactive dashboard development
- Data visualization with Plotly

**Business Skills:**
- Customer segmentation strategy
- RFM analysis methodology
- Business insight generation
- Marketing recommendations
- ROI analysis and projections

**Tools & Technologies:**
- Streamlit for web apps
- Pandas for data manipulation
- Scikit-learn for ML algorithms
- Plotly for interactive visualizations
- Git for version control

### 📞 Support & Enhancement

For questions or enhancements:
1. Check the troubleshooting section
2. Review Streamlit documentation
3. Explore scikit-learn clustering tutorials
4. Practice with different datasets

### 🏆 Portfolio Tips

**For Job Interviews:**
1. **Demo Preparation**: Practice 5-10 minute walkthrough
2. **Technical Deep-dive**: Explain algorithm choices
3. **Business Impact**: Quantify potential ROI
4. **Code Quality**: Highlight clean, modular structure

**GitHub Repository:**
- Add screenshots of dashboard
- Include detailed README
- Create requirements.txt
- Add sample data if needed
- Document any customizations

**Resume Points:**
- "Built interactive customer segmentation dashboard using RFM analysis"
- "Implemented multiple ML clustering algorithms (K-Means, DBSCAN, Hierarchical)"
- "Created actionable business insights with revenue opportunity analysis"
- "Deployed Streamlit application with real-time data processing"

---

## 🎉 You're Ready to Launch!

Your complete customer segmentation dashboard is ready for deployment and portfolio presentation. The combination of advanced analytics, beautiful visualizations, and practical business insights makes this a standout project for any data science portfolio.

**Next Steps:**
1. Test the dashboard with your data
2. Customize the styling and branding
3. Deploy to the cloud for live demos
4. Create presentation slides for interviews
5. Write a blog post about your methodology

Good luck with your portfolio project! 🚀