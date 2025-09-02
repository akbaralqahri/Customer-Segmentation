"""
🛒 ONLINE RETAIL CUSTOMER SEGMENTATION DASHBOARD
Comprehensive Unsupervised Learning Project with RFM Analysis

Author: Data Science Portfolio Project
Dataset: Online Retail Dataset (541K+ transactions)
Techniques: RFM Analysis, K-Means, Hierarchical, DBSCAN, PCA, Anomaly Detection

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage
from datetime import datetime, timedelta
import io

# ===============================================
# PAGE CONFIG & STYLING
# ===============================================

st.set_page_config(
    page_title="🛒 Customer Segmentation Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin: 1rem 0;
        border-left: 4px solid #ff7f0e;
        padding-left: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .insight-box {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .success-box {
        background: #d4edda;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ===============================================
# HELPER CLASSES & FUNCTIONS
# ===============================================

class OnlineRetailAnalyzer:
    def __init__(self):
        self.data = None
        self.rfm_data = None
        self.scaled_data = None
        self.scaler = StandardScaler()
        self.clusters = {}
        self.pca_model = None
        
    def load_and_preprocess_data(self, uploaded_file):
        """Load and preprocess the Online Retail dataset"""
        try:
            # Read Excel file
            df = pd.read_excel(uploaded_file)
            
            # Basic info
            st.success(f"✅ Dataset loaded successfully: {df.shape[0]:,} rows, {df.shape[1]} columns")
            
            # Data cleaning
            original_size = len(df)
            
            # Remove missing CustomerID and negative quantities
            df = df.dropna(subset=['CustomerID'])
            df = df[df['Quantity'] > 0]
            df = df[df['UnitPrice'] > 0]
            
            # Create TotalAmount column
            df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
            
            # Convert InvoiceDate to datetime
            df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
            
            st.info(f"📊 After cleaning: {len(df):,} rows ({(len(df)/original_size)*100:.1f}% retained)")
            
            self.data = df
            return df
            
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return None
    
    def calculate_rfm_metrics(self):
        """Calculate RFM (Recency, Frequency, Monetary) metrics"""
        try:
            if self.data is None:
                st.error("❌ No data available. Please load data first.")
                return None
                
            st.info("🔄 Calculating RFM metrics...")
            
            # Get the latest date in dataset
            snapshot_date = self.data['InvoiceDate'].max() + timedelta(days=1)
            
            # Calculate RFM metrics per customer
            rfm = self.data.groupby('CustomerID').agg({
                'InvoiceDate': lambda x: (snapshot_date - x.max()).days,  # Recency
                'InvoiceNo': 'nunique',  # Frequency
                'TotalAmount': 'sum'  # Monetary
            }).round(2)
            
            rfm.columns = ['Recency', 'Frequency', 'Monetary']
            
            # Remove outliers to improve segmentation
            for col in ['Recency', 'Frequency', 'Monetary']:
                Q1 = rfm[col].quantile(0.05)
                Q3 = rfm[col].quantile(0.95)
                rfm = rfm[(rfm[col] >= Q1) & (rfm[col] <= Q3)]
            
            # Add RFM scores (1-5 scale)
            rfm['R_Score'] = pd.qcut(rfm['Recency'].rank(method='first'), 5, labels=[5,4,3,2,1])
            rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5])
            rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), 5, labels=[1,2,3,4,5])
            
            # Create RFM combined score
            rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)
            rfm['RFM_Score_Num'] = rfm['R_Score'].astype(int) + rfm['F_Score'].astype(int) + rfm['M_Score'].astype(int)
            
            # Customer segments based on RFM
            def segment_customers(row):
                if row['RFM_Score_Num'] >= 9:
                    return '🏆 Champions'
                elif row['RFM_Score_Num'] >= 7:
                    return '💎 Loyal Customers'
                elif row['RFM_Score_Num'] >= 6:
                    return '🎯 Potential Loyalists'
                elif row['RFM_Score_Num'] >= 5:
                    return '⚠️ At Risk'
                elif row['RFM_Score_Num'] >= 4:
                    return '💤 Hibernating'
                else:
                    return '❌ Lost Customers'
            
            rfm['Segment'] = rfm.apply(segment_customers, axis=1)
            
            self.rfm_data = rfm
            st.success(f"✅ RFM analysis completed! {len(rfm):,} customers analyzed.")
            return rfm
            
        except Exception as e:
            st.error(f"❌ Error calculating RFM metrics: {str(e)}")
            self.rfm_data = None
            return None
    
    def perform_clustering_analysis(self, n_clusters=5):
        """Perform comprehensive clustering analysis"""
        try:
            if self.rfm_data is None:
                st.error("❌ RFM data not available. Calculate RFM metrics first.")
                return None
                
            st.info("🔄 Performing clustering analysis...")
                
            # Prepare data for clustering
            features = ['Recency', 'Frequency', 'Monetary']
            X = self.rfm_data[features].copy()
            
            # Scale the features
            self.scaled_data = self.scaler.fit_transform(X)
            
            # K-Means Clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            self.clusters['KMeans'] = kmeans.fit_predict(self.scaled_data)
            
            # Hierarchical Clustering
            hierarchical = AgglomerativeClustering(n_clusters=n_clusters)
            self.clusters['Hierarchical'] = hierarchical.fit_predict(self.scaled_data)
            
            # DBSCAN (adjust parameters for this dataset)
            dbscan = DBSCAN(eps=0.8, min_samples=10)
            self.clusters['DBSCAN'] = dbscan.fit_predict(self.scaled_data)
            
            # PCA for visualization
            self.pca_model = PCA(n_components=2)
            pca_data = self.pca_model.fit_transform(self.scaled_data)
            
            # Add results to RFM dataframe
            for method, labels in self.clusters.items():
                self.rfm_data[f'Cluster_{method}'] = labels
                
            self.rfm_data['PCA1'] = pca_data[:, 0]
            self.rfm_data['PCA2'] = pca_data[:, 1]
            
            st.success("✅ Clustering analysis completed!")
            return self.clusters
            
        except Exception as e:
            st.error(f"❌ Error in clustering analysis: {str(e)}")
            return None
    
    def detect_anomalies(self):
        """Detect anomalous customers"""
        try:
            if self.scaled_data is None:
                st.error("❌ Scaled data not available. Perform clustering first.")
                return None
                
            st.info("🔄 Detecting anomalies...")
            
            isolation_forest = IsolationForest(contamination=0.1, random_state=42)
            anomalies = isolation_forest.fit_predict(self.scaled_data)
            
            self.rfm_data['Anomaly'] = anomalies
            
            st.success("✅ Anomaly detection completed!")
            return anomalies
            
        except Exception as e:
            st.error(f"❌ Error in anomaly detection: {str(e)}")
            return None

# ===============================================
# MAIN DASHBOARD
# ===============================================

def main():
    # Header
    st.markdown('<h1 class="main-header">🛒 Customer Segmentation Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Advanced RFM Analysis & Unsupervised Learning</p>', unsafe_allow_html=True)
    
    # Initialize analyzer in session state
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = OnlineRetailAnalyzer()
    
    analyzer = st.session_state.analyzer
    
    # ===============================================
    # SIDEBAR
    # ===============================================
    
    st.sidebar.markdown("## 📊 Dashboard Controls")
    
    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload Online Retail Dataset", 
        type=['xlsx', 'csv'],
        help="Upload the Online Retail Excel file"
    )
    
    if uploaded_file is None:
        st.info("👆 Please upload the Online Retail dataset to begin analysis")
        st.markdown("""
        ### 📋 Expected Dataset Format:
        - **InvoiceNo**: Transaction ID
        - **StockCode**: Product Code  
        - **Description**: Product Description
        - **Quantity**: Quantity purchased
        - **InvoiceDate**: Transaction date
        - **UnitPrice**: Price per unit
        - **CustomerID**: Customer identifier
        - **Country**: Customer country
        """)
        return
    
    # Load and preprocess data (only if not already loaded)
    if analyzer.data is None:
        with st.spinner("🔄 Loading and preprocessing data..."):
            data = analyzer.load_and_preprocess_data(uploaded_file)
            
        if data is None:
            st.error("Failed to load data. Please check your file format.")
            return
    
    # Sidebar controls
    st.sidebar.markdown("---")
    analysis_type = st.sidebar.selectbox(
        "📈 Analysis Type",
        ["Overview", "RFM Analysis", "ML Clustering", "Anomaly Detection", "Business Insights"]
    )
    
    n_clusters = st.sidebar.slider("🎯 Number of Clusters", 2, 8, 5)
    
    # ===============================================
    # OVERVIEW TAB
    # ===============================================
    
    if analysis_type == "Overview":
        st.markdown('<div class="sub-header">📊 Dataset Overview</div>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Transactions", f"{len(analyzer.data):,}")
        with col2:
            st.metric("Unique Customers", f"{analyzer.data['CustomerID'].nunique():,}")
        with col3:
            st.metric("Unique Products", f"{analyzer.data['StockCode'].nunique():,}")
        with col4:
            st.metric("Countries", f"{analyzer.data['Country'].nunique()}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Sales over time
            daily_sales = analyzer.data.groupby(analyzer.data['InvoiceDate'].dt.date)['TotalAmount'].sum().reset_index()
            fig = px.line(daily_sales, x='InvoiceDate', y='TotalAmount', 
                         title='📈 Daily Sales Trend')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            # Top countries
            country_sales = analyzer.data.groupby('Country')['TotalAmount'].sum().sort_values(ascending=False).head(10)
            fig = px.bar(x=country_sales.values, y=country_sales.index, orientation='h',
                        title='🌍 Top 10 Countries by Sales')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Data sample
        st.markdown("### 📋 Data Sample")
        st.dataframe(analyzer.data.head(1000), use_container_width=True)
    
    # ===============================================
    # RFM ANALYSIS TAB
    # ===============================================
    
    elif analysis_type == "RFM Analysis":
        st.markdown('<div class="sub-header">💎 RFM Analysis</div>', unsafe_allow_html=True)
        
        # Calculate RFM if not already done
        if analyzer.rfm_data is None:
            rfm_data = analyzer.calculate_rfm_metrics()
        else:
            rfm_data = analyzer.rfm_data
        
        if rfm_data is None:
            st.error("❌ Failed to calculate RFM metrics. Please check your data.")
            return
        
        # RFM Summary
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Avg Recency", f"{rfm_data['Recency'].mean():.0f} days")
        with col2:
            st.metric("Avg Frequency", f"{rfm_data['Frequency'].mean():.1f}")
        with col3:
            st.metric("Avg Monetary", f"${rfm_data['Monetary'].mean():.0f}")
        
        # RFM Distribution
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fig = px.histogram(rfm_data, x='Recency', title='📅 Recency Distribution',
                             color_discrete_sequence=['#1f77b4'])
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            fig = px.histogram(rfm_data, x='Frequency', title='🔄 Frequency Distribution',
                             color_discrete_sequence=['#ff7f0e'])
            st.plotly_chart(fig, use_container_width=True)
            
        with col3:
            fig = px.histogram(rfm_data, x='Monetary', title='💰 Monetary Distribution',
                             color_discrete_sequence=['#2ca02c'])
            st.plotly_chart(fig, use_container_width=True)
        
        # Customer Segments
        st.markdown("### 🎯 Customer Segments")
        segment_counts = rfm_data['Segment'].value_counts()
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            fig = px.pie(values=segment_counts.values, names=segment_counts.index,
                        title='Customer Segment Distribution')
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            # Segment characteristics
            segment_stats = rfm_data.groupby('Segment').agg({
                'Recency': 'mean',
                'Frequency': 'mean', 
                'Monetary': 'mean'
            }).round(2)
            st.dataframe(segment_stats, use_container_width=True)
        
        # RFM 3D Scatter
        st.markdown("### 🔮 3D RFM Visualization")
        fig = px.scatter_3d(rfm_data, x='Recency', y='Frequency', z='Monetary',
                           color='Segment', title='3D RFM Customer Mapping',
                           hover_data=['RFM_Score'])
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    
    # ===============================================
    # ML CLUSTERING TAB  
    # ===============================================
    
    elif analysis_type == "ML Clustering":
        st.markdown('<div class="sub-header">🤖 Machine Learning Clustering</div>', unsafe_allow_html=True)
        
        # Ensure RFM data is available
        if analyzer.rfm_data is None:
            analyzer.calculate_rfm_metrics()
        
        if analyzer.rfm_data is None:
            st.error("❌ Unable to proceed. RFM calculation failed.")
            return
        
        # Perform clustering
        if not analyzer.clusters:  # Only cluster if not already done
            clusters = analyzer.perform_clustering_analysis(n_clusters)
        else:
            clusters = analyzer.clusters
        
        if clusters is None:
            st.error("❌ Clustering analysis failed.")
            return
        
        # Clustering performance metrics
        st.markdown("### 📊 Clustering Performance")
        
        col1, col2, col3 = st.columns(3)
        
        for i, (method, labels) in enumerate(clusters.items()):
            if len(set(labels)) > 1 and -1 not in labels:  # Valid clustering
                sil_score = silhouette_score(analyzer.scaled_data, labels)
                with [col1, col2, col3][i]:
                    st.metric(f"{method} Silhouette Score", f"{sil_score:.3f}")
        
        # Cluster visualizations
        st.markdown("### 🎨 Cluster Visualizations")
        
        viz_method = st.selectbox("Choose Clustering Method:", list(clusters.keys()))
        
        col1, col2 = st.columns(2)
        
        with col1:
            # PCA visualization
            fig = px.scatter(analyzer.rfm_data, x='PCA1', y='PCA2', 
                           color=f'Cluster_{viz_method}',
                           title=f'{viz_method} Clustering (PCA View)',
                           hover_data=['Recency', 'Frequency', 'Monetary'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Original feature space
            fig = px.scatter(analyzer.rfm_data, x='Frequency', y='Monetary',
                           color=f'Cluster_{viz_method}',
                           size='Recency',
                           title=f'{viz_method} - Frequency vs Monetary',
                           hover_data=['Recency'])
            st.plotly_chart(fig, use_container_width=True)
        
        # Cluster characteristics
        st.markdown("### 📈 Cluster Characteristics")
        
        cluster_stats = analyzer.rfm_data.groupby(f'Cluster_{viz_method}').agg({
            'Recency': ['mean', 'std'],
            'Frequency': ['mean', 'std'],
            'Monetary': ['mean', 'std']
        }).round(2)
        
        st.dataframe(cluster_stats, use_container_width=True)
        
        # t-SNE visualization
        st.markdown("### 🔍 t-SNE Dimensionality Reduction")
        
        with st.spinner("Computing t-SNE..."):
            try:
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(analyzer.rfm_data)//4))
                tsne_data = tsne.fit_transform(analyzer.scaled_data)
                
                tsne_df = analyzer.rfm_data.copy()
                tsne_df['tSNE1'] = tsne_data[:, 0]
                tsne_df['tSNE2'] = tsne_data[:, 1]
                
                fig = px.scatter(tsne_df, x='tSNE1', y='tSNE2',
                                color=f'Cluster_{viz_method}',
                                title='t-SNE Visualization of Customer Clusters',
                                hover_data=['Recency', 'Frequency', 'Monetary'])
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.warning(f"t-SNE computation failed: {str(e)}")
    
    # ===============================================
    # ANOMALY DETECTION TAB
    # ===============================================
    
    elif analysis_type == "Anomaly Detection":
        st.markdown('<div class="sub-header">🚨 Anomaly Detection</div>', unsafe_allow_html=True)
        
        # Ensure prerequisites
        if analyzer.rfm_data is None:
            analyzer.calculate_rfm_metrics()
        if not analyzer.clusters:
            analyzer.perform_clustering_analysis(n_clusters)
        if 'Anomaly' not in analyzer.rfm_data.columns:
            analyzer.detect_anomalies()
        
        if analyzer.rfm_data is None:
            st.error("❌ Unable to proceed. Prerequisites failed.")
            return
        
        n_anomalies = sum(analyzer.rfm_data['Anomaly'] == -1)
        n_normal = sum(analyzer.rfm_data['Anomaly'] == 1)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Normal Customers", f"{n_normal:,}")
        with col2:
            st.metric("Anomalous Customers", f"{n_anomalies:,}")
        with col3:
            st.metric("Anomaly Rate", f"{(n_anomalies/(n_normal+n_anomalies)*100):.2f}%")
        
        # Anomaly visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # PCA with anomalies
            fig = px.scatter(analyzer.rfm_data, x='PCA1', y='PCA2',
                           color='Anomaly',
                           color_discrete_map={1: 'blue', -1: 'red'},
                           title='Anomaly Detection (PCA View)',
                           hover_data=['Recency', 'Frequency', 'Monetary'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # RFM space anomalies
            fig = px.scatter_3d(analyzer.rfm_data, x='Recency', y='Frequency', z='Monetary',
                               color='Anomaly',
                               color_discrete_map={1: 'blue', -1: 'red'},
                               title='Anomalies in RFM Space')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Anomaly characteristics
        st.markdown("### 🔍 Anomaly Analysis")
        
        anomaly_customers = analyzer.rfm_data[analyzer.rfm_data['Anomaly'] == -1]
        normal_customers = analyzer.rfm_data[analyzer.rfm_data['Anomaly'] == 1]
        
        if len(anomaly_customers) > 0 and len(normal_customers) > 0:
            comparison = pd.DataFrame({
                'Normal Customers': normal_customers[['Recency', 'Frequency', 'Monetary']].mean(),
                'Anomalous Customers': anomaly_customers[['Recency', 'Frequency', 'Monetary']].mean()
            }).round(2)
            
            st.dataframe(comparison, use_container_width=True)
            
            # Top anomalies
            st.markdown("### 🏆 Top Anomalous Customers")
            if len(anomaly_customers) > 0:
                top_anomalies = anomaly_customers.nlargest(10, 'Monetary')[['Recency', 'Frequency', 'Monetary', 'Segment']]
                st.dataframe(top_anomalies, use_container_width=True)
        else:
            st.warning("No anomalous customers detected or insufficient data for comparison.")
    
    # ===============================================
    # BUSINESS INSIGHTS TAB
    # ===============================================
    
    elif analysis_type == "Business Insights":
        st.markdown('<div class="sub-header">💼 Business Insights & Recommendations</div>', unsafe_allow_html=True)
        
        # Ensure all analyses are complete
        if analyzer.rfm_data is None:
            analyzer.calculate_rfm_metrics()
        if not analyzer.clusters:
            analyzer.perform_clustering_analysis(n_clusters)
        if 'Anomaly' not in analyzer.rfm_data.columns:
            analyzer.detect_anomalies()
        
        if analyzer.rfm_data is None:
            st.error("❌ Unable to generate insights. RFM analysis failed.")
            return
        
        # Key business metrics
        total_customers = len(analyzer.rfm_data)
        total_revenue = analyzer.rfm_data['Monetary'].sum()
        avg_order_value = analyzer.rfm_data['Monetary'].mean()
        champions_count = len(analyzer.rfm_data[analyzer.rfm_data['Segment'] == '🏆 Champions'])
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Customers", f"{total_customers:,}")
        with col2:
            st.metric("Total Revenue", f"${total_revenue:,.0f}")
        with col3:
            st.metric("Avg Customer Value", f"${avg_order_value:.0f}")
        with col4:
            st.metric("High-Value Customers", f"{champions_count}")
        
        st.markdown("---")
        
        # Segment-based insights
        st.markdown("### 🎯 Segment-Based Strategies")
        
        segments = analyzer.rfm_data['Segment'].unique()
        
        for segment in segments:
            segment_data = analyzer.rfm_data[analyzer.rfm_data['Segment'] == segment]
            count = len(segment_data)
            percentage = count / total_customers * 100
            avg_monetary = segment_data['Monetary'].mean()
            
            with st.expander(f"{segment} - {count:,} customers ({percentage:.1f}%)"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**Average Value:** ${avg_monetary:.0f}")
                    st.markdown(f"**Average Recency:** {segment_data['Recency'].mean():.0f} days")
                    st.markdown(f"**Average Frequency:** {segment_data['Frequency'].mean():.1f}")
                
                with col2:
                    # Recommendations based on segment
                    if segment == '🏆 Champions':
                        st.markdown("""
                        **Recommendations:**
                        - Reward loyalty with exclusive offers
                        - VIP customer service
                        - Early access to new products
                        - Referral incentive programs
                        """)
                    elif segment == '💎 Loyal Customers':
                        st.markdown("""
                        **Recommendations:**
                        - Upsell premium products
                        - Personalized recommendations
                        - Loyalty point programs
                        - Cross-sell complementary items
                        """)
                    elif segment == '🎯 Potential Loyalists':
                        st.markdown("""
                        **Recommendations:**
                        - Targeted promotions to increase frequency
                        - Membership programs
                        - Personalized email campaigns
                        - Free shipping incentives
                        """)
                    elif segment == '⚠️ At Risk':
                        st.markdown("""
                        **Recommendations:**
                        - Win-back campaigns
                        - Special discounts
                        - Customer feedback surveys
                        - Personalized re-engagement
                        """)
                    elif segment == '💤 Hibernating':
                        st.markdown("""
                        **Recommendations:**
                        - Reactivation campaigns
                        - Product updates/news
                        - Special comeback offers
                        - Survey for improvement areas
                        """)
                    else:  # Lost Customers
                        st.markdown("""
                        **Recommendations:**
                        - Analyze churn reasons
                        - Exit surveys
                        - Aggressive win-back offers
                        - Focus on preventing similar losses
                        """)
        
        # Revenue opportunity analysis
        st.markdown("### 💰 Revenue Opportunity Analysis")
        
        # Calculate potential revenue from improving segments
        if champions_count > 0:
            champions_avg = analyzer.rfm_data[analyzer.rfm_data['Segment'] == '🏆 Champions']['Monetary'].mean()
            
            opportunities = []
            for segment in ['💎 Loyal Customers', '🎯 Potential Loyalists', '⚠️ At Risk']:
                if segment in analyzer.rfm_data['Segment'].values:
                    segment_data = analyzer.rfm_data[analyzer.rfm_data['Segment'] == segment]
                    current_avg = segment_data['Monetary'].mean()
                    potential_increase = (champions_avg - current_avg) * 0.3  # 30% improvement assumption
                    total_potential = potential_increase * len(segment_data)
                    
                    if potential_increase > 0:
                        opportunities.append({
                            'Segment': segment,
                            'Customers': len(segment_data),
                            'Current Avg': current_avg,
                            'Potential Increase': potential_increase,
                            'Total Opportunity': total_potential
                        })
            
            if opportunities:
                opp_df = pd.DataFrame(opportunities)
                st.dataframe(opp_df.round(2), use_container_width=True)
                
                total_opportunity = opp_df['Total Opportunity'].sum()
                st.success(f"💡 **Total Revenue Opportunity: ${total_opportunity:,.0f}** (assuming 30% improvement in target segments)")
        
        # Marketing recommendations
        st.markdown("### 📢 Marketing Campaign Recommendations")
        
        st.markdown("""
            <style>
            .insight-box {
                background-color: #f2f4f8; 
                padding: 20px; 
                border-radius: 10px;
                margin-bottom: 20px;
                color: #000000; /* teks hitam agar jelas */
                font-size: 16px;
            }
            .success-box {
                background-color: #e6f4ea; 
                padding: 20px; 
                border-radius: 10px;
                color: #000000; /* teks hitam agar jelas */
                font-size: 16px;
            }
            .insight-box h4, .success-box h4 {
                margin-top: 0;
                color: #111111; /* heading lebih tegas */
            }
            </style>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="insight-box">
        <h4>🎯 Immediate Actions</h4>
        <ul>
            <li><strong>Champions & Loyal Customers:</strong> Launch referral programs to leverage their advocacy</li>
            <li><strong>Potential Loyalists:</strong> Create frequency-building campaigns with progressive rewards</li>
            <li><strong>At Risk Customers:</strong> Implement predictive churn prevention with personalized offers</li>
            <li><strong>Hibernating Customers:</strong> Deploy automated re-engagement sequences</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="success-box">
        <h4>🚀 Long-term Strategy</h4>
        <ul>
            <li>Implement real-time RFM scoring for dynamic segmentation</li>
            <li>Develop predictive models for customer lifetime value</li>
            <li>Create automated trigger campaigns based on RFM changes</li>
            <li>Build personalized product recommendation engine</li>
            <li>Establish customer success programs for high-value segments</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    
    # ===============================================
    # FOOTER
    # ===============================================
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <h3>🎓 Project Summary</h3>
        <p><strong>Techniques Used:</strong> RFM Analysis, K-Means Clustering, Hierarchical Clustering, DBSCAN, PCA, t-SNE, Anomaly Detection</p>
        <p><strong>Dataset:</strong> Online Retail with 540K+ transactions</p>
        <p><strong>Business Value:</strong> Customer segmentation strategy with actionable insights</p>
        <br>
        <p>📊 <em>Built with Streamlit, Plotly, and scikit-learn</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()