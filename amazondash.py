import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
import ssl

# Fix SSL for NLTK
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download required data
try:
    nltk.download("vader_lexicon", quiet=True)
except:
    pass

# Load data (cache for performance)
@st.cache_data
def load_data(filepath_or_buffer='/Users/dxrshn/Desktop/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv'):
    df = pd.read_csv(filepath_or_buffer)
    # Clean data
    df = df.dropna(subset=['reviews.text', 'reviews.rating'])
    df = df.drop_duplicates(subset=['reviews.text', 'reviews.title'], keep='first')
    df['reviews.rating'] = pd.to_numeric(df['reviews.rating'], errors='coerce')
    df = df[(df['reviews.rating'] >= 1) & (df['reviews.rating'] <= 5)]
    df['reviews.text'] = df['reviews.text'].str.strip()
    df['reviews.title'] = df['reviews.title'].str.strip()
    df = df[df['reviews.text'].str.len() > 0]
    
    # Sentiment analysis
    sia = SentimentIntensityAnalyzer()
    df['sentiment_scores'] = df['reviews.text'].apply(lambda x: sia.polarity_scores(str(x)))
    df['sentiment_compound'] = df['sentiment_scores'].apply(lambda x: x['compound'])
    
    def categorize_sentiment(score):
        if score >= 0.05:
            return 'Positive'
        elif score <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'
    
    df['sentiment_category'] = df['sentiment_compound'].apply(categorize_sentiment)
    return df

st.set_page_config(page_title="Amazon Reviews Analytics", layout="wide", initial_sidebar_state="expanded")

# Custom styling
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #FF9900;
        font-size: 2.5em;
        font-weight: bold;
    }
    .subtitle {
        text-align: center;
        color: #146EB4;
        font-size: 1.2em;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">📊 Amazon Product Reviews Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Market Intelligence Dashboard</div>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio("Select Module", 
    ["📊 Overview", "📈 Trend Analysis", "💬 Sentiment Analysis", 
     "🏆 Product Success", "📌 Strategic Insights"])

# Load data
try:
    df = load_data()
except (PermissionError, FileNotFoundError) as e:
    st.error(f"⚠️ **Could not automatically load the dataset from the Desktop**.")
    st.info("MacOS security restrictions may be blocking access. Please upload the file manually below:")
    uploaded_file = st.file_uploader("Upload Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv", type="csv")
    if uploaded_file is not None:
        df = load_data(uploaded_file)
    else:
        st.stop()
except Exception as e:
    st.error(f"An unexpected error occurred: {e}")
    st.stop()

# Page: Overview
if page == "📊 Overview":
    st.header("📊 Market Overview Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Reviews", f"{len(df):,}", "Cleaned & Analyzed")
    col2.metric("Avg Rating", f"{df['reviews.rating'].mean():.2f}⭐", "Overall Market")
    col3.metric("Brands Analyzed", df['brand'].nunique(), "Unique Brands")
    col4.metric("Positive Sentiment", f"{(df['sentiment_category']=='Positive').sum()/len(df)*100:.1f}%", "Overall")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⭐ Rating Distribution")
        fig1 = px.histogram(df, x='reviews.rating', nbins=5, 
                           labels={'reviews.rating': 'Rating', 'count': 'Number of Reviews'},
                           color_discrete_sequence=['#FF9900'])
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        st.subheader("😊 Sentiment Distribution")
        sentiment_counts = df['sentiment_category'].value_counts()
        fig2 = px.pie(values=sentiment_counts.values, names=sentiment_counts.index,
                     color_discrete_map={'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#95a5a6'})
        st.plotly_chart(fig2, use_container_width=True)
    
    st.markdown("---")
    st.subheader("📈 Key Insights")
    col1, col2, col3 = st.columns(3)
    col1.info(f"✅ **Positive Reviews**: {(df['sentiment_category']=='Positive').sum()/len(df)*100:.1f}%")
    col2.warning(f"❌ **Negative Reviews**: {(df['sentiment_category']=='Negative').sum()/len(df)*100:.1f}%")
    col3.info(f"📊 **Average Rating**: {df['reviews.rating'].mean():.2f}/5.0")

# Page: Trend Analysis
elif page == "📈 Trend Analysis":
    st.header("📈 Brand Trend Analysis")
    
    # Dropdown for category
    selected_brand = st.selectbox("Select Brand:", sorted(df['brand'].unique()))
    
    brand_data = df[df['brand'] == selected_brand]
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg Rating", f"{brand_data['reviews.rating'].mean():.2f}⭐")
    col2.metric("Review Count", f"{len(brand_data):,}")
    col3.metric("Positive %", f"{(brand_data['sentiment_category']=='Positive').sum()/len(brand_data)*100:.1f}%")
    col4.metric("Avg Sentiment", f"{brand_data['sentiment_compound'].mean():.2f}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Rating vs Sentiment")
        fig = px.scatter(brand_data, x='reviews.rating', y='sentiment_compound',
                        title=f"Analysis for {selected_brand}",
                        labels={'reviews.rating': 'Rating', 'sentiment_compound': 'Sentiment Score'},
                        opacity=0.6)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Sentiment Breakdown")
        sentiment_counts = brand_data['sentiment_category'].value_counts()
        fig = px.bar(x=sentiment_counts.index, y=sentiment_counts.values,
                    labels={'x': 'Sentiment', 'y': 'Count'},
                    color_discrete_map={'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#95a5a6'})
        st.plotly_chart(fig, use_container_width=True)

# Page: Sentiment Analysis
elif page == "💬 Sentiment Analysis":
    st.header("💬 Live Sentiment Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_input = st.text_area("Enter review text to analyze:", height=150)
    
    with col2:
        st.subheader("Analysis Result")
        if user_input:
            sia = SentimentIntensityAnalyzer()
            scores = sia.polarity_scores(user_input)
            
            st.metric("Compound Score", f"{scores['compound']:.2f}", 
                     delta=f"Pos: {scores['pos']:.2f}, Neg: {scores['neg']:.2f}")
            
            sentiment = "Positive ✅" if scores['compound'] >= 0.05 else "Negative ❌" if scores['compound'] <= -0.05 else "Neutral 😐"
            st.success(f"**Sentiment: {sentiment}**")
        else:
            st.info("Enter text above to analyze")
    
    st.markdown("---")
    st.subheader("📊 Overall Sentiment Statistics")
    
    col1, col2, col3 = st.columns(3)
    pos_pct = (df['sentiment_category'] == 'Positive').sum() / len(df) * 100
    neg_pct = (df['sentiment_category'] == 'Negative').sum() / len(df) * 100
    neu_pct = (df['sentiment_category'] == 'Neutral').sum() / len(df) * 100
    
    col1.metric("Positive", f"{pos_pct:.1f}%")
    col2.metric("Negative", f"{neg_pct:.1f}%")
    col3.metric("Neutral", f"{neu_pct:.1f}%")

# Page: Product Success
elif page == "🏆 Product Success":
    st.header("🏆 Product Success Scoring")
    
    # Calculate success metrics
    success_metrics = df.groupby('brand').agg({
        'reviews.rating': ['mean', 'count'],
        'sentiment_compound': 'mean',
        'sentiment_category': lambda x: (x == 'Positive').sum() / len(x) * 100
    }).round(2)
    
    success_metrics.columns = ['Avg_Rating', 'Review_Count', 'Avg_Sentiment', 'Positive_Ratio']
    
    # Calculate success score
    min_count = success_metrics['Review_Count'].min()
    max_count = success_metrics['Review_Count'].max()
    success_metrics['Volume_Normalized'] = ((success_metrics['Review_Count'] - min_count) / (max_count - min_count)) * 100
    
    success_metrics['Success_Score'] = (
        (success_metrics['Avg_Rating'] / 5 * 100 * 0.4) +
        ((success_metrics['Avg_Sentiment'] + 1) / 2 * 100 * 0.3) +
        (success_metrics['Volume_Normalized'] * 0.3)
    ).round(2)
    
    success_metrics = success_metrics.sort_values('Success_Score', ascending=False)
    
    st.subheader("Formula: (Rating × 40%) + (Sentiment × 30%) + (Volume × 30%)")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🏆 Top Products")
        for idx, (brand, row) in enumerate(success_metrics.head(5).iterrows(), 1):
            st.write(f"**{idx}. {brand}**")
            st.write(f"Score: {row['Success_Score']:.1f}/100 | Rating: {row['Avg_Rating']:.2f}⭐")
    
    with col2:
        st.subheader("Success Score Distribution")
        fig = px.bar(success_metrics.head(10).reset_index(), 
                    x='brand', y='Success_Score',
                    color='Success_Score',
                    color_continuous_scale='RdYlGn')
        st.plotly_chart(fig, use_container_width=True)

# Page: Strategic Insights
elif page == "📌 Strategic Insights":
    st.header("📌 MBA-Level Strategic Recommendations")
    
    st.info("Based on data-driven analysis of 18,557+ reviews")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.success("**✅ KEY FINDINGS**")
        st.write("- 82.2% positive sentiment")
        st.write("- Avg rating: 4.49/5")
        st.write("- Market is BULLISH")
    
    with col2:
        st.warning("**⚠️ OPPORTUNITIES**")
        st.write("- 745 hidden dissatisfactions")
        st.write("- 157 pricing issues")
        st.write("- Battery life critical")
    
    with col3:
        st.info("**💡 RECOMMENDATIONS**")
        st.write("- Focus on battery durability")
        st.write("- Review pricing strategy")
        st.write("- Scale proven winners")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 EXPAND")
        st.write("Products with Success Score > 75:")
        st.write("• **SCALE AGGRESSIVELY**")
        st.write("• Increase marketing spend")
        st.write("• Expand distribution network")
        st.write("• Add product variants")
    
    with col2:
        st.subheader("🔧 IMPROVE")
        st.write("Products with Success Score 50-75:")
        st.write("• **ADDRESS ISSUES**")
        st.write("• Integrate customer feedback")
        st.write("• Quality improvements")
        st.write("• Targeted marketing")
    
    st.markdown("---")
    st.subheader("🎯 Top Keywords Driving Reviews")
    
    keywords_data = {
        'Keyword': ['batteries', 'great', 'good', 'price', 'tablet'],
        'Mentions': [6660, 6018, 3981, 3682, 3509],
        'Impact': ['CRITICAL', 'POSITIVE', 'POSITIVE', 'MIXED', 'PRODUCT']
    }
    
    st.dataframe(pd.DataFrame(keywords_data), use_container_width=True)
    
    st.markdown("---")
    st.success("📊 Dashboard created successfully! For detailed analysis, refer to the Jupyter notebook.")

st.sidebar.markdown("---")
st.sidebar.info("💡 **Tips**: Use dropdown to filter by brand and explore trends. Check strategic insights for actionable recommendations.")
