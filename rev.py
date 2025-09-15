import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
import google.generativeai as genai
import re
from utils import ProductAnalyzer   # ✅ reuse brother’s review generator
 
# ------------------------- NLTK setup -------------------------
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords')
 
# ------------------------- Gemini 1.5 Flash Setup -------------------------
GEMINI_API_KEY = "AIzaSyCxo_j_IzzG4iICsUmjMiClncZ3ukG81HQ"
genai.configure(api_key=GEMINI_API_KEY)
 
# ------------------------- SERPAPI Setup -------------------------
SERPAPI_KEY = "d1b9c5aa964fbd7a989fdb623f7a3a1fb82454166ff65fd2a6313638b0d8c3a1"
BASE_URL = "https://serpapi.com/search.json"
 
# Initialize analyzer for mock reviews
analyzer = ProductAnalyzer("", SERPAPI_KEY)
 
def generate_gemini_insight(product_name, df, features, insight_type):
    if df.empty:
        return "No reviews available to generate insights."
    review_text = " ".join(df['Review Text'].astype(str).tolist()[:10])
    if insight_type == "sentiment":
        prompt = f"""
        You are a product analyst. Analyze the sentiment of the reviews for '{product_name}' and provide a simple, 3-sentence summary for a customer. Reviews: {review_text}
        """
    elif insight_type == "best_option":
        prompt = f"""
        You are a product reviewer. Based on the reviews for '{product_name}', give a simple, 3-sentence summary highlighting its key strengths. Reviews: {review_text} Key features: {', '.join(features)}
        """
    else:
        return "Invalid insight type."
    try:
        model = genai.GenerativeModel(model_name="gemini-1.5-flash")
        chat = model.start_chat()
        response = chat.send_message(prompt)
        return response.text
    except Exception as e:
        return f"Could not generate AI insights: {e}"
 
# ------------------------- Optimized Feature Extraction -------------------------
def get_product_features(df, top_n=8):
    if df.empty:
        return []
    reviews_text = " ".join(df['Review Text'].astype(str).tolist()[:7])
    prompt = f"""
    Extract the top {top_n} product features mentioned in these reviews.  
    Output should be a short, comma-separated list of keywords only.  
    Reviews: {reviews_text}
    """
    try:
        model = genai.GenerativeModel(model_name="gemini-1.5-flash")
        response = model.generate_content(prompt)
        features = [f.strip().lower() for f in response.text.split(',')]
        features = list(dict.fromkeys([f for f in features if len(f) > 2]))
        return features[:top_n]
    except Exception as e:
        st.error(f"Error extracting features: {e}")
        return []
 
# ------------------------- Product Alias / Keyword Mapping -------------------------
aliases = {
    "apple air pods": "airpods",
    "samsung galaxy buds": "galaxy buds",
    "samsung galaxy s23": "galaxy s23"
}
 
def map_product_name(product_name):
    product_name = product_name.lower()
    return aliases.get(product_name, product_name)
 
# ------------------------- Fetch Reviews -------------------------
def fetch_reviews(product_name, max_results=20):
    search_key = map_product_name(product_name)
    params = {
        "engine": "google_shopping",
        "q": product_name,
        "hl": "en",
        "gl": "in",  # India market
        "tbm": "shop",
        "api_key": SERPAPI_KEY,
    }
    try:
        response = requests.get(BASE_URL, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        return None, f"❌ Network Error: {e}"
    except Exception as e:
        return None, f"❌ API Error: {e}"
 
    reviews_list = []
    if "shopping_results" in data:
        for item in data["shopping_results"][:max_results]:
            title = item.get("title", "Unknown Product")
            rating = item.get("rating")
            # use mock/realistic reviews instead of snippet
            reviews = analyzer.get_real_reviews(title, count=3)
            description = " ".join(set(reviews)) if reviews else title
 
            # ✅ Live price from SerpAPI (handle ranges safely)
            price_inr = None
            if "extracted_price" in item and item["extracted_price"]:
                price_inr = float(item["extracted_price"])
            elif "price" in item and item["price"]:
                try:
                    first_val = item["price"].split("—")[0]
                    price_inr = float(re.sub(r"[^\d.]", "", first_val))
                except:
                    price_inr = None
 
            if rating is None or not price_inr:
                continue
 
            blob = TextBlob(description)
            polarity = blob.sentiment.polarity
            sentiment = "Positive" if polarity > 0.1 else "Negative" if polarity < -0.1 else "Neutral"
 
            reviews_list.append({
                "Product": title,
                "Rating": rating,
                "Review Text": description,
                "Sentiment": sentiment,
                "Price (INR)": price_inr
            })
 
    if not reviews_list:
        return None, "⚠️ No valid product reviews found."
    return pd.DataFrame(reviews_list), None
 
# ------------------------- Feature Analysis -------------------------
def feature_analysis(df, features):
    feature_scores = {}
    if df.empty:
        return {}
    for feature in features:
        relevant_reviews = df[df["Review Text"].str.contains(feature, case=False, na=False)]
        pos_count = (relevant_reviews["Sentiment"] == "Positive").sum()
        neg_count = (relevant_reviews["Sentiment"] == "Negative").sum()
        feature_scores[feature] = pos_count - neg_count
    return feature_scores
 
# ------------------------- Recommendation Score -------------------------
def calculate_recommendation_score(df, budget):
    if df.empty:
        return 0
    # Rating score
    avg_rating = df["Rating"].mean()
    rating_score = avg_rating * 2  
    # Sentiment score
    pos = (df["Sentiment"] == "Positive").sum()
    neg = (df["Sentiment"] == "Negative").sum()
    sentiment_score = max(0, min(10, (pos - neg) / max(len(df),1) * 10 + 5))
    # Reviews score
    reviews_score = min(10, len(df) / 20)
    # Price score
    min_price = df["Price (INR)"].min()
    if min_price:
        price_score = max(0, min(10, (budget - min_price) / budget * 10 + 5))
    else:
        price_score = 5
    # Weighted total
    total = (
        rating_score * 0.35 +
        sentiment_score * 0.25 +
        reviews_score * 0.15 +
        price_score * 0.25
    )
    return round(total, 2)
 
# ------------------------- Streamlit UI -------------------------
st.set_page_config(page_title="Smart Product Analyzer", layout="wide")
st.title("📊 Smart Product Analyzer")
st.markdown("Compare products based on reviews, sentiment, and features. Prices shown in **INR** ")
 
st.sidebar.header("🔍 Product Comparison Setup")
product1_name = st.sidebar.text_input("Enter the first product name:", key="prod1")
product2_name = st.sidebar.text_input("Enter the second product name:", key="prod2")
user_budget = st.sidebar.number_input("Enter your maximum budget (INR):", min_value=0.0, value=50000.0, step=1000.0, format="%.0f", key="budget")
compare_button = st.sidebar.button("✨ Compare Products", key="compare_btn")
 
if compare_button:
    if not product1_name or not product2_name:
        st.warning("⚠️ Please enter names for both products.")
    else:
        with st.spinner(f"Fetching reviews for '{product1_name}'..."):
            df1, err1 = fetch_reviews(product1_name)
        with st.spinner(f"Fetching reviews for '{product2_name}'..."):
            df2, err2 = fetch_reviews(product2_name)
 
        if err1: st.error(err1)
        if err2: st.error(err2)
 
        if df1 is not None and df2 is not None:
            df1 = df1.dropna(subset=['Rating', 'Review Text'])
            df2 = df2.dropna(subset=['Rating', 'Review Text'])
 
            with st.spinner("Extracting features..."):
                features1 = get_product_features(df1)
                features2 = get_product_features(df2)
                extracted_features = list(set(features1 + features2))
 
            tab1, tab2, tab3, tab4 = st.tabs(["📝 Raw Reviews", "📈 Sentiment & Ratings", "🛠️ Feature Analysis", "🏆 Best Option & AI Insights"])
 
            with tab1:
                st.subheader(f"Raw Reviews for '{product1_name}'")
                st.dataframe(df1.head(50), use_container_width=True)
                st.subheader(f"Raw Reviews for '{product2_name}'")
                st.dataframe(df2.head(50), use_container_width=True)
 
            with tab2:
                st.subheader("Sentiment & Ratings")
                combined_df = pd.concat([df1.assign(Source=product1_name), df2.assign(Source=product2_name)])
                sentiment_counts = combined_df.groupby(["Source", "Sentiment"]).size().unstack(fill_value=0)
                avg_ratings = combined_df.groupby("Source")["Rating"].mean().reset_index()
 
                col1, col2 = st.columns([1,1])
                with col1:
                    st.markdown("### Sentiment Distribution")
                    fig_sentiment, ax_sentiment = plt.subplots(figsize=(4,3))
                    sentiment_counts.plot(kind="bar", stacked=True, ax=ax_sentiment, width=0.6)
                    for container in ax_sentiment.containers:
                        ax_sentiment.bar_label(container, label_type='center', fontsize=8)
                    ax_sentiment.set_xlabel("")
                    ax_sentiment.set_ylabel("Count")
                    ax_sentiment.legend(title="Sentiment", fontsize=8)
                    st.pyplot(fig_sentiment, use_container_width=True)
                with col2:
                    st.markdown("### Average Ratings")
                    fig_rating, ax_rating = plt.subplots(figsize=(4,3))
                    bars = ax_rating.bar(avg_ratings["Source"], avg_ratings["Rating"], color=['#1f77b4', '#ff7f0e'])
                    ax_rating.set_ylim(0, 5)
                    ax_rating.set_ylabel("Avg Rating")
                    for bar in bars:
                        height = bar.get_height()
                        ax_rating.text(bar.get_x() + bar.get_width()/2, height + 0.05, f'{height:.2f}', ha='center', va='bottom', fontsize=8)
                    st.pyplot(fig_rating, use_container_width=True)
 
                st.markdown("### 💡 AI Insights")
                col_i1, col_i2 = st.columns(2)
                with col_i1:
                    ai_insight1 = generate_gemini_insight(product1_name, df1, extracted_features, "sentiment")
                    st.info(f"**{product1_name}:** {ai_insight1}")
                with col_i2:
                    ai_insight2 = generate_gemini_insight(product2_name, df2, extracted_features, "sentiment")
                    st.info(f"**{product2_name}:** {ai_insight2}")
 
            with tab3:
                st.subheader("Feature Analysis")
                feat_scores1 = feature_analysis(df1, extracted_features)
                feat_scores2 = feature_analysis(df2, extracted_features)
 
                feature_summary = []
                for feature in extracted_features:
                    score1 = feat_scores1.get(feature, 0)
                    score2 = feat_scores2.get(feature, 0)
                    diff = score1 - score2
                    if diff > 0:
                        st.markdown(f"✅ **{product1_name}** performs better for **{feature}**")
                        feature_summary.append(f"{product1_name} is better in {feature}.")
                    elif diff < 0:
                        st.markdown(f"✅ **{product2_name}** performs better for **{feature}**")
                        feature_summary.append(f"{product2_name} is better in {feature}.")
                    else:
                        st.markdown(f"🤝 Both products are similar in **{feature}**")
                        feature_summary.append(f"Both products are similar in {feature}.")
 
                if feature_summary:
                    feature_prompt = f"""
                    You are a product assistant. Based on the following summary of feature comparisons:
                    {', '.join(feature_summary)},
                    write a short, simple message (2-3 sentences) for a customer explaining which product is better overall and in which aspects.
                    """
                    try:
                        model = genai.GenerativeModel(model_name="gemini-1.5-flash")
                        response = model.generate_content(feature_prompt)
                        st.markdown("### 💡 AI Feature Insight")
                        st.info(response.text)
                    except Exception as e:
                        st.error(f"Could not generate AI feature insight: {e}")
 
            with tab4:
                st.subheader("Best Option & Budget Check")
 
                # Compute recommendation scores
                score1 = calculate_recommendation_score(df1, user_budget)
                score2 = calculate_recommendation_score(df2, user_budget)
 
                st.write(f"🔹 **{product1_name}** → Score: {score1}/10")
                st.write(f"🔹 **{product2_name}** → Score: {score2}/10")
 
                if score1 > score2:
                    best_product, best_df = product1_name, df1
                    other_product, other_df = product2_name, df2
                    best_score = score1
                else:
                    best_product, best_df = product2_name, df2
                    other_product, other_df = product1_name, df1
                    best_score = score2
 
                st.markdown(f"🏆 **Best Option: {best_product}** (Score: {best_score}/10)")
                st.markdown(f"💡 Based on ratings, sentiment, reviews, and price, **{best_product}** is recommended.")
 
                # Budget check
                min_price = best_df["Price (INR)"].min()
                if min_price and min_price <= user_budget:
                    st.success(f"✅ {best_product} is within your budget of ₹{user_budget:,.0f}.")
                else:
                    st.warning(f"⚠️ {best_product} is above your budget of ₹{user_budget:,.0f}.")
                    other_price = other_df["Price (INR)"].min()
                    if other_price and other_price <= user_budget:
                        st.info(f"👉 Consider **{other_product}**, which is within your budget at ₹{other_price:,.0f}.")
else:
    st.markdown("## Welcome! 🚀 Use the sidebar to compare two products within your budget.")
 
 