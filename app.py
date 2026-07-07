import streamlit as st
import pandas as pd
import os
import json
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Recommender", layout="wide")

st.title("🛒 E-Commerce Recommendation System")

# Sidebar
st.sidebar.title("⚙️ Settings")
top_n = st.sidebar.slider("Recommendations", 1, 10, 5)

# Load dataset
files = [f for f in os.listdir() if f.endswith('.csv') or f.endswith('.json')]

file_path = [f for f in files if "ratings" in f.lower()][0]

# Load ratings safely
data = []
with open(file_path, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        try:
            data.append(json.loads(line))
        except:
            continue
        if i > 15000:
            break

df = pd.DataFrame(data)

# Clean
df = df[['reviewerID','asin','overall']]
df.columns = ['user_id','product_id','rating']

# Load metadata
product_map = {}

if os.path.exists("meta_Electronics.json"):
    meta_data = []
    with open("meta_Electronics.json", 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            try:
                meta_data.append(json.loads(line))
            except:
                continue
            if i > 20000:
                break

    meta_df = pd.DataFrame(meta_data)

    if 'asin' in meta_df.columns and 'title' in meta_df.columns:
        meta_df = meta_df[['asin','title']].dropna()
        product_map = dict(zip(meta_df['asin'], meta_df['title']))

st.sidebar.write("Products with names:", len(product_map))

# Matrix
matrix = df.pivot_table(index='user_id', columns='product_id', values='rating').fillna(0)

similarity = cosine_similarity(matrix)
user_ids = list(matrix.index)

# Recommend
def recommend_products(user_index, top_n=5):
    scores = list(enumerate(similarity[user_index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommended = set()

    for i in scores[1:15]:
        user_data = matrix.iloc[i[0]]
        products = user_data[user_data >= 3].index
        recommended.update(products)

        if len(recommended) >= top_n:
            break

    if len(recommended) == 0:
        return df['product_id'].value_counts().head(top_n).index.tolist()

    return list(recommended)[:top_n]

# UI
user_index = st.number_input("Enter User Index", min_value=0)

if st.button("Recommend"):

    if user_index >= len(user_ids):
        st.error("Invalid user index")
    else:
        products = recommend_products(user_index, top_n)

        st.success("🎯 Recommended Products")

        for p in products:
            name = product_map.get(p)

            if name:
                st.write(f"🛍️ {name}")
            else:
                st.write(f"🛍️ Product ID: {p}")