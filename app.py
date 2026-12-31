import streamlit as st
import pandas as pd
import joblib

# Set page title and header
st.set_page_config(page_title="E-commerce Purchase Predictor", page_icon="🛒", layout="wide")
st.title("🛒 E-commerce Purchase Predictor")
st.write("Enter the session information and select the classification threshold below to predict.")

# Load the pre-trained pipeline
@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

try:
    pipeline = load_model()
    st.success("Model pipeline loaded successfully!")
except Exception as e:
    st.error(f"Error loading the model pipeline: {e}")
    st.stop()

# Add threshold slider
st.sidebar.header("Classification Settings")
threshold = st.sidebar.slider(
    "Probability Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
    help="Threshold above which a session is predicted as 'Purchase'"
)

# Create two columns for user inputs
col1, col2 = st.columns(2)

with col1:
    browse_duration_sec = st.number_input("Browse Duration (seconds)", min_value=0.0, value=120.0, step=1.0)
    pages_viewed = st.number_input("Pages Viewed", min_value=0, value=5, step=1)
    cart_additions = st.number_input("Cart Additions", min_value=0, value=1, step=1)

with col2:
    previous_purchases = st.number_input("Previous Purchases", min_value=0, value=2, step=1)
    product_category = st.selectbox(
        "Product Category",
        options=['beauty', 'books', 'electronics', 'home', 'clothing', 'sports', 'toys', 'fashion', 'other']
    )
    traffic_source = st.selectbox(
        "Traffic Source",
        options=['ads', 'organic', 'direct', 'social', 'email', 'referral']
    )

# Assemble inputs into a single-row DataFrame with exact training column names
input_data = pd.DataFrame([{
    'browse_duration_sec': browse_duration_sec,
    'pages_viewed': pages_viewed,
    'cart_additions': cart_additions,
    'previous_purchases': previous_purchases,
    'product_category': product_category,
    'traffic_source': traffic_source
}])

# Predict button
if st.button("Predict"):
    try:
        # Get probabilities from model pipeline
        probabilities = pipeline.predict_proba(input_data)[0]
        purchase_probability = probabilities[1]

        st.write("--- ")
        st.metric(label="Estimated Purchase Probability", value=f"{purchase_probability * 100:.2f}%")
        st.write(f"**Selected Threshold:** {threshold:.2f}")

        if purchase_probability >= threshold:
            st.success("Decision: **Purchase** 🎉")
        else:
            st.warning("Decision: **No Purchase**")
    except Exception as e:
        st.error(f"Error during prediction: {e}")

# Section for conversion rate visualizations
st.write("--- ")
st.header("📊 Historical Purchase Conversion Rates")

try:
    # Load full dataset for stats
    df_stats = pd.read_csv('/content/03_ecommerce_purchase.csv')
    
    # Check if target 'purchase' exists
    if 'purchase' in df_stats.columns:
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.subheader("By Product Category")
            cat_conv = df_stats.groupby('product_category')['purchase'].mean().reset_index()
            cat_conv['Conversion Rate (%)'] = cat_conv['purchase'] * 100
            # Bar chart using Streamlit native charts
            st.bar_chart(data=cat_conv, x='product_category', y='Conversion Rate (%)', height=350)
            
        with chart_col2:
            st.subheader("By Traffic Source")
            source_conv = df_stats.groupby('traffic_source')['purchase'].mean().reset_index()
            source_conv['Conversion Rate (%)'] = source_conv['purchase'] * 100
            # Bar chart using Streamlit native charts
            st.bar_chart(data=source_conv, x='traffic_source', y='Conversion Rate (%)', height=350)
    else:
        st.warning("Unable to show conversion rates: 'purchase' column not found in dataset.")
except Exception as e:
    st.error(f"Error loading dataset for visualization: {e}")
