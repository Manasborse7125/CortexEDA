import streamlit as st
from google import genai
import io
import os
import json
from dotenv import load_dotenv
from PIL import Image
import time
import random

# Load environment variables
load_dotenv()

# 🔧 Convert Plotly figure to PIL Image
def fig_to_image(fig):
    # Support for Plotly figures
    if hasattr(fig, 'to_image'):
        try:
            # Requires kaleido installed
            img_bytes = fig.to_image(format="png")
            return Image.open(io.BytesIO(img_bytes))
        except Exception as e:
            st.error(f"Error converting Plotly figure to image: {e}")
            return None
    # Support for legacy Matplotlib figures (just in case)
    elif hasattr(fig, 'savefig'):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches='tight')
        buf.seek(0)
        return Image.open(buf)
    return None

# 🔑 Load Gemini model
def init_gemini():
    # Force reload environment variables to pick up changes in .env without restart
    load_dotenv(override=True)
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        # Fallback to streamlit secrets if .env not set, or raise clear error
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            raise ValueError("GEMINI_API_KEY not found in environment variables or secrets.")
            
    return genai.Client(api_key=api_key)

def generate_content_retry(client, model, contents, retries=5):
    base_delay = 2
    max_delay = 60
    import re
    
    for i in range(retries):
        try:
            return client.models.generate_content(model=model, contents=contents)
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str or "quota" in error_str.lower():
                if i < retries - 1:
                    # Check for server-requested string "retry in 12.34s"
                    wait_time = (base_delay * (2 ** i)) + random.uniform(0, 1) # Default exponential
                    
                    match = re.search(r"retry in (\d+\.?\d*)s", error_str.lower())
                    if match:
                        requested_wait = float(match.group(1))
                        # Add buffer
                        wait_time = max(wait_time, requested_wait + 1.0)
                    
                    if wait_time > 120: wait_time = 120
                    
                    msg = f"⏳ API Quota hit. Waiting {wait_time:.1f}s before retrying..."
                    print(msg)
                    try:
                        st.toast(msg, icon="⏳")
                    except:
                        pass # Fallback if outside st context
                        
                    time.sleep(wait_time)
                    continue
            raise e


# 🤖 Generate AI Plot Recommendations
# 🤖 Generate AI Plot Recommendations
def get_plot_recommendations(client, df):
    # Prepare data summary
    sample_data = df.head(5).to_string()
    dtypes = df.dtypes.astype(str).to_dict()
    
    prompt = f"""
    You are a senior data scientist. Analyze the following dataset sample and data types:
    
    Data Types: {dtypes}
    Sample Data (Top 5 Rows):
    {sample_data}
    
    Recommend the TOP 3 most insightful and distinct plots to visualize this data.
    Focus on finding meaningful trends, correlations, or distributions based on the ACTUAL VALUES.
    
    Return the response strictly as a valid JSON array of objects. Do not wrap in markdown code blocks.
    Each object must have the following keys:
    - "chart_type": One of [scatterplot, lineplot, barplot, countplot, boxplot, violinplot, histplot, kdeplot, heatmap, pairplot]
    - "x": The column name for x-axis (or null if not applicable)
    - "y": The column name for y-axis (or null if not applicable)
    - "hue": The column name for color encoding (or null if not applicable)
    - "reason": A short explanation (max 10 words) of why this plot is interesting.
    """
    
    try:
        response = generate_content_retry(
            client=client,
            model="gemini-2.5-flash",
            contents=prompt
        )
        # Robust Clean response
        text = response.text.strip()
        text = text.replace("```json", "").replace("```", "").strip()
            
        recommendations = json.loads(text)
        return recommendations
    except Exception as e:
        print(f"Error generating recommendations: {e}")
        return []

# 🤖 Generate AI insight
def generate_insight(client, df, chart_type, x_col="", y_col="", fig=None):
    prompt = f"""
    You are a data analyst. A user has plotted a {chart_type}.
    The selected columns were:
    X-axis: {x_col or 'Not used'}
    Y-axis: {y_col or 'Not used'}
    
    Based on the image of the plot, provide 3–5 insights in bullet points.
    Focus on trends, clusters, outliers, and correlations.
    """

    if fig:
        image = fig_to_image(fig)
        response = generate_content_retry(
            client=client,
            model="gemini-2.5-flash",
            contents=[image, prompt]
        )
    else:
        response = generate_content_retry(
            client=client,
            model="gemini-2.5-flash",
            contents=prompt
        )

    return response.text


