import streamlit as st
import scipy  # Needed for clustermap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from data_cleaner import clean_data
from plot_generator import generate_plot
from insight_generator import init_gemini, generate_insight, get_plot_recommendations

from io import BytesIO
from docx import Document
from docx.shared import Inches

def make_safe_for_arrow(df):
    """
    Converts object columns to strings to avoid PyArrow mixed-type errors.
    """
    d = df.copy()
    for col in d.select_dtypes(include=['object']):
        d[col] = d[col].astype(str)
    return d

st.set_page_config(page_title="AutoEDA", layout="wide")

# Custom CSS for Premium Look
st.markdown("""
    <style>
    /* Import Inter Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Headers */
    h1, h2, h3 {
        font-weight: 700;
        color: #1E293B;
    }

    /* Primary Button Styling */
    div.stButton > button:first-child {
        background-color: #0F172A;
        color: #ffffff;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        border: none;
        font-weight: 600;
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button:first-child:hover {
        background-color: #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #FFFFFF;
        border-radius: 8px 8px 0 0;
        box-shadow: 0 -1px 4px rgba(0,0,0,0.05); /* Slight lift */
        padding-left: 1rem;
        padding-right: 1rem;
        font-weight: 600;
        color: #64748B; /* Muted text for inactive */
    }
    .stTabs [aria-selected="true"] {
        background-color: #F1F5F9; /* Light slate active bg */
        color: #0F172A;
        border-bottom: 2px solid #0F172A;
    }

    /* Expander Styling */
    .streamlit-expanderHeader {
        background-color: #FFFFFF;
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid #E2E8F0;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-weight: 700;
        color: #0F172A;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📊 AutoEDA - Smart Analyzer with AI")

uploaded_file = st.file_uploader("📂 Upload your Excel/CSV file", type=["csv", "xlsx"])

if uploaded_file:
    file_ext = uploaded_file.name.split('.')[-1]

    try:
        # 1. Header Handling
        st.write("### Data Loading Options")
        no_header = st.checkbox("My dataset does not have headers (first row is data)", key='no_header')
        
        # Reset file pointer to beginning before reading
        uploaded_file.seek(0)
        
        header_arg = None if no_header else 0
        
        if file_ext == 'csv':
            encodings = ['utf-8', 'latin1', 'ISO-8859-1', 'cp1252']
            for encoding in encodings:
                try:
                    uploaded_file.seek(0)
                    # sep=None allows pandas to sniff the delimiter (requires engine='python')
                    df = pd.read_csv(uploaded_file, header=header_arg, encoding=encoding, sep=None, engine='python')
                    break
                except UnicodeDecodeError:
                    if encoding == encodings[-1]:
                        raise
                except Exception as e:
                    # If it's the last encoding and we still fail, raise
                    if encoding == encodings[-1]:
                        raise e
        else:
            df = pd.read_excel(uploaded_file, header=header_arg)

        # 2. Custom Headers Input
        if no_header:
            st.warning(f"Loaded {df.shape[1]} columns. Please provide names below.")
            custom_headers = st.text_input(
                f"Enter {df.shape[1]} column names separated by commas:", 
                placeholder="col1, col2, age, price..."
            )
            
            if custom_headers:
                prop_headers = [h.strip() for h in custom_headers.split(',')]
                if len(prop_headers) == df.shape[1]:
                    df.columns = prop_headers
                    st.success("✅ Headers updated successfully!")
                else:
                    st.error(f"❌ Error: You provided {len(prop_headers)} names, but the dataset has {df.shape[1]} columns.")
            else:
                # Default "Column 1, Column 2" if no input yet
                df.columns = [f"Column {i+1}" for i in range(df.shape[1])]

        # Clean Data (Automated)
        cleaned_df, cleaning_log = clean_data(df)

        # Tabs Layout
        tab1, tab2, tab3, tab4 = st.tabs([
            "🔍 Data Preview", 
            "📊 Exploratory Data Analysis", 
            "📈 Plotting Data", 
            "🧠 AI Insights"
        ])

        with tab1:
            st.subheader("Raw Data Preview")
            st.dataframe(make_safe_for_arrow(df.head()))
            st.write(f"**Original Shape:** {df.shape[0]} rows, {df.shape[1]} columns")

        with tab2:
            st.subheader("Exploratory Data Analysis")

            # Data Quality Overview
            st.write("### 🔍 Data Quality Overview")
            
            # Calculate missing values properly
            total_missing = cleaned_df.isnull().sum().sum()
            total_cells = cleaned_df.size
            missing_percent = (total_missing / total_cells) * 100
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Rows", cleaned_df.shape[0])
            col2.metric("Columns", cleaned_df.shape[1])
            col3.metric("Missing Values", f"{total_missing} ({missing_percent:.1f}%)")
            col4.metric("Numeric Columns", len(cleaned_df.select_dtypes(include=['number']).columns))

            # Cleaned Data Preview & Download
            st.write("### ✨ Cleaned Data Preview")
            st.dataframe(cleaned_df.head(), use_container_width=True)
            
            # Export Utility
            csv = cleaned_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Cleaned Data (CSV)",
                data=csv,
                file_name="cleaned_data.csv",
                mime="text/csv",
                type="primary"
            )

            with st.expander("📋 View Data Cleaning Log"):
                if cleaning_log:
                    for item in cleaning_log:
                        st.text(f"• {item}")
                else:
                    st.success("Data was clean. No changes were needed.")
            
            st.markdown("---")

            # Feature Selection
            numeric_cols = cleaned_df.select_dtypes(include=['number']).columns
            categorical_cols = cleaned_df.select_dtypes(include=['object', 'category']).columns

            eda_type = st.radio("Select Data Type to Analyze", ["Numeric Data", "Categorical Data"], horizontal=True)

            if eda_type == "Numeric Data":
                if len(numeric_cols) > 0:
                    st.write("### 🔢 Descriptive Statistics")
                    st.dataframe(cleaned_df.describe(), use_container_width=True)

                    st.write("### 📊 Distributions & Outliers")
                    
                    # Columns selector for deep dive
                    selected_num_col = st.selectbox("Select a numeric column to analyze:", numeric_cols)
                    
                    col_dist, col_box = st.columns(2)
                    
                    with col_dist:
                        st.write(f"**Distribution of {selected_num_col}**")
                        try:
                            fig_hist = px.histogram(cleaned_df, x=selected_num_col, marginal="rug", title=f"Histogram of {selected_num_col}")
                            st.plotly_chart(fig_hist, use_container_width=True)
                        except Exception as e:
                            st.error(f"Could not plot distribution: {e}")

                    with col_box:
                        st.write(f"**Outlier Detection (Boxplot)**")
                        try:
                            fig_box = px.box(cleaned_df, y=selected_num_col, title=f"Boxplot of {selected_num_col}")
                            st.plotly_chart(fig_box, use_container_width=True)
                            
                            # IQR Calculation for outliers
                            Q1 = cleaned_df[selected_num_col].quantile(0.25)
                            Q3 = cleaned_df[selected_num_col].quantile(0.75)
                            IQR = Q3 - Q1
                            lower_bound = Q1 - 1.5 * IQR
                            upper_bound = Q3 + 1.5 * IQR
                            outliers = cleaned_df[(cleaned_df[selected_num_col] < lower_bound) | (cleaned_df[selected_num_col] > upper_bound)]
                            st.info(f"detected {len(outliers)} potential outliers (IQR Method).")
                        except Exception as e:
                            st.error(f"Could not calculate outliers: {e}")

                    st.write("### 🔥 Correlation Matrix")
                    if len(numeric_cols) > 1:
                        try:
                            corr = cleaned_df[numeric_cols].corr()
                            fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', aspect="auto")
                            st.plotly_chart(fig_corr, use_container_width=True)
                        except Exception as e:
                            st.error(f"Could not generate correlation matrix: {e}")
                    else:
                        st.info("Need at least 2 numeric columns for correlation.")

                else:
                    st.warning("No numeric data found in this dataset.")

            else:
                if len(categorical_cols) > 0:
                    st.write("### 🔠 Categorical Analysis")
                    
                    selected_cat_col = st.selectbox("Select a categorical column to analyze:", categorical_cols)
                    
                    col_cat1, col_cat2 = st.columns(2)
                    
                    with col_cat1:
                        st.write(f"**Value Counts for {selected_cat_col}**")
                        val_counts = cleaned_df[selected_cat_col].value_counts().reset_index()
                        val_counts.columns = ['Category', 'Count']
                        st.dataframe(val_counts, use_container_width=True)
                        
                    with col_cat2:
                         st.write(f"**Bar Chart for {selected_cat_col}**")
                         try:
                             # Limit to top 20 for readability
                             top_20 = val_counts.head(20)
                             fig_bar = px.bar(top_20, x='Category', y='Count', title=f"Top 20 Categories in {selected_cat_col}")
                             st.plotly_chart(fig_bar, use_container_width=True)
                             if len(val_counts) > 20:
                                 st.caption(f"Showing top 20 of {len(val_counts)} unique categories.")
                         except Exception as e:
                             st.error(f"Could not plot bar chart: {e}")
                             
                else:
                    st.warning("No categorical data found in this dataset.")

        with tab3:
            st.subheader("Plot Your Data")

            # AI Recommendations Section
            if st.button("🤖 Generate AI Plot Recommendations"):
                with st.spinner("Asking Gemini for the best plots..."):
                    try:
                        model = init_gemini()
                        recs = get_plot_recommendations(model, cleaned_df)
                        st.session_state['plot_recs'] = recs
                    except Exception as e:
                        st.error(f"Failed to get recommendations: {e}")

            if 'plot_recs' in st.session_state:
                st.write("### 💡 Top 3 Recommended Plots")
                rec_cols = st.columns(3)
                for i, rec in enumerate(st.session_state['plot_recs']):
                    with rec_cols[i]:
                        st.info(f"**{rec['chart_type'].title()}**\n\n{rec['reason']}")
                        if st.button(f"Generate Plot {i+1}", key=f"rec_btn_{i}"):
                            st.session_state['chart_params'] = {
                                'type': rec['chart_type'],
                                'x': rec['x'],
                                'y': rec['y'],
                                'hue': rec.get('hue'),
                                'normalize': False
                            }
                            st.session_state['generated_plot'] = generate_plot(
                                cleaned_df, 
                                rec['chart_type'], 
                                rec['x'], 
                                rec['y'], 
                                hue=rec.get('hue'), 
                                normalize=False
                            )
                st.markdown("---")

            # Manual Plotting Controls
            st.write("### 🛠️ Manual Configuration")
            chart_types = [
                "scatterplot", "lineplot", "barplot", "countplot", "boxplot", "violinplot",
                "histplot", "kdeplot", "ecdf_plot", "density_contour", "density_heatmap",
                "pie_chart", "donut_chart", "treemap", "sunburst", "area_chart",
                "funnel_chart", "radar_chart", "bubble_chart",
                "scatter_3d", "line_3d",
                "pairplot", "heatmap", "clustermap"
            ]

            # Use session state values if available
            current_params = st.session_state.get('chart_params', {})
            
            # 2-Row Layout for Controls
            row1_col1, row1_col2, row1_col3 = st.columns(3)
            row2_col1, row2_col2, row2_col3 = st.columns(3)

            with row1_col1:
                try:
                    default_ix = chart_types.index(current_params.get('type', 'scatterplot'))
                except:
                    default_ix = 0
                chart_type = st.selectbox("Choose a chart type", chart_types, index=default_ix)
                normalize = st.checkbox("Normalize Data (0-1)", value=current_params.get('normalize', False))

            cols_list = list(cleaned_df.columns)
            
            # Dynamic Helper: What does this chart need?
            # Basic defaults
            show_x, show_y, show_z, show_hue, show_size = True, True, False, True, True
            
            if chart_type in ["pie_chart", "donut_chart"]:
                # X = Names, Y = Values
                show_x, show_y, show_z, show_hue, show_size = True, True, False, False, False
            elif chart_type in ["treemap", "sunburst"]:
                # X = Path1, Hue = Path2 (optional), Y = Values
                show_x, show_y, show_z, show_hue, show_size = True, True, False, True, False
            elif chart_type in ["scatter_3d", "line_3d"]:
                show_x, show_y, show_z, show_hue, show_size = True, True, True, True, True
            elif chart_type in ["heatmap", "clustermap", "pairplot"]:
                show_x, show_y, show_z, show_hue, show_size = False, False, False, True, False
            elif chart_type in ["countplot", "histplot", "kdeplot", "ecdf_plot"]:
                show_x, show_y, show_z, show_hue, show_size = True, False, False, True, False
            
            with row1_col2:
                x_axis = None
                if show_x:
                    try:
                        default_x = cols_list.index(current_params.get('x')) if current_params.get('x') in cols_list else 0
                    except: default_x = 0
                    x_axis = st.selectbox("X-axis (or Groups)", cleaned_df.columns, index=default_x)

            with row1_col3:
                y_axis = None
                if show_y:
                    try:
                        default_y = cols_list.index(current_params.get('y')) if current_params.get('y') in cols_list else 0
                    except: default_y = 0
                    y_axis = st.selectbox("Y-axis (or Values)", cleaned_df.columns, index=default_y)

            # Row 2: Advanced Options (Z, Hue, Size)
            with row2_col1:
                z_axis = None
                if show_z:
                    z_axis = st.selectbox("Z-axis", cleaned_df.columns, key='z_axis_sel')
            
            with row2_col2:
                hue_col = None
                if show_hue:
                    hue_col = st.selectbox("Color By (Hue)", ["None"] + cols_list, key='hue_sel')
                    if hue_col == "None": hue_col = None

            with row2_col3:
                size_col = None
                if show_size:
                    # Filter for numeric only mostly
                    num_list = list(cleaned_df.select_dtypes(include=[np.number]).columns)
                    if num_list:
                        size_col = st.selectbox("Size By", ["None"] + num_list, key='size_sel')
                        if size_col == "None": size_col = None
                    else:
                        st.caption("No numeric columns for size.")

            if st.button("Generate Plot", type="primary"):
                st.session_state['generated_plot'] = generate_plot(
                    cleaned_df, chart_type, x_axis, y_axis, z_col=z_axis, hue=hue_col, size_col=size_col, normalize=normalize
                )
                st.session_state['chart_params'] = {
                    'type': chart_type, 'x': x_axis, 'y': y_axis, 
                    'z': z_axis, 'hue': hue_col, 'size': size_col, 'normalize': normalize
                }

            if 'generated_plot' in st.session_state and st.session_state['generated_plot']:
                # Interactive Plotly Chart
                try:
                     st.plotly_chart(st.session_state['generated_plot'], use_container_width=True)
                except:
                     st.plotly_chart(st.session_state['generated_plot'], use_container_width=True)

        with tab4:
            st.subheader("AI-Powered Insights")
            if 'generated_plot' in st.session_state and st.session_state['generated_plot']:
                fig = st.session_state['generated_plot']
                params = st.session_state.get('chart_params', {})
                
                if st.button("Generate Insight with Gemini"):
                    with st.spinner("Analyzing plot..."):
                        try:
                            # Save plot to buffer for AI and Report logic is handled inside helper now or below:
                            # If it's plotly, fig_to_image converts it.
                            model = init_gemini()
                            insight = generate_insight(model, cleaned_df, params.get('type'), params.get('x'), params.get('y'), fig=fig)
                            st.success("Insight Generated!")
                            st.markdown(insight)

                            # Generate DOCX Report
                            doc = Document()
                            doc.add_heading("AutoEDA Report", level=1)
                            doc.add_paragraph(f"Chart Type: {params.get('type')}")
                            if params.get('x'): doc.add_paragraph(f"X-axis: {params.get('x')}")
                            if params.get('y'): doc.add_paragraph(f"Y-axis: {params.get('y')}")
                            
                            doc.add_heading("AI Insight", level=2)
                            doc.add_paragraph(insight)
                            
                            # Convert Plotly fig to image for DOCX
                            if hasattr(fig, 'to_image'):
                                img_bytes = fig.to_image(format="png")
                                img_buf = BytesIO(img_bytes)
                                doc.add_picture(img_buf, width=Inches(5.5))
                            
                            output_buf = BytesIO()
                            doc.save(output_buf)
                            output_buf.seek(0)
                             
                            st.download_button(
                                label="📥 Download Report (DOCX)",
                                data=output_buf,
                                file_name="AutoEDA_Report.docx",
                                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                            )

                        except Exception as e:
                            st.error(f"Failed to generate insight: {e}")
            else:
                st.info("Please generate a plot in the 'Plotting Data' tab first.")

    except Exception as e:
        st.error(f"❌ Failed to process the file: {e}")
else:
    st.info("📥 Upload an Excel or CSV file to get started.")