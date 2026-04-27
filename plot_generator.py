import plotly.express as px
import plotly.figure_factory as ff
import pandas as pd
import numpy as np
import streamlit as st

def generate_plot(df, chart_type, x_col=None, y_col=None, z_col=None, hue=None, size_col=None, normalize=False):
    """
    Generates a Plotly Figure based on the selected chart type and columns.
    Supports extended list of 20+ chart types for data science.
    """
    
    # Work on a copy
    plot_df = df.copy()

    # Data Normalization
    if normalize:
        numeric_cols = plot_df.select_dtypes(include=[np.number]).columns
        if not numeric_cols.empty:
            plot_df[numeric_cols] = (plot_df[numeric_cols] - plot_df[numeric_cols].min()) / (plot_df[numeric_cols].max() - plot_df[numeric_cols].min())

    # Validate Inputs
    if hue and (isinstance(hue, str) and hue.lower() == 'none' or hue not in plot_df.columns): hue = None
    if size_col and (isinstance(size_col, str) and size_col.lower() == 'none' or size_col not in plot_df.columns): size_col = None
    if z_col and (isinstance(z_col, str) and z_col.lower() == 'none' or z_col not in plot_df.columns): z_col = None

    try:
        fig = None
        
        # --- BASIC PLOTS ---
        if chart_type == "scatterplot":
            fig = px.scatter(plot_df, x=x_col, y=y_col, color=hue, size=size_col, title=f"Scatter: {x_col} vs {y_col}")

        elif chart_type == "lineplot":
            fig = px.line(plot_df, x=x_col, y=y_col, color=hue, title=f"Line: {x_col} vs {y_col}")

        elif chart_type == "barplot":
            fig = px.bar(plot_df, x=x_col, y=y_col, color=hue, title=f"Bar: {x_col}")

        elif chart_type == "countplot":
            fig = px.histogram(plot_df, x=x_col, color=hue, title=f"Count: {x_col}").update_yaxes(title="Count")

        elif chart_type == "pie_chart":
            # For pie charts, we need aggregated data
            if pd.api.types.is_numeric_dtype(plot_df[y_col]):
                if pd.api.types.is_categorical_dtype(plot_df[x_col]) or plot_df[x_col].dtype == 'object':
                    # Group by categorical x and sum numeric y
                    grouped = plot_df.groupby(x_col)[y_col].sum().reset_index()
                    fig = px.pie(grouped, names=x_col, values=y_col, title=f"Pie: {x_col} (Sum of {y_col})")
                else:
                    # If x is also numeric, perhaps sum all numeric columns and make pie of column totals
                    numeric_cols = plot_df.select_dtypes(include=[np.number]).columns
                    sums = plot_df[numeric_cols].sum()
                    sums_df = sums.reset_index()
                    sums_df.columns = ['Column', 'Total']
                    fig = px.pie(sums_df, names='Column', values='Total', title="Pie: Total Sums of Numeric Columns")
            else:
                # If y is not numeric, count occurrences
                grouped = plot_df.groupby(x_col).size().reset_index(name='count')
                fig = px.pie(grouped, names=x_col, values='count', title=f"Pie: {x_col} (Counts)")
            
        elif chart_type == "donut_chart":
            # Similar to pie chart
            if pd.api.types.is_numeric_dtype(plot_df[y_col]):
                if pd.api.types.is_categorical_dtype(plot_df[x_col]) or plot_df[x_col].dtype == 'object':
                    grouped = plot_df.groupby(x_col)[y_col].sum().reset_index()
                    fig = px.pie(grouped, names=x_col, values=y_col, hole=0.4, title=f"Donut: {x_col} (Sum of {y_col})")
                else:
                    numeric_cols = plot_df.select_dtypes(include=[np.number]).columns
                    sums = plot_df[numeric_cols].sum()
                    sums_df = sums.reset_index()
                    sums_df.columns = ['Column', 'Total']
                    fig = px.pie(sums_df, names='Column', values='Total', hole=0.4, title="Donut: Total Sums of Numeric Columns")
            else:
                grouped = plot_df.groupby(x_col).size().reset_index(name='count')
                fig = px.pie(grouped, names=x_col, values='count', hole=0.4, title=f"Donut: {x_col} (Counts)")

        # --- DISTRIBUTION ---
        elif chart_type == "boxplot":
            fig = px.box(plot_df, x=x_col, y=y_col, color=hue, title=f"Boxplot: {x_col}")

        elif chart_type == "violinplot":
            fig = px.violin(plot_df, x=x_col, y=y_col, color=hue, box=True, points=False, title=f"Violin: {x_col}")

        elif chart_type == "histplot":
            fig = px.histogram(plot_df, x=x_col, color=hue, nbins=30, title=f"Histogram: {x_col}", barmode="overlay")

        elif chart_type == "ecdf_plot":
            fig = px.ecdf(plot_df, x=x_col, color=hue, title=f"ECDF: {x_col}")
            
        elif chart_type == "kdeplot":
            try:
                hist_data = [plot_df[x_col].dropna()]
                group_labels = [str(x_col)]
                fig = ff.create_distplot(hist_data, group_labels, show_hist=False, show_rug=False)
                fig.update_layout(title_text=f"KDE Plot: {x_col}")
            except:
                fig = px.histogram(plot_df, x=x_col, color=hue, title=f"Histogram (Fallback for KDE): {x_col}")

        # --- CORRELATION & MATRIX ---
        elif chart_type == "heatmap":
            corr = plot_df.select_dtypes(include=[np.number]).corr()
            fig = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', title="Correlation Heatmap")

        elif chart_type == "clustermap":
             # Plotly doesn't interpret 'clustermap' directly like seaborn, using imshow as closest proxy or dendrogram
             # Simple proxy: Just Correlation Matrix for now, as complex dendrograms need more setup
            corr = plot_df.select_dtypes(include=[np.number]).corr()
            fig = px.imshow(corr, text_auto=True, title="Correlation Matrix (Clustermap Proxy)")

        elif chart_type == "pairplot":
            num_cols = plot_df.select_dtypes(include=[np.number]).columns[:5] 
            fig = px.scatter_matrix(plot_df, dimensions=num_cols, color=hue, title="Pair Plot (Top 5 Numeric)")

        elif chart_type == "density_contour":
             fig = px.density_contour(plot_df, x=x_col, y=y_col, color=hue, title=f"Density Contour: {x_col} vs {y_col}")

        elif chart_type == "density_heatmap":
             fig = px.density_heatmap(plot_df, x=x_col, y=y_col, title=f"Density Heatmap: {x_col} vs {y_col}")

        # --- PART-TO-WHOLE / HIERARCHY ---
        elif chart_type == "treemap":
            # Requires at least one cat column for path. If X is cat, use it. IF hue is cat, nest it.
            path = [c for c in [x_col, hue] if c]
            if not path:
                 # Fallback if basically nothing valid selected
                 path = [plot_df.columns[0]]
            fig = px.treemap(plot_df, path=path, values=y_col if y_col else None, title=f"Treemap")

        elif chart_type == "sunburst":
            path = [c for c in [x_col, hue] if c]
            if not path:
                 path = [plot_df.columns[0]]
            fig = px.sunburst(plot_df, path=path, values=y_col if y_col else None, title=f"Sunburst")

        # --- 3D PLOTS ---
        elif chart_type == "scatter_3d":
            fig = px.scatter_3d(plot_df, x=x_col, y=y_col, z=z_col, color=hue, size=size_col, title="3D Scatter Plot")
            
        elif chart_type == "line_3d":
            fig = px.line_3d(plot_df, x=x_col, y=y_col, z=z_col, color=hue, title="3D Line Plot")

        # --- EVOLUTION / OTHER ---
        elif chart_type == "area_chart":
            fig = px.area(plot_df, x=x_col, y=y_col, color=hue, title=f"Area Chart: {x_col} vs {y_col}")
            
        elif chart_type == "funnel_chart":
            fig = px.funnel(plot_df, x=x_col, y=y_col, color=hue, title="Funnel Chart")
            
        elif chart_type == "radar_chart":
            # Radar chart usually needs aggregated data or single row. We'll attempt a simple line_polar
            fig = px.line_polar(plot_df, r=y_col, theta=x_col, line_close=True, color=hue, title="Radar Chart")

        elif chart_type == "bubble_chart":
            # Essentially scatter with size
            fig = px.scatter(plot_df, x=x_col, y=y_col, size=size_col if size_col else y_col, color=hue, title=f"Bubble Chart")

        if fig:
            fig.update_layout(template="plotly_white", font=dict(family="Inter"), height=600)
            return fig
        else:
            return None

    except Exception as e:
        # print(f"Plot Generation Error: {e}") # Debug
        return None
