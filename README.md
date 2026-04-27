# 📊 AutoEDA - AI-Powered Data Analysis Assistant

**AutoEDA** is a comprehensive tool for Data Analysis, designed to automate the boring parts of EDA (Exploratory Data Analysis) and provide intelligent insights using **Google Gemini AI**.

It allows users to upload datasets (CSV/Excel), automatically cleans the data, visualizes it with interactive charts, and generates AI-driven reports.

![Banner](https://img.shields.io/badge/Status-Production-green) ![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-red)

---

## 🚀 Features

### 1. **Auto-Cleaning & Data Quality**
- **Robust Imputation**: Fills missing numeric values with Median and categorical values with Mode.
- **Transparent Logging**: Shows a detailed log of every cleaning action performed.
- **Export**: Download the fully cleaned dataset as a CSV.

### 2. **Advanced EDA**
- **Numeric & Categorical Analysis**: Separate tabs for detailed descriptive stats and category counts.
- **Correlation Matrices**: View heatmaps to find relationships between variables.

### 3. **Interactive Visualization (Plotly)**
- **15+ Chart Types**: Scatter, Line, Bar, Box, Violin, Histogram, Heatmap, and more.
- **AI Recommendations**: **Gemini AI** analyzes your dataset columns and recommends the **Top 3 Best Plots** for you.
- **Interactive**: Zoom, Pan, and Hover over data points.
- **Normalization**: One-click toggle to normalize data (0-1) for better comparison.

### 4. **AI Insights & Reporting**
- **Visual Intelligence**: The AI "sees" your plot and explains trends, outliers, and clusters.
- **Report Generation**: Download a full **Word Document (DOCX)** containing the plot and the AI's detailed analysis.

---

## 🛠️ Technology Stack

- **Frontend**: Streamlit, Custom CSS (Inter Font, Premium UI)
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly Express (Interactive), Seaborn/Matplotlib
- **AI Core**: Google Gemini 1.5 Flash (via `google-generativeai`)
- **Utilities**: `python-docx` (Reporting), `openpyxl` (Excel support)

---

## ⚙️ Installation

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/Shubhangsimha/autoeda.git
    cd autoeda
    ```

2.  **Create a Virtual Environment**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up Environment Variables**
    Create a `.env` file in the root directory:
    ```env
    GEMINI_API_KEY=your_gemini_api_key_here
    ```

5.  **Run the Application**
    ```bash
    streamlit run app.py
    ```

---

## 🤝 Contribution
Contributions are welcome! Please open an issue or submit a pull request.

## 📄 License
This project is open-source and available under the simple **MIT License**.
