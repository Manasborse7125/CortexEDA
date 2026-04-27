import pandas as pd
import numpy as np
import warnings

def clean_data(df, strategy="Auto-Impute (Mean/Mode)"):
    """
    Cleans the dataframe by handling missing values and ensuring correct data types.
    Pure Python implementation:
    - Robust detection of "None", "none", "?", etc.
    - Infers Numeric and Datetime types safely.
    - Imputes or drops based on user strategy.
    """
    cleaned_df = df.copy()
    cleaning_log = []
    
    # 1. Standardize and Replace Null Markers
    # Expanded list to catch "None", "none" specifically causing issues
    NULL_MARKERS = [
        "?", "n/a", "N/A", "nan", "NaN", "null", "NULL", 
        "not available", "--", "-", "", ".", "None", "none", "NONE"
    ]
    
    # Strip whitespace from object columns
    for col in cleaned_df.select_dtypes(include=['object']):
        try:
            # Strip whitespace
            cleaned_df[col] = cleaned_df[col].astype(str).str.strip()
            
            # Replace markers with actual NaN
            # Using loop for safety to avoid partial string replacements if not careful
            # direct replace check is faster
            mask = cleaned_df[col].isin(NULL_MARKERS)
            count = mask.sum()
            if count > 0:
                cleaned_df[col] = cleaned_df[col].replace(NULL_MARKERS, np.nan)
                cleaning_log.append(f"   - [{col}] Replaced {count} non-standard null placeholders (e.g. 'None', '?') with NaN")
        except Exception:
            pass

    # 2. Type Inference: Numeric
    # Fix "Numbers stored as Text"
    for col in cleaned_df.select_dtypes(include=['object']).columns:
        try:
            # Attempt conversion to numeric
            numeric_col = pd.to_numeric(cleaned_df[col], errors='coerce')
            
            # Heuristic: If conversion succeeds for > 80% of non-null values, likely numeric
            # AND the original column wasn't already mostly empty
            original_non_null = cleaned_df[col].notna().sum()
            new_non_null = numeric_col.notna().sum()
            
            if original_non_null > 0 and (new_non_null / original_non_null) > 0.8:
                # Semantic Check: Don't convert if name implies it's an ID/Code
                lower_col = col.lower()
                is_id = any(x in lower_col for x in ['id', 'code', 'zip', 'postal', 'phone'])
                
                if is_id:
                     cleaning_log.append(f"   - [{col}] Kept as Text/Categorical (detected ID/Code pattern in name)")
                else:
                    cleaned_df[col] = numeric_col
                    cleaning_log.append(f"   - [{col}] Converted to Numeric (validity > 80%)")
            else:
                 pass # Too much data loss, keep as Object
        except:
            pass
            
    # 3. Type Inference: Datetime
    # Only try on remaining object columns
    for col in cleaned_df.select_dtypes(include=['object']).columns:
        try:
            # Attempt conversion to datetime
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning) # Ignore fallback warning
                date_col = pd.to_datetime(cleaned_df[col], errors='coerce')
            
            # Heuristic: Valid dates check
            original_non_null = cleaned_df[col].notna().sum()
            new_non_null = date_col.notna().sum()
            
            if original_non_null > 0 and (new_non_null / original_non_null) > 0.4:
                 # > 40% success rate for dates is usually a good indicator (formats can be messy)
                cleaned_df[col] = date_col
                cleaning_log.append(f"   - [{col}] Converted to Datetime")
        except:
            pass
            
    # 4. Handle Duplicates
    initial_rows = cleaned_df.shape[0]
    cleaned_df = cleaned_df.drop_duplicates()
    dupes_dropped = initial_rows - cleaned_df.shape[0]
    if dupes_dropped > 0:
        cleaning_log.append(f"Removed {dupes_dropped} duplicate rows.")

    # 5. Drop Empty Rows/Cols
    cleaned_df = cleaned_df.dropna(axis=0, how='all')
    cleaned_df = cleaned_df.dropna(axis=1, how='all')

    # 6. Imputation Strategy
    if strategy == "Drop Rows":
        initial_count = cleaned_df.shape[0]
        cleaned_df = cleaned_df.dropna()
        dropped = initial_count - cleaned_df.shape[0]
        if dropped > 0:
             cleaning_log.append(f"Dropped {dropped} rows containing missing values.")
             
    elif strategy == "Auto-Impute (Mean/Mode)":
        # Numeric Imputation
        for col in cleaned_df.select_dtypes(include=[np.number]).columns:
            missing_count = cleaned_df[col].isnull().sum()
            if missing_count > 0:
                val = cleaned_df[col].median() # Default to Median for robustness
                cleaned_df[col] = cleaned_df[col].fillna(val)
                cleaning_log.append(f"   - [{col}] Imputed {missing_count} missing values with Median ({val:.2f})")
        
        # Datetime Imputation (Forward Fill / Back Fill or drop? Usually Fill is safer for time series, but aggressive for random data)
        # Using Method 'ffill' then 'bfill' implies continuity. Random imputation: Mode?
        # Let's use Mode for dates or simple FFill
        for col in cleaned_df.select_dtypes(include=['datetime']).columns:
            missing_count = cleaned_df[col].isnull().sum()
            if missing_count > 0:
                val = cleaned_df[col].mode()
                if not val.empty:
                    cleaned_df[col] = cleaned_df[col].fillna(val[0])
                    cleaning_log.append(f"   - [{col}] Imputed {missing_count} missing dates with Mode")

        # Categorical Imputation
        for col in cleaned_df.select_dtypes(include=['object', 'category']).columns:
            missing_count = cleaned_df[col].isnull().sum()
            if missing_count > 0:
                if cleaned_df[col].isnull().all():
                    cleaned_df[col] = cleaned_df[col].fillna("Unknown")
                    cleaning_log.append(f"   - [{col}] Filled with 'Unknown' (All Empty)")
                else:
                    try:
                        val = cleaned_df[col].mode()[0]
                        cleaned_df[col] = cleaned_df[col].fillna(val)
                        cleaning_log.append(f"   - [{col}] Imputed {missing_count} missing values with Mode ('{val}')")
                    except:
                        cleaned_df[col] = cleaned_df[col].fillna("Unknown")
                        cleaning_log.append(f"   - [{col}] Filled with 'Unknown' (Mode failed)")

    elif strategy == "Keep as NaN/Unknown":
         cleaning_log.append("Skipped imputation (User selected 'Keep as NaN/Unknown').")

    # Final step: Reset index to ensure it's sequential after dropping rows
    cleaned_df = cleaned_df.reset_index(drop=True)
    
    return cleaned_df, cleaning_log