import os
import pandas as pd
import numpy as np
import json
import asyncio
import warnings
import signal
import sys
import subprocess
from fastmcp import FastMCP

# Initialize FastMCP - starts instantly because we lazy-load SDV inside tools
mcp = FastMCP("SDV_Production_Engine")

# Suppress common SDV/Metadata warnings for cleaner output
warnings.filterwarnings('ignore')

# --- Lazy Load Helper ---
def _load_sdv():
    """
    Import SDV only when needed to prevent MCP initialization timeouts.
    Uses a highly defensive strategy for multi-table synthesizers to handle version conflicts.
    """
    from sdv.metadata import SingleTableMetadata, MultiTableMetadata
    from sdv.single_table import (
        GaussianCopulaSynthesizer,
        CTGANSynthesizer,
        TVAESynthesizer,
        CopulaGANSynthesizer
    )
    from sdv.evaluation.single_table import evaluate_quality
    
    # Defensive Multi-Table Import (Handles naming changes between SDV versions)
    MultiSynthesizer = None
    try:
        from sdv.multi_table import HMASynthesizer
        MultiSynthesizer = HMASynthesizer
    except ImportError:
        try:
            from sdv.multi_table import HMAASynthesizer
            MultiSynthesizer = HMAASynthesizer
        except ImportError:
            MultiSynthesizer = None
            
    return (
        SingleTableMetadata, 
        MultiTableMetadata, 
        GaussianCopulaSynthesizer, 
        CTGANSynthesizer, 
        TVAESynthesizer, 
        CopulaGANSynthesizer, 
        MultiSynthesizer, 
        evaluate_quality
    )

def _get_synthesizer(metadata, synthesizer_type: str, epochs: int, 
                     GaussianCopulaSynthesizer, CTGANSynthesizer, 
                     TVAESynthesizer, CopulaGANSynthesizer):
    """Helper to instantiate the requested synthesizer with relevant hyperparameters."""
    name = synthesizer_type.lower()
    if name == "ctgan":
        return CTGANSynthesizer(metadata, epochs=epochs, verbose=False)
    elif name == "tvae":
        return TVAESynthesizer(metadata, epochs=epochs)
    elif name == "copulagan":
        return CopulaGANSynthesizer(metadata, epochs=epochs, verbose=False)
    else:
        return GaussianCopulaSynthesizer(metadata)

def _normalize_foreign_keys(metadata, data):
    """
    Ensures primary key and foreign key columns share the same dtype across tables.
    Handles leading-zero mismatches (e.g., '010001' vs 10001) by casting both sides
    to a consistent string representation.
    """
    if not hasattr(metadata, 'relationships') or not metadata.relationships:
        return data

    for rel in metadata.relationships:
        parent_table = rel.get('parent_table_name', '')
        child_table = rel.get('child_table_name', '')
        parent_key = rel.get('parent_primary_key', '')
        child_key = rel.get('child_foreign_key', '')

        if parent_table not in data or child_table not in data:
            continue
        if parent_key not in data[parent_table].columns or child_key not in data[child_table].columns:
            continue

        parent_col = data[parent_table][parent_key]
        child_col = data[child_table][child_key]

        # Detect type mismatch
        parent_is_numeric = pd.api.types.is_numeric_dtype(parent_col)
        child_is_numeric = pd.api.types.is_numeric_dtype(child_col)

        if parent_is_numeric != child_is_numeric:
            # Cast both to string, strip leading zeros, then compare
            print(f"  ⚠️ Type mismatch on '{child_key}': "
                  f"{parent_table}({parent_col.dtype}) vs {child_table}({child_col.dtype}). Normalizing...")

            # Normalize: convert to string, strip whitespace and leading zeros
            data[parent_table][parent_key] = (
                parent_col.astype(str).str.strip().str.lstrip('0').replace('', '0')
            )
            data[child_table][child_key] = (
                child_col.astype(str).str.strip().str.lstrip('0').replace('', '0')
            )
            print(f"  ✓ Normalized '{child_key}' to stripped strings in both tables.")
        elif not parent_is_numeric:
            # Both are strings but may have leading-zero inconsistency
            parent_has_leading = parent_col.astype(str).str.match(r'^0\d+').any()
            child_has_leading = child_col.astype(str).str.match(r'^0\d+').any()

            if parent_has_leading != child_has_leading:
                print(f"  ⚠️ Leading-zero mismatch on '{child_key}' between "
                      f"{parent_table} and {child_table}. Normalizing...")
                data[parent_table][parent_key] = (
                    parent_col.astype(str).str.strip().str.lstrip('0').replace('', '0')
                )
                data[child_table][child_key] = (
                    child_col.astype(str).str.strip().str.lstrip('0').replace('', '0')
                )
                print(f"  ✓ Normalized '{child_key}' (stripped leading zeros).")

    return data


# --- Tool: Single Table TSTR ---
@mcp.tool()
async def synthesize_single_table_tstr(
    csv_path: str, 
    target_col: str, 
    task_type: str = "regression",
    synthesizer_type: str = "gaussian",
    epochs: int = 50, 
    max_training_rows: int = 3000,
    output_path: str = None,
    log_transform_cols: list = None,
    categorical_threshold: int = 50,
    numeric_id_threshold: float = 0.5,
    test_size: float = 0.2,
    random_state: int = 42
) -> dict:
    """
    Performs Feature Engineering, Synthesis, and TSTR (Train on Synthetic, Test on Real)
    evaluation using industry-standard Linear or Logistic models.
    
    Args:
        csv_path: Path to the dataset.
        target_col: Column to predict.
        task_type: 'regression' or 'classification'.
        synthesizer_type: Synthesizer to use ('gaussian', 'ctgan', etc.).
        epochs: Number of epochs for deep learning synthesizers.
        max_training_rows: Downsampling limit to keep execution fast.
        output_path: Optional path to save synthetic data.
        log_transform_cols: Optional list of numeric columns to apply a log(1+x) transform to.
        categorical_threshold: Max unique values before a text column is dropped as high-cardinality.
        numeric_id_threshold: Max ratio of unique values before a numeric column is dropped as an ID.
        test_size: Ratio of data to hold out for testing (e.g., 0.2 = 20%).
        random_state: Seed for reproducible shuffling and model training.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.metrics import r2_score, accuracy_score
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    
    # Load SDV components
    (SingleTableMetadata, _, GCS, CTG, TVE, CPG, _, _) = _load_sdv()

    if not os.path.exists(csv_path):
        return {"error": f"File not found: {csv_path}"}
        
    # Read and clean data asynchronously
    df = await asyncio.to_thread(pd.read_csv, csv_path)
    df = df.dropna()

    if target_col not in df.columns:
        return {"error": f"Target column '{target_col}' not found in the dataset."}
    
    # --- Adjusted Cardinality Filter ---
    cols_to_drop = []
    for c in df.columns:
        if c == target_col: continue
        # Drop high-cardinality categorical columns (e.g., unique IDs, free text)
        if df[c].dtype == 'object' and df[c].nunique() > categorical_threshold:
            cols_to_drop.append(c)
        # Drop numeric columns that are likely IDs
        elif df[c].nunique() > len(df) * numeric_id_threshold:
            cols_to_drop.append(c)
            
    df = df.drop(columns=cols_to_drop)
    
    # 1. Downsampling for Performance
    is_deep_learning = synthesizer_type.lower() in ['ctgan', 'tvae', 'copulagan']
    train_limit = min(len(df), max_training_rows if is_deep_learning else max(5000, max_training_rows))
    df_train_pool = df.sample(n=train_limit, random_state=random_state)
    
    # --- Dynamic Feature Engineering: Target Leakage Prevention ---
    if log_transform_cols:
        for col in log_transform_cols:
            # Check if column exists AND ensure we aren't log-transforming the TARGET to use as a feature
            if col in df_train_pool.columns and col != target_col and task_type == "regression":
                df_train_pool[f'log_{col.lower().replace(" ", "_")}'] = np.log1p(df_train_pool[col].clip(lower=0))
    
    features = [c for c in df_train_pool.columns if c != target_col]
    real_train_raw, real_test_raw = train_test_split(df_train_pool, test_size=test_size, random_state=random_state)

    # 2. Synthesis
    metadata = await asyncio.to_thread(SingleTableMetadata.detect_from_dataframe, real_train_raw, table_name='train_table')
    synth = _get_synthesizer(metadata, synthesizer_type, epochs, GCS, CTG, TVE, CPG)
    
    print(f"Starting fit for {synthesizer_type} (Epochs: {epochs})...")
    await asyncio.to_thread(synth.fit, real_train_raw)
    synthetic_train_raw = await asyncio.to_thread(synth.sample, num_rows=len(real_train_raw))

    # Save to file if requested
    if output_path:
        if os.path.isdir(output_path):
            output_path = os.path.join(output_path, "synthetic_data.csv")
        parent_dir = os.path.dirname(output_path)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir)
        await asyncio.to_thread(synthetic_train_raw.to_csv, output_path, index=False)

    # 3. TSTR Preprocessing (Aligning categorical features)
    combined_data = pd.concat([real_train_raw, real_test_raw, synthetic_train_raw], axis=0)
    cat_cols = combined_data[features].select_dtypes(include=['object']).columns
    X_encoded = pd.get_dummies(combined_data[features], columns=cat_cols, drop_first=True)
    
    # Split back
    X_real_train = X_encoded.iloc[:len(real_train_raw)]
    X_real_test = X_encoded.iloc[len(real_train_raw):len(real_train_raw)+len(real_test_raw)]
    X_synth_train = X_encoded.iloc[-len(synthetic_train_raw):]
    
    y_real_train = real_train_raw[target_col]
    y_real_test = real_test_raw[target_col]
    y_synth_train = synthetic_train_raw[target_col]

    # 4. Model Evaluation (With Robust Scaling)
    if task_type == "classification":
        le = LabelEncoder()
        y_real_train = le.fit_transform(y_real_train.astype(str))
        y_real_test = le.transform(y_real_test.astype(str))
        y_synth_train = le.transform(y_synth_train.astype(str))
        
        # Scale Data for Logistic Regression
        scaler_real = StandardScaler()
        X_real_train_s = scaler_real.fit_transform(X_real_train)
        X_real_test_s = scaler_real.transform(X_real_test)
        
        scaler_synth = StandardScaler()
        X_synth_train_s = scaler_synth.fit_transform(X_synth_train)
        X_real_test_synth_s = scaler_synth.transform(X_real_test)
        
        model_real = LogisticRegression(max_iter=500, random_state=random_state).fit(X_real_train_s, y_real_train)
        model_synth = LogisticRegression(max_iter=500, random_state=random_state).fit(X_synth_train_s, y_synth_train)
        
        score_real = accuracy_score(y_real_test, model_real.predict(X_real_test_s))
        score_synth = accuracy_score(y_real_test, model_synth.predict(X_real_test_synth_s))
        metric_name = "Accuracy"
    else:
        # Scale Data for Ridge Regression
        scaler_real = StandardScaler()
        X_real_train_s = scaler_real.fit_transform(X_real_train)
        X_real_test_s = scaler_real.transform(X_real_test)
        
        scaler_synth = StandardScaler()
        X_synth_train_s = scaler_synth.fit_transform(X_synth_train)
        X_real_test_synth_s = scaler_synth.transform(X_real_test)

        model_real = Ridge(random_state=random_state).fit(X_real_train_s, y_real_train)
        model_synth = Ridge(random_state=random_state).fit(X_synth_train_s, y_synth_train)
        
        score_real = r2_score(y_real_test, model_real.predict(X_real_test_s))
        score_synth = r2_score(y_real_test, model_synth.predict(X_real_test_synth_s))
        metric_name = "R-Squared"
        
    # Generate helpful diagnostic note
    note = "Standard"
    if score_synth < 0:
        if synthesizer_type.lower() == 'gaussian':
            note = "Negative R-Squared with Gaussian usually means the data still has noisy features, or the synthesizer failed to capture non-linear relationships. Try CTGAN."
        else:
            note = "Negative R-Squared indicates the GAN output is mostly noise. Increase 'epochs' (e.g., 300+) or use 'gaussian' for small datasets."

    return {
        "task": task_type,
        "synthesizer": synthesizer_type,
        "epochs": epochs if is_deep_learning else "N/A",
        "metric": metric_name,
        f"real_{metric_name.lower().replace('-', '_')}": round(score_real, 4),
        f"synthetic_{metric_name.lower().replace('-', '_')}": round(score_synth, 4),
        "utility_retention": f"{round((score_synth/score_real)*100, 2) if score_real > 0 else 0}%",
        "diagnostic_note": note,
        "saved_to": output_path
    }

# --- Tool: Multi-Table Generation ---
@mcp.tool()
async def synthesize_relational_data(
    data_dir: str, 
    metadata_json_path: str,
    output_dir: str = None,
    fast_test_rows: int = None,
    skip_missing_tables: bool = True,
    clean_unnamed_columns: bool = True,
    scale: int = 1
) -> dict:
    """
    Handles Multi-Table synthesis preserving Foreign Key integrity.
    Now includes data validation and path cleaning for Windows compatibility.
    """
    (_, _, _, _, _, _, MultiSynthesizer, _) = _load_sdv()
    
    if MultiSynthesizer is None:
        return {"error": "Multi-table synthesizers could not be loaded."}
    
    # Clean and normalize paths
    data_dir = os.path.normpath(data_dir.strip())
    metadata_json_path = os.path.normpath(metadata_json_path.strip())
    if output_dir:
        output_dir = os.path.normpath(output_dir.strip())
    
    if not os.path.exists(data_dir):
        return {"error": f"Directory not found: {data_dir}"}
    
    # Load CSV data with enhanced error handling
    data = {}
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not csv_files:
        return {"error": f"No CSV files found in directory: {data_dir}"}
    
    print(f"Found CSV files: {csv_files}")
    
    for f in csv_files:
        table_name = f.split('.')[0]
        file_path = os.path.join(data_dir, f)
        
        try:
            df = pd.read_csv(file_path)
            
            # Clean unnamed columns if requested
            if clean_unnamed_columns:
                cols_to_drop = []
                for col in df.columns:
                    if (col.startswith('Unnamed:') or 
                        col == '_' or 
                        col.startswith('index') or
                        col == '' or
                        col.lower() == 'nan'):
                        cols_to_drop.append(col)
                
                if cols_to_drop:
                    print(f"Removing problematic columns from {table_name}: {cols_to_drop}")
                    df = df.drop(columns=cols_to_drop)
            
            # Remove completely empty rows
            df = df.dropna(how='all')
            
            if len(df) == 0:
                print(f"Warning: {table_name} is empty after cleaning")
                continue
                
            data[table_name] = df
            print(f"Loaded {table_name}: {len(df)} rows, {len(df.columns)} columns")
            
        except Exception as e:
            print(f"Error loading {f}: {e}")
            continue
    
    if not data:
        return {"error": "No valid CSV files could be loaded"}
    
    # Load and validate metadata
    try:
        from sdv.metadata import MultiTableMetadata
        metadata = MultiTableMetadata.load_from_json(metadata_json_path)
    except Exception as e:
        return {"error": f"Failed to load metadata from {metadata_json_path}: {e}"}
    
    # Check for table name mismatches
    expected_tables = set(metadata.tables.keys())
    available_tables = set(data.keys())
    
    missing_tables = expected_tables - available_tables
    extra_tables = available_tables - expected_tables
    
    print(f"Expected tables: {expected_tables}")
    print(f"Available tables: {available_tables}")
    
    if missing_tables:
        print(f"Missing tables: {missing_tables}")
        if skip_missing_tables:
            print("Removing missing tables from metadata...")
            # Create new metadata with only available tables
            new_metadata = MultiTableMetadata()
            
            # Add only existing tables
            for table_name in available_tables:
                if table_name in metadata.tables:
                    # Get the table metadata and detect from actual data
                    new_metadata.detect_table_from_dataframe(data[table_name], table_name=table_name)
            
            # Add relationships that involve only existing tables
            if hasattr(metadata, 'relationships') and metadata.relationships:
                for rel in metadata.relationships:
                    parent_table = rel.get('parent_table_name', '')
                    child_table = rel.get('child_table_name', '')
                    if parent_table in available_tables and child_table in available_tables:
                        try:
                            new_metadata.add_relationship(
                                parent_table_name=parent_table,
                                child_table_name=child_table,
                                parent_primary_key=rel.get('parent_primary_key', 'Id'),
                                child_foreign_key=rel.get('child_foreign_key', f"{parent_table}Id")
                            )
                            print(f"Added relationship: {parent_table} -> {child_table}")
                        except Exception as e:
                            print(f"Failed to add relationship {parent_table} -> {child_table}: {e}")
            
            metadata = new_metadata
        else:
            return {"error": f"Missing required tables: {missing_tables}. Set skip_missing_tables=True to continue without them."}
    
    if extra_tables:
        print(f"Extra tables found (will be ignored): {extra_tables}")
        # Remove extra tables from data
        for table in extra_tables:
            del data[table]

    # Apply row limits if specified
    if fast_test_rows is not None and fast_test_rows > 0:
        root_tables = set(metadata.tables.keys())
        if hasattr(metadata, 'relationships') and metadata.relationships:
            for rel in metadata.relationships:
                root_tables.discard(rel.get('child_table_name', ''))
        
        for root in root_tables:
            if root in data and len(data[root]) > fast_test_rows:
                print(f"Downsampling root table '{root}' to {fast_test_rows} rows...")
                data[root] = data[root].sample(n=fast_test_rows, random_state=42)

    # Normalize foreign key types BEFORE cleaning unknown references
    print("Normalizing foreign key data types across tables...")
    data = _normalize_foreign_keys(metadata, data)

    # Clean unknown foreign key references
    try:
        from sdv.utils import drop_unknown_references
        print("Cleaning orphaned child records to ensure referential integrity...")
        data = drop_unknown_references(metadata=metadata, data=data)
    except ImportError:
        print("Warning: sdv.utils.drop_unknown_references not found in this SDV version.")
    except Exception as e:
        print(f"Warning: Could not drop unknown references: {e}")
    
    # Fit synthesizer and generate data
    try:
        print("Fitting multi-table synthesizer...")
        synth = MultiSynthesizer(metadata)
        await asyncio.to_thread(synth.fit, data)
        synthetic_data = await asyncio.to_thread(synth.sample, scale=scale)
    except Exception as e:
        return {"error": f"Synthesis failed: {e}"}
    
    # Save results with proper path handling
    if output_dir:
        try:
            # Ensure output directory exists
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
                print(f"Created output directory: {output_dir}")
            
            # Save each table
            for table_name, table_df in synthetic_data.items():
                output_file = os.path.join(output_dir, f"synthetic_{table_name}.csv")
                table_df.to_csv(output_file, index=False)
                print(f"Saved {table_name} to {output_file}")
                
        except Exception as e:
            return {"error": f"Failed to save output files: {e}"}
    
    return {
        "status": "Success",
        "tables_processed": list(data.keys()),
        "tables_generated": {table: len(df) for table, df in synthetic_data.items()},
        "missing_tables_skipped": list(missing_tables) if skip_missing_tables else [],
        "saved_to_directory": output_dir
    }

# --- Tool: Evaluate Saved Model TSTR ---
@mcp.tool()
async def evaluate_saved_model_tstr(
    model_path: str,
    csv_path: str,
    target_col: str,
    task_type: str = "regression",
    categorical_threshold: int = 50,
    numeric_id_threshold: float = 0.5,
    test_size: float = 0.2,
    random_state: int = 42
) -> dict:
    """
    Loads a pre-trained single-table model (.pkl), generates synthetic data instantly,
    and runs a TSTR (Train on Synthetic, Test on Real) evaluation against the real data.
    
    Args:
        model_path: Path to the saved .pkl model.
        csv_path: Path to the original real dataset.
        target_col: Column to predict.
        task_type: 'regression' or 'classification'.
        categorical_threshold: Max unique values before a text column is dropped.
        numeric_id_threshold: Max ratio of unique values before a numeric column is dropped.
        test_size: Ratio of data to hold out for testing.
        random_state: Seed for reproducible splitting.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.metrics import r2_score, accuracy_score
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    
    # Load SDV components
    (_, _, GCS, CTG, TVE, _, _, _) = _load_sdv()

    if not os.path.exists(model_path):
        return {"error": f"Model file not found: {model_path}"}
    if not os.path.exists(csv_path):
        return {"error": f"CSV file not found: {csv_path}"}

    # 1. Load the model via multiple fallback attempts (CTGAN, TVAE, GaussianCopula)
    print(f"Loading pre-trained model from {model_path}...")
    synth = None
    for SynthClass in [CTG, TVE, GCS]:
        try:
            synth = await asyncio.to_thread(SynthClass.load, model_path)
            if synth:
                break
        except:
            continue
            
    if not synth:
        return {"error": "Failed to load model. Ensure it is a valid single-table SDV .pkl file."}

    # 2. Load and prepare real data
    df = await asyncio.to_thread(pd.read_csv, csv_path)
    df = df.dropna()

    if target_col not in df.columns:
        return {"error": f"Target column '{target_col}' not found in the dataset."}
        
    cols_to_drop = []
    for c in df.columns:
        if c == target_col: continue
        if df[c].dtype == 'object' and df[c].nunique() > categorical_threshold:
            cols_to_drop.append(c)
        elif df[c].nunique() > len(df) * numeric_id_threshold:
            cols_to_drop.append(c)
            
    df = df.drop(columns=cols_to_drop)
    features = [c for c in df.columns if c != target_col]
    
    # Split real data
    real_train_raw, real_test_raw = train_test_split(df, test_size=test_size, random_state=random_state)
    
    # 3. Generate synthetic data instantly
    print(f"Model loaded. Instantly generating {len(real_train_raw)} synthetic rows...")
    synthetic_train_raw = await asyncio.to_thread(synth.sample, num_rows=len(real_train_raw))
    
    # Ensure target column exists
    if target_col not in synthetic_train_raw.columns:
        return {"error": f"Target column '{target_col}' is missing from the generated synthetic data!"}
        
    # Find common columns between the filtered real data and the synthetic data
    common_cols = [c for c in df.columns if c in synthetic_train_raw.columns]
    
    # Align all datasets to only use the overlapping columns to prevent mismatch errors
    synthetic_train_raw = synthetic_train_raw[common_cols]
    
    # --- NEW FIX: Drop any rows with NaNs generated by the synthesizer ---
    synthetic_train_raw = synthetic_train_raw.dropna()
    if len(synthetic_train_raw) == 0:
        return {"error": "The synthesizer generated only NaN values. Evaluation failed."}
    
    real_train_raw = real_train_raw[common_cols]
    real_test_raw = real_test_raw[common_cols]
    
    # Update features list to only include common columns
    features = [c for c in common_cols if c != target_col]
    
    # 4. TSTR Preprocessing
    combined_data = pd.concat([real_train_raw, real_test_raw, synthetic_train_raw], axis=0)
    cat_cols = combined_data[features].select_dtypes(include=['object']).columns
    X_encoded = pd.get_dummies(combined_data[features], columns=cat_cols, drop_first=True)
    
    # Split back
    X_real_train = X_encoded.iloc[:len(real_train_raw)]
    X_real_test = X_encoded.iloc[len(real_train_raw):len(real_train_raw)+len(real_test_raw)]
    X_synth_train = X_encoded.iloc[-len(synthetic_train_raw):]
    
    y_real_train = real_train_raw[target_col]
    y_real_test = real_test_raw[target_col]
    y_synth_train = synthetic_train_raw[target_col]
    
    # 5. Model Evaluation
    print("Evaluating models...")
    if task_type == "classification":
        le = LabelEncoder()
        y_real_train = le.fit_transform(y_real_train.astype(str))
        y_real_test = le.transform(y_real_test.astype(str))
        y_synth_train = le.transform(y_synth_train.astype(str))
        
        scaler_real = StandardScaler()
        X_real_train_s = scaler_real.fit_transform(X_real_train)
        X_real_test_s = scaler_real.transform(X_real_test)
        
        scaler_synth = StandardScaler()
        X_synth_train_s = scaler_synth.fit_transform(X_synth_train)
        X_real_test_synth_s = scaler_synth.transform(X_real_test)
        
        model_real = LogisticRegression(max_iter=500, random_state=random_state).fit(X_real_train_s, y_real_train)
        model_synth = LogisticRegression(max_iter=500, random_state=random_state).fit(X_synth_train_s, y_synth_train)
        
        score_real = accuracy_score(y_real_test, model_real.predict(X_real_test_s))
        score_synth = accuracy_score(y_real_test, model_synth.predict(X_real_test_synth_s))
        metric_name = "Accuracy"
    else:
        scaler_real = StandardScaler()
        X_real_train_s = scaler_real.fit_transform(X_real_train)
        X_real_test_s = scaler_real.transform(X_real_test)
        
        scaler_synth = StandardScaler()
        X_synth_train_s = scaler_synth.fit_transform(X_synth_train)
        X_real_test_synth_s = scaler_synth.transform(X_real_test)

        model_real = Ridge(random_state=random_state).fit(X_real_train_s, y_real_train)
        model_synth = Ridge(random_state=random_state).fit(X_synth_train_s, y_synth_train)
        
        score_real = r2_score(y_real_test, model_real.predict(X_real_test_s))
        score_synth = r2_score(y_real_test, model_synth.predict(X_real_test_synth_s))
        metric_name = "R-Squared"

    return {
        "status": "Success",
        "task": task_type,
        "model_file": os.path.basename(model_path),
        "metric": metric_name,
        f"real_{metric_name.lower().replace('-', '_')}": round(score_real, 4),
        f"synthetic_{metric_name.lower().replace('-', '_')}": round(score_synth, 4),
        "utility_retention": f"{round((score_synth/score_real)*100, 2) if score_real > 0 else 0}%"
    }

# --- Tool: Generate from Saved Model (Multi-Table) ---
@mcp.tool()
async def generate_from_saved_model(
    model_path: str = "cms_production_model.pkl",
    scale: float = 1.0,
    output_dir: str = "./instant_synthetic_cms"
) -> dict:
    """
    Instantly generates synthetic multi-table data using a pre-trained model (.pkl).
    
    Args:
        model_path: Path to the saved .pkl model file.
        scale: Multiplier for data volume (e.g., 1.0 = 100% of original size, 0.5 = 50%).
        output_dir: Directory to save the instantly generated CSVs.
    """
    import os
    import asyncio
    
    # We load the specific synthesizer directly here
    try:
        from sdv.multi_table import HMASynthesizer
    except ImportError:
        try:
            from sdv.multi_table import HMAASynthesizer as HMASynthesizer
        except ImportError:
            return {"error": "Could not load HMASynthesizer from SDV."}

    if not os.path.exists(model_path):
        return {"error": f"Model file not found: {model_path}"}

    print(f"Loading pre-trained model from {model_path}...")
    
    # Load the trained model from disk
    try:
        synth = HMASynthesizer.load(model_path)
    except Exception as e:
        return {"error": f"Failed to load model: {e}"}
        
    print(f"Model loaded! Generating data at {scale}x scale...")
    
    # Sample the data (this is very fast)
    synthetic_data = await asyncio.to_thread(synth.sample, scale=scale)
    
    # Save the output CSVs
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for table_name, table_df in synthetic_data.items():
        save_path = os.path.join(output_dir, f"synthetic_{table_name}.csv")
        table_df.to_csv(save_path, index=False)
        print(f"Saved {table_name} to {save_path}")
    
    return {
        "status": "Success",
        "message": f"Instantly generated relational data based on {model_path}",
        "tables_generated": {table: len(df) for table, df in synthetic_data.items()},
        "saved_to_directory": output_dir
    }

# --- Tool: Async Background Training ---
@mcp.tool()
async def trigger_async_model_training(
    data_dir: str, 
    metadata_json_path: str,
    output_model_name: str = "cms_production_model"
) -> dict:
    """
    Triggers a massive multi-table deep learning training job in the background.
    This is a fire-and-forget tool. It will disconnect immediately while training continues.
    
    Args:
        data_dir: Directory containing the CSV files.
        metadata_json_path: Path to the SDV metadata JSON file.
        output_model_name: The name for the saved model file (e.g., 'cms_model').
    """
    if not os.path.exists(data_dir):
        return {"error": f"Directory not found: {data_dir}"}
    if not os.path.exists(metadata_json_path):
        return {"error": f"Metadata file not found: {metadata_json_path}"}

    # Locate the background script
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_background.py")
    
    if not os.path.exists(script_path):
        return {"error": f"Could not find {script_path}. Ensure it is saved in the same folder as the server."}

    # Launch the script as a completely detached background process
    log_file = f"{output_model_name}_training_log.txt"
    
    try:
        # Popen spawns the process and immediately moves on without waiting
        subprocess.Popen(
            [sys.executable, script_path, data_dir, metadata_json_path, output_model_name],
            stdout=subprocess.DEVNULL, # Detach standard output
            stderr=subprocess.DEVNULL, # Detach standard error
            start_new_session=True     # Ensure it survives if the parent server restarts (Unix/Mac)
        )
    except Exception as e:
        return {"error": f"Failed to start background process: {e}"}
        
    return {
        "status": "Background Training Successfully Started",
        "action_required": "You may now close this chat or ask other questions. The model is training independently.",
        "how_to_monitor": f"Open the file '{log_file}' in your editor to watch the live progress.",
        "next_steps": f"Once the log says 'Finished', you can use the saved '{output_model_name}.pkl' to generate instant data."
    }

# --- Tool: Async Background Single-Table Training ---
@mcp.tool()
async def trigger_async_single_model_training(
    csv_path: str, 
    synthesizer_type: str = "ctgan",
    epochs: int = 300,
    output_model_name: str = "ev_production_model"
) -> dict:
    """
    Triggers a long-running deep learning training job for a SINGLE table in the background.
    
    Args:
        csv_path: Path to the target CSV file.
        synthesizer_type: 'ctgan', 'tvae', or 'gaussian'.
        epochs: Number of epochs for deep learning (recommended 300+ for CTGAN).
        output_model_name: Name for the saved model file (e.g., 'ev_model').
    """
    import os
    import sys
    import subprocess
    
    if not os.path.exists(csv_path):
        return {"error": f"File not found: {csv_path}"}

    # Locate the single-table background script
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_single_background.py")
    
    if not os.path.exists(script_path):
        return {"error": f"Could not find {script_path}. Ensure it is saved in the same folder as the server."}

    log_file = f"{output_model_name}_training_log.txt"
    
    try:
        subprocess.Popen(
            [sys.executable, script_path, csv_path, synthesizer_type, str(epochs), output_model_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True
        )
    except Exception as e:
        return {"error": f"Failed to start background process: {e}"}
        
    return {
        "status": "Single-Table Background Training Started",
        "action_required": "You may now close this chat. The deep learning model is training.",
        "how_to_monitor": f"Open '{log_file}' to watch the live progress.",
        "next_steps": f"When done, the model will be saved as '{output_model_name}.pkl'."
    }

# --- Tool: Clean  CSV Data ---
@mcp.tool()
async def clean_csv_data(
    input_dir: str,
    output_dir: str = "./cleaned_data"
) -> dict:
    """
    Clean  CSV exports for SDV compatibility.
    Removes problematic columns and normalizes data.
    
    Args:
        input_dir: Directory containing raw CSV files
        output_dir: Directory to save cleaned CSV files
    """
    
    # Clean and normalize paths
    input_dir = os.path.normpath(input_dir.strip())
    output_dir = os.path.normpath(output_dir.strip())
    
    if not os.path.exists(input_dir):
        return {"error": f"Input directory not found: {input_dir}"}
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Find CSV files
    csv_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]
    
    if not csv_files:
        return {"error": f"No CSV files found in {input_dir}"}
    
    cleaned_files = []
    processing_summary = {}
    
    print(f"Found {len(csv_files)} CSV files to clean: {csv_files}")
    
    for csv_file in csv_files:
        file_path = os.path.join(input_dir, csv_file)
        table_name = os.path.basename(csv_file).replace('.csv', '')
        
        try:
            # Read CSV
            df = await asyncio.to_thread(pd.read_csv, file_path)
            original_rows = len(df)
            original_cols = len(df.columns)
            
            # Remove Salesforce-specific problematic columns
            cols_to_remove = []
            for col in df.columns:
                if (col.startswith('Unnamed:') or 
                    col == '_' or 
                    col == '' or
                    col.endswith('__r.Name') or  # Lookup field names
                    'attributes' in col.lower() or
                    col.lower() == 'nan'):
                    cols_to_remove.append(col)
            
            if cols_to_remove:
                print(f"  Removing problematic columns from {table_name}: {cols_to_remove}")
                df = df.drop(columns=cols_to_remove)
            
            # Clean Id fields (ensure consistent 18-character Salesforce IDs)
            for col in df.columns:
                if col.endswith('Id') and df[col].dtype == 'object':
                    df[col] = df[col].astype(str).str[:18]
            
            # Remove completely empty rows
            df = df.dropna(how='all')
            
            # Save cleaned file
            output_path = os.path.join(output_dir, f"{table_name}.csv")
            await asyncio.to_thread(df.to_csv, output_path, index=False)
            
            cleaned_files.append(output_path)
            processing_summary[table_name] = {
                "original_rows": original_rows,
                "final_rows": len(df),
                "original_columns": original_cols,
                "final_columns": len(df.columns),
                "columns_removed": len(cols_to_remove),
                "file_path": output_path
            }
            
            print(f"  ✓ Cleaned {table_name}: {len(df)} rows, {len(df.columns)} columns -> {output_path}")
            
        except Exception as e:
            print(f"  ✗ Error cleaning {csv_file}: {e}")
            processing_summary[table_name] = {"error": str(e)}
            continue
    
    return {
        "status": "Success",
        "input_directory": input_dir,
        "output_directory": output_dir,
        "files_processed": len(csv_files),
        "files_cleaned": len(cleaned_files),
        "cleaned_files": cleaned_files,
        "processing_summary": processing_summary
    }

# --- Tool: Create SDV Metadata from Directory ---
@mcp.tool()
async def create_sdv_metadata(
    data_dir: str,
    output_file: str = "metadata.json",
    auto_detect_relationships: bool = True
) -> dict:
    """
    Generic metadata creator that processes all CSV files in a directory
    and generates SDV metadata with auto-detected relationships.
    
    Args:
        data_dir: Directory containing cleaned CSV files
        output_file: Output JSON file for metadata (can include path)
        auto_detect_relationships: Attempt to auto-detect foreign key relationships
    """
    
    # Load SDV components
    (_, MultiTableMetadata, _, _, _, _, _, _) = _load_sdv()
    
    # Clean and normalize paths
    data_dir = os.path.normpath(data_dir.strip())
    output_file = os.path.normpath(output_file.strip())
    
    if not os.path.exists(data_dir):
        return {"error": f"Directory not found: {data_dir}"}
    
    # Find all CSV files
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not csv_files:
        return {"error": f"No CSV files found in '{data_dir}'"}
    
    print(f"Found {len(csv_files)} CSV files: {csv_files}")
    
    # Load all CSV files as dataframes
    data = {}
    loading_summary = {}
    
    for csv_file in csv_files:
        table_name = csv_file.replace('.csv', '').replace('_cleaned', '')
        file_path = os.path.join(data_dir, csv_file)
        
        try:
            df = await asyncio.to_thread(pd.read_csv, file_path)
            
            # Clean any remaining problematic columns
            cols_to_drop = []
            for col in df.columns:
                if (col.startswith('Unnamed:') or 
                    col == '_' or 
                    col == '' or
                    col.lower() == 'index' or
                    col.lower() == 'nan'):
                    cols_to_drop.append(col)
            
            if cols_to_drop:
                print(f"  Removing additional problematic columns from {table_name}: {cols_to_drop}")
                df = df.drop(columns=cols_to_drop)
            
            # Remove completely empty rows
            df = df.dropna(how='all')
            
            if len(df) == 0:
                loading_summary[table_name] = {"error": "Table is empty after cleaning"}
                print(f"  ⚠️ Warning: {table_name} is empty after cleaning")
                continue
            
            data[table_name] = df
            loading_summary[table_name] = {
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": list(df.columns)
            }
            print(f"  ✓ Loaded {table_name}: {len(df)} rows, {len(df.columns)} columns")
            
        except Exception as e:
            loading_summary[table_name] = {"error": str(e)}
            print(f"  ✗ Error loading {csv_file}: {e}")
            continue
    
    if not data:
        return {"error": "No valid CSV files could be loaded!"}
    
    # Create metadata
    print("\nCreating metadata...")
    metadata = MultiTableMetadata()
    
    try:
        await asyncio.to_thread(metadata.detect_from_dataframes, data)
        print("✓ Metadata detection successful")
    except Exception as e:
        return {"error": f"Error during metadata detection: {e}"}
    
    # Auto-detect relationships if requested
    relationships_added = 0
    relationship_details = []
    
    if auto_detect_relationships:
        print("\nAuto-detecting relationships...")
        
        # Look for foreign key patterns
        for child_table, child_df in data.items():
            for col in child_df.columns:
                # Check if column name suggests it's a foreign key
                if col.endswith('Id') and col != 'Id':
                    # Extract potential parent table name
                    potential_parent = col.replace('Id', '')
                    
                    # Check if this parent table exists
                    for parent_table in data.keys():
                        if (parent_table.lower() == potential_parent.lower() and 
                            parent_table != child_table and
                            'Id' in data[parent_table].columns):
                            
                            try:
                                metadata.add_relationship(
                                    parent_table_name=parent_table,
                                    child_table_name=child_table,
                                    parent_primary_key='Id',
                                    child_foreign_key=col
                                )
                                relationship_details.append({
                                    "parent_table": parent_table,
                                    "child_table": child_table,
                                    "parent_key": "Id",
                                    "child_key": col
                                })
                                print(f"  ✓ Added relationship: {parent_table}.Id -> {child_table}.{col}")
                                relationships_added += 1
                                break  # Only add one relationship per foreign key
                            except Exception as e:
                                print(f"  ✗ Failed to add relationship {parent_table} -> {child_table}: {e}")
        
        print(f"Auto-detected {relationships_added} relationships")
    
    # Save metadata
    try:
        # Ensure output directory exists
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        await asyncio.to_thread(metadata.save_to_json, output_file)
        print(f"✓ Metadata saved to '{output_file}'")
        
        return {
            "status": "Success", 
            "metadata_file": output_file,
            "tables_processed": len(data),
            "table_names": list(data.keys()),
            "relationships_detected": relationships_added,
            "relationship_details": relationship_details,
            "loading_summary": loading_summary,
            "tables": {name: {"rows": len(df), "columns": len(df.columns)} for name, df in data.items()}
        }
        
    except Exception as e:
        return {"error": f"Error saving metadata: {e}"}
    

def exit_gracefully(signum, frame):
    """Signal handler to ensure terminal doesn't hang on Ctrl+C."""
    print("\n[Signal] Interrupt received. Shutting down gracefully...")
    sys.exit(0)

if __name__ == "__main__":
    # Register signal handlers for macOS/Linux
    signal.signal(signal.SIGINT, exit_gracefully)
    signal.signal(signal.SIGTERM, exit_gracefully)

    HOST = os.getenv("MCP_HOST", "0.0.0.0")
    PORT = int(os.getenv("MCP_PORT", 9001))
    
    print(f"Starting SDV MCP Server on http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop.")
    
    # Run the server using SSE transport
    mcp.run(transport="sse", host=HOST, port=PORT)