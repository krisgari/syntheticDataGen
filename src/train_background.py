
import os
import sys
import pandas as pd
import warnings
from datetime import datetime

# Suppress warnings to keep logs clean
warnings.filterwarnings('ignore')

def write_log(log_file, message):
    """Writes status updates to a text file so you can monitor progress."""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_msg = f"[{timestamp}] {message}"
    print(log_msg)
    with open(log_file, "a") as f:
        f.write(log_msg + "\n")

def run_training(data_dir, metadata_path, output_model_name):
    log_file = f"{output_model_name}_training_log.txt"
    write_log(log_file, "=== Starting Background Multi-Table Training ===")
    
    try:
        from sdv.multi_table import HMASynthesizer
        from sdv.metadata import MultiTableMetadata
        from sdv.utils import drop_unknown_references
        
        write_log(log_file, f"Loading CSV files from {data_dir}...")
        data = {f.split('.')[0]: pd.read_csv(os.path.join(data_dir, f)) 
                for f in os.listdir(data_dir) if f.endswith('.csv')}
        
        write_log(log_file, f"Loading metadata from {metadata_path}...")
        metadata = MultiTableMetadata.load_from_json(metadata_path)
        
        write_log(log_file, "Cleaning orphaned records to ensure referential integrity...")
        data = drop_unknown_references(metadata=metadata, data=data)
        
        write_log(log_file, "Initializing HMASynthesizer...")
        synth = HMASynthesizer(metadata)
        
        write_log(log_file, "COMMENCING DEEP LEARNING FIT (This may take 10-45 minutes depending on data size)...")
        synth.fit(data)
        
        save_path = f"{output_model_name}.pkl"
        write_log(log_file, f"Training complete! Saving model to {save_path}...")
        synth.save(save_path)
        
        write_log(log_file, "=== Process Finished Successfully ===")
        
    except Exception as e:
        write_log(log_file, f"ERROR OCCURRED: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    # The script expects arguments passed from the MCP tool
    if len(sys.argv) != 4:
        print("Usage: python train_background.py <data_dir> <metadata_path> <output_model_name>")
        sys.exit(1)
        
    run_training(data_dir=sys.argv[1], metadata_path=sys.argv[2], output_model_name=sys.argv[3])

