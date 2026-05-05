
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

def run_single_training(csv_path, synthesizer_type, epochs, output_model_name):
    log_file = f"{output_model_name}_training_log.txt"
    write_log(log_file, f"=== Starting Background Single-Table Training ({synthesizer_type.upper()}) ===")
    
    try:
        from sdv.metadata import Metadata
        from sdv.single_table import GaussianCopulaSynthesizer, CTGANSynthesizer, TVAESynthesizer
        
        write_log(log_file, f"Loading CSV from {csv_path}...")
        df = pd.read_csv(csv_path)
        
        write_log(log_file, "Auto-detecting metadata...")
        metadata = Metadata.detect_from_dataframe(data=df, table_name='training_table')
        
        write_log(log_file, f"Initializing {synthesizer_type} Synthesizer...")
        synthesizer_type = synthesizer_type.lower()
        if synthesizer_type == 'ctgan':
            synth = CTGANSynthesizer(metadata, epochs=epochs)
        elif synthesizer_type == 'tvae':
            synth = TVAESynthesizer(metadata, epochs=epochs)
        else:
            synth = GaussianCopulaSynthesizer(metadata)
            write_log(log_file, "Note: Gaussian Copula ignores the 'epochs' parameter.")
        
        write_log(log_file, f"COMMENCING FIT (This may take several minutes for Deep Learning)...")
        synth.fit(df)
        
        save_path = f"{output_model_name}.pkl"
        write_log(log_file, f"Training complete! Saving model to {save_path}...")
        synth.save(save_path)
        
        write_log(log_file, "=== Process Finished Successfully ===")
        
    except Exception as e:
        write_log(log_file, f"ERROR OCCURRED: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    # Expecting: python train_single_background.py <csv_path> <synthesizer_type> <epochs> <output_model_name>
    if len(sys.argv) != 5:
        print("Usage: python train_single_background.py <csv_path> <synthesizer_type> <epochs> <output_model_name>")
        sys.exit(1)
        
    run_single_training(
        csv_path=sys.argv[1], 
        synthesizer_type=sys.argv[2], 
        epochs=int(sys.argv[3]),
        output_model_name=sys.argv[4]
    )