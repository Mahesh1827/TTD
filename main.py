import sys
import os

# Get current directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Path to pipeline folder
PIPELINE_DIR = os.path.join(BASE_DIR, "Document Processing Pipeline")

# Add pipeline directory to Python path
sys.path.append(PIPELINE_DIR)

print("Pipeline path added:", PIPELINE_DIR)

# Import pipeline runner
from run_pipeline import main as run_pipeline


if __name__ == "__main__":
    print("Starting Document Processing Pipeline...\n")
    run_pipeline()