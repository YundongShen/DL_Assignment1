# Part 0: Preliminaries

## Task 0.1: Setting up the environment

### Overview
This section documents the setup of the Python environment for the NLP project with PyTorch and HuggingFace libraries.

### Environment Setup Details

#### Virtual Environment
- **Location**: `.venv/` directory
- The project uses an isolated Python virtual environment to avoid conflicts with other projects

#### Installation Steps

1. **Activate the virtual environment**:
   ```bash
   source .venv/bin/activate
   ```

2. **Upgrade pip and setuptools**:
   ```bash
   pip install --upgrade pip setuptools
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Installed Packages

#### Core NLP & Deep Learning Libraries
- **NLTK 3.6.7** - Natural Language Toolkit for word splitting and NLP tasks
- **PyTorch 1.10.1** - Deep learning framework for building and training models
  - torchvision 0.11.2 - Computer vision utilities
  - torchaudio 0.10.1 - Audio processing utilities
- **Transformers 4.18.0** - HuggingFace library for pre-trained language models
- **Datasets 2.4.0** - HuggingFace library for easy access to datasets

#### Data Processing & Analysis (Optional)
- **NumPy 1.19.5** - Numerical computing library
- **Pandas 1.1.5** - Data manipulation and analysis
- **Matplotlib 3.3.4** - Visualization library for embedding visualization
- **scikit-learn 0.24.2** - Machine learning and analysis utilities

### Dependencies File
All dependencies are recorded in `requirements.txt` for easy reproduction of the environment:

```
nltk
torch
torchvision
torchaudio
transformers
datasets
matplotlib
scikit-learn
numpy
pandas
```

### Notes

**Python Version**: Python 3.6 (as determined by the system environment)

**HPC System Considerations**:
- This project runs on an HPC system (NSC - National Supercomputing Centre)
- The system uses module management (Lmod) for compiler and library management
- Some compiled packages may require loading appropriate build environment modules

**Optional: SpaCy Installation**:
- SpaCy (another popular NLP library) was not installed by default due to compilation requirements on the HPC system
- NLTK provides sufficient functionality for word splitting and basic NLP tasks
- If SpaCy is needed later, install with: `pip install spacy`
- SpaCy may also require loading build environment modules: `module load buildenv-gcccuda`

### Verification

To verify the installation, activate the environment and list the installed packages:

```bash
source .venv/bin/activate
pip list
```

Expected output should include all libraries mentioned in the "Installed Packages" section.

### Troubleshooting

**Issue**: Permission denied when installing packages globally
- **Solution**: Always use the virtual environment (`source .venv/bin/activate`)

**Issue**: Compilation errors when installing packages
- **Solution**: Load the appropriate build environment module on the HPC:
  ```bash
  module load buildenv-gcccuda
  ```

**Issue**: Module not found
- **Solution**: Check available modules with:
  ```bash
  module avail
  ```

### Next Steps

With the environment properly set up, you are ready to proceed with the next sections of the project which will involve:
- Data loading and preprocessing
- Model building and training
- Evaluation and visualization
