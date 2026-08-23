# DeepFake Video Detection using Enhanced Contrastive Learning

A fully unsupervised deepfake video detection framework that combines pseudo-label generation, clustering, enhanced contrastive learning, and authentication-based evaluation.

## Overview

Deepfake videos are manipulated using generative models that can produce highly realistic facial content. Detecting such manipulations is challenging because visual artifacts can be subtle and may vary across datasets, manipulation techniques, and video frames.

This project explores a fully unsupervised deepfake detection pipeline in which discriminative representations are learned from video data without relying on manually annotated real/fake labels during the representation-learning stages.

The project is organized into three major stages:

1. Pseudo-label generation and clustering
2. Enhanced contrastive learning
3. Authentication and evaluation

## Key Features

- Fully unsupervised representation learning
- Pseudo-label generation from unlabeled data
- K-Means clustering
- DBSCAN clustering
- Gaussian Mixture Models (GMM)
- Enhanced contrastive learning
- EfficientNet-based backbone implementation
- Vision Transformer (ViT) implementation
- Confidence-based sample selection
- Clustering-based representation refinement
- Binary authentication and classification
- Temporal consistency analysis
- Cross-dataset evaluation
- PCA and t-SNE feature visualization
- Stage-wise experiment tracking
- JSON-based experiment result storage

## Stage 1 — Pseudo-Label Generation

The first stage generates pseudo-labels from unlabeled video data.

Visual features are extracted from processed video frames and clustering techniques are used to identify groups with similar characteristics.

### Clustering Methods

- K-Means
- DBSCAN
- Gaussian Mixture Models

### Feature Analysis

- PCA
- t-SNE
- 3D PCA

Stage 1 visualizations are available in:

    Plots/Stage-1/

Stage 1 pseudo-label outputs are available in:

    HelpDocs/stage1/
    HelpDocs/Stage48k/

## Stage 2 — Enhanced Contrastive Learning

The second stage uses generated pseudo-labels to learn more discriminative visual representations.

The pipeline includes contrastive representation learning and clustering-based refinement.

### Main Components

- Contrastive representation learning
- Contrastive loss
- Modified model architecture
- Feature backbone modifications
- Confidence-based sample selection
- Clustering refinement
- Representation analysis
- Training and cluster monitoring

### Main Files

    Modified/Stage2.py
    Modified/enhanced_contrastive_learner(MOD).py
    Modified/model(MOD).py
    Modified/model.py
    Modified/loss.py
    Modified/run_enhanced_contrastive.sh

Stage 2 experiment outputs are available in:

    Plots/Stage-2/

## Stage 3 — Authentication and Evaluation

The final stage evaluates the learned representations for deepfake authentication.

### Main Components

- Binary classification
- Video-level authentication
- Temporal consistency analysis
- Cross-dataset evaluation
- Final result generation

The primary implementation is:

    Modified/Stage3.py

Additional testing utilities are available in:

    Test/

Final evaluation artifacts are available in:

    Results/
    Plots/Stage-3/
    HelpDocs/stage3/

## Model Architecture

The overall pipeline can be summarized as:

    Video
      |
      v
    Frame Extraction
      |
      v
    Face Processing
      |
      v
    Feature Extraction
      |
      v
    EfficientNet / Vision Transformer
      |
      v
    Feature Embedding
      |
      v
    Pseudo-Label Generation
      |
      v
    Enhanced Contrastive Learning
      |
      v
    Learned Representation
      |
      v
    Authentication
      |
      v
    Temporal Evaluation
      |
      v
    Real / DeepFake Prediction

## Repository Structure

    DeepFake-Detection/
    |
    ├── Author-codebase/
    │   ├── backbones/
    │   ├── data/
    │   ├── enhanced_contrastive_learner.py
    │   ├── loss.py
    │   ├── model.py
    │   └── pseudo_label_generator.py
    │
    ├── Modified/
    │   ├── backbones/
    │   ├── data/
    │   ├── Stage1.py
    │   ├── Stage2.py
    │   ├── Stage3.py
    │   ├── enhanced_contrastive_learner(MOD).py
    │   ├── loss.py
    │   ├── model.py
    │   ├── model(MOD).py
    │   └── run_enhanced_contrastive.sh
    │
    ├── HelpDocs/
    │   ├── Commands.md
    │   ├── Stage48k/
    │   ├── stage1/
    │   └── stage3/
    │
    ├── Plots/
    │   ├── Stage-1/
    │   ├── Stage-2/
    │   └── Stage-3/
    │
    ├── Results/
    │   ├── 26k/
    │   ├── 32k/
    │   ├── 800k/
    │   ├── Res-Celeb/
    │   ├── Res-FF/
    │   ├── Res-UADFV/
    │   └── ResizedVin/
    │
    ├── Test/
    │
    ├── README.md
    ├── .gitignore
    ├── dfd.pdf
    └── Fully_Unsupervised_Deepfake_Video_Detection_Via_Enhanced_Contrastive_Learning[1].pdf

## Datasets

The project contains experiments involving publicly available deepfake datasets, including:

- FaceForensics++
- Celeb-DF
- UADFV

The datasets themselves are not included in this repository.

The required datasets should be obtained from their respective official sources and configured according to the paths expected by the individual scripts.

## Installation

### 1. Clone the Repository

    git clone https://github.com/harshil-rawal/DeepFake-Detection.git
    cd DeepFake-Detection

### 2. Create a Virtual Environment

Windows:

    python -m venv venv
    venv\Scripts\activate

Linux / macOS:

    python3 -m venv venv
    source venv/bin/activate

### 3. Install Dependencies

The project uses Python-based deep-learning, computer-vision, machine-learning, and scientific-computing libraries.

The primary ecosystem includes:

- Python
- PyTorch
- NumPy
- OpenCV
- scikit-learn
- Matplotlib
- SciPy

Install the dependencies required by the specific stage or experiment you intend to run.

Note: GPU-based experiments require a compatible PyTorch and CUDA configuration.

## Running the Project

### Stage 1 — Pseudo-Label Generation

    python Modified/Stage1.py

Outputs can be inspected under:

    HelpDocs/stage1/
    HelpDocs/Stage48k/
    Plots/Stage-1/

### Stage 2 — Enhanced Contrastive Learning

    python Modified/Stage2.py

A shell script is also provided:

    Modified/run_enhanced_contrastive.sh

Stage 2 outputs can be inspected under:

    Plots/Stage-2/

### Stage 3 — Authentication and Evaluation

    python Modified/Stage3.py

Additional evaluation utilities are available under:

    Test/

Results are stored in:

    Results/
    Plots/Stage-3/
    HelpDocs/stage3/

## Experimental Analysis

The repository preserves intermediate outputs and visualizations to make the experimental process easier to inspect.

### Stage 1 Visualizations

Located in:

    Plots/Stage-1/

Examples include:

- t-SNE with DBSCAN
- t-SNE with K-Means
- K-Means and DBSCAN comparison
- GMM clustering
- PCA
- 3D PCA
- PCA-based feature analysis

### Stage 2 Visualizations

Located in:

    Plots/Stage-2/

Includes:

- Training loss information
- Cluster information
- Cluster evolution across epochs
- Multiple experimental configurations
- ROC curve

### Stage 3 Results

Located in:

    Plots/Stage-3/
    Results/

These directories contain evaluation outputs for different experimental configurations and datasets.

## Technologies Used

### Programming

- Python
- Bash

### Deep Learning

- PyTorch
- Contrastive Learning
- Convolutional Neural Networks
- Vision Transformers

### Computer Vision

- OpenCV
- Video frame processing
- Face processing
- Image transformations

### Machine Learning

- K-Means
- DBSCAN
- Gaussian Mixture Models
- PCA
- t-SNE

### Scientific Computing

- NumPy
- SciPy
- JSON

### Visualization

- Matplotlib

### Development Tools

- Git
- GitHub
- Linux shell scripts

## Project Development

The Git history represents the development of the project through five major milestones:

1. Initial project setup and reference implementation
2. Data preprocessing and model backbones
3. Pseudo-label generation and clustering
4. Enhanced contrastive learning
5. Authentication and evaluation pipeline

## Research Reference

This project follows the research direction presented in:

**Fully Unsupervised Deepfake Video Detection via Enhanced Contrastive Learning**

The repository contains associated research/reference material and implementation used as the foundation for the experimental work.

The reference implementation is maintained under:

    Author-codebase/

The modified experimental implementation is maintained under:

    Modified/

## Experimental Outputs

Experiment artifacts are organized under:

    HelpDocs/
    Plots/
    Results/
    Test/

These directories contain:

- Pseudo-label generation outputs
- Clustering experiments
- Feature visualizations
- Training information
- Cluster analysis
- Authentication experiments
- Evaluation results

## Important Notes

### Large Binary Artifact

The following file is intentionally excluded from Git version control:

    Modified/Stage2-Help.dat

This is a large binary experiment artifact and is not required as part of the source-code history.

### Dataset Availability

The datasets used in the experiments are not included in this repository.

### Hardware Requirements

Deep-learning experiments can require significant computational resources. GPU availability and an appropriate PyTorch/CUDA configuration are recommended for practical training times.

## Author

**Harshil Rawal**

GitHub: https://github.com/harshil-rawal

Project Repository: https://github.com/harshil-rawal/DeepFake-Detection

## Acknowledgements

This project builds upon the research direction and reference implementation associated with:

**Fully Unsupervised Deepfake Video Detection via Enhanced Contrastive Learning**

The `Author-codebase/` directory contains the reference implementation, while the `Modified/` directory contains the experimental modifications and extensions developed as part of this project.

## License

Please refer to the licensing terms associated with the original research/reference implementation before redistributing the source code, trained models, or datasets.
