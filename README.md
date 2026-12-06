# README

## Introduction

HeteroMTCindex is a CT-based imaging marker of intratumoral heterogeneity in medullary thyroid carcinoma (MTC). It extracts 93 local radiomic features from a tumor region of interest using a 3 × 3-pixel sliding window, identifies patient-specific subregions by adaptive k-means clustering, and quantifies their spatial fragmentation. Higher scores indicate greater intratumoral heterogeneity.

Higher HeteroMTCindex values were independently associated with an increased risk of structural recurrence. Multi-omics and histological analyses also linked higher values to extracellular matrix remodeling, epithelial-mesenchymal transition, matrix cancer-associated fibroblasts, and desmoplasia.

This repository provides the reference Python implementation for calculating HeteroMTCindex from a CT image and its corresponding tumor mask.

### Core Workflow

1. Load the CT image and corresponding tumor mask.
2. Select the axial tumor slice with the largest diameter and extract local radiomic features.
3. Identify patient-specific imaging subregions using adaptive k-means clustering.
4. Calculate HeteroMTCindex from the spatial fragmentation of these subregions.

## Repository Contents

- `ith_score.py`: reference implementation of image loading, local radiomic feature extraction, adaptive clustering, and HeteroMTCindex calculation
- [Requirements.txt](Requirements.txt): software and package versions used in the study
