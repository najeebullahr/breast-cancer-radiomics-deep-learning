# Breast Cancer Classification Using Deep Learning and Radiomics

**Medical Imaging | Deep Learning | Radiomics | Explainable AI**

## Overview

This project investigates breast lesion classification from mammography images using convolutional neural networks (CNNs), handcrafted radiomics features, and multimodal fusion. The study compares deep learning and traditional machine-learning approaches to examine their complementary contributions to breast cancer classification.

## Dataset

The research uses the **CBIS-DDSM** mammography dataset, with patient-wise splitting to reduce data leakage.

| Dataset Split | Number of Images |
|---|---:|
| Training | 968 |
| Validation | 246 |
| Testing | 341 |
| **Total** | **1,555** |

**Test Set Distribution**

| Class | Samples |
|---|---:|
| Class 0 | 194 |
| Class 1 | 147 |
| **Total** | **341** |

## Methodology

The framework integrates CNN-based classification, radiomics analysis, and multimodal fusion.

| Component | Methods |
|---|---|
| Deep Learning | ResNet18, DenseNet121, GoogLeNet, SqueezeNet |
| Image Analysis | Region of Interest (ROI) and full-image classification |
| Radiomics | Approximately 118 PyRadiomics features |
| Machine Learning | XGBoost |
| Fusion | Prediction-level and feature-level fusion |
| Explainability | Grad-CAM++ |
| Evaluation | ROC-AUC, F1-score, calibration, Decision Curve Analysis |

### System Workflow

```text
              Mammography Images
                      |
                      v
                 Preprocessing
                      |
             +--------+--------+
             |                 |
             v                 v
        ROI / Full Image    ROI Analysis
             |                 |
             v                 v
         CNN Models       PyRadiomics
             |                 |
             v                 v
       Deep Features      Radiomics Features
             |                 |
             |                 v
             |               XGBoost
             |                 |
             v                 v
       CNN Predictions   Radiomics Predictions
             |                 |
             +--------+--------+
                      |
                      v
              Multimodal Fusion
                      |
             +--------+--------+
             |                 |
             v                 v
      Prediction Fusion   Feature Fusion
             |                 |
             +--------+--------+
                      |
                      v
           Breast Lesion Classification
                      |
                      v
           ROC-AUC and Model Evaluation
                      |
                      v
       Calibration / Decision Curve Analysis
                      |
                      v
               Grad-CAM++
```

## Experimental Results

The radiomics-based XGBoost classifier achieved a test ROC-AUC of **0.5914**, providing a baseline for comparison with CNN representations and fusion approaches.

The XGBoost configuration included:

| Parameter | Value |
|---|---:|
| Maximum depth | 4 |
| Number of estimators | 800 |
| Learning rate | 0.05 |
| Test ROC-AUC | 0.5914 |

Classification performance was assessed using accuracy, precision, sensitivity, specificity, F1-score, and ROC-AUC. Calibration analysis and Decision Curve Analysis were included to examine probability reliability and potential clinical utility.

Grad-CAM++ was used to visualize image regions contributing to CNN predictions.

## Experimental Workflow

```text
1. Prepare mammography images
                ↓
2. Perform patient-wise data splitting
                ↓
3. Train CNN classification models
                ↓
4. Extract radiomics features
                ↓
5. Train XGBoost classifier
                ↓
6. Evaluate individual models
                ↓
7. Perform multimodal fusion
                ↓
8. Evaluate classification performance
                ↓
9. Analyze calibration and clinical utility
                ↓
10. Generate Grad-CAM++ visualizations
```

## Technologies

**Python · PyTorch · TorchVision · OpenCV · Scikit-learn · XGBoost · PyRadiomics · SimpleITK · NumPy · Pandas · Matplotlib**

## Data Availability

The original CBIS-DDSM mammography images are not redistributed through this repository. Researchers should obtain the dataset from an authorized source and follow its usage requirements.

## Limitations and Future Work

Classification performance may vary across datasets, acquisition conditions, and patient populations. Radiomics features can also be sensitive to preprocessing and image quality.

Future research includes external validation, improved feature selection, advanced fusion strategies, and uncertainty estimation.

**Clinical Disclaimer:** This study was conducted using real-world mammography data to develop and evaluate deep learning and radiomics-based approaches for breast cancer classification. Although the framework was experimentally evaluated on medical imaging data, further external validation and clinical assessment are required before its use in routine patient care.

## Author

**Najeeb Ullah**  
Master's Student, National Taipei University, Taiwan

[Academic Portfolio](https://najeebullahr.github.io/) | [GitHub](https://github.com/najeebullahr) | [LinkedIn](https://www.linkedin.com/in/najeebullahr)

---

*Research and academic purposes only.*
