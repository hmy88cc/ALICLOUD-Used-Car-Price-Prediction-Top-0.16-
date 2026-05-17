# Used Car Price Prediction

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-latest-green.svg)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-latest-yellow.svg)](https://catboost.ai/)
[![License](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

A used car price prediction project based on the Alibaba Cloud TianChi competition, utilizing **LightGBM + CatBoost tree model ensemble** and **PyTorch deep learning** as two independent strategies, achieving an outstanding score of **416.17 MAE**, ranking **#48 out of 30,000+ teams**.

## Evaluation Metric

This project uses **MAE (Mean Absolute Error)** as the evaluation metric:

$$MAE = \frac{\sum_{i=1}^{n} |y_i - \hat{y}_i|}{n}$$

- **Lower MAE is better**
- **Below 500 is considered excellent**
- This project's final score: **416.17**, far exceeding the excellence threshold

## Background

This project originates from the [Alibaba Cloud TianChi Competition - Used Car Price Prediction](https://tianchi.aliyun.com/competition/entrance/231784), aiming to predict used car transaction prices using machine learning techniques. The dataset comes from a trading platform's used car transaction records, with over 400,000 total records containing 31 columns of variable information, including 15 anonymized features.

### Competition Task

- **Input**: Various features of used cars (brand, model, usage years, mileage, etc.)
- **Output**: Predicted transaction price of used cars
- **Evaluation Metric**: MAE (Mean Absolute Error)

## Dataset

### Data Scale

- Training set: 150,000 records
- Test set A: 50,000 records
- Test set B: 50,000 records

### Feature Description

| Field | Description | Type |
|-------|-------------|------|
| SaleID | Transaction ID, unique identifier | ID |
| name | Car transaction name (anonymized) | Categorical |
| regDate | Car registration date, e.g., 20160101 | Temporal |
| model | Model code (anonymized) | Categorical |
| brand | Car brand (anonymized) | Categorical |
| bodyType | Body type (0-7) | Categorical |
| fuelType | Fuel type (0-6) | Categorical |
| gearbox | Transmission (0: manual, 1: automatic) | Categorical |
| power | Engine power [0, 600] | Numerical |
| kilometer | Mileage (10k km) | Numerical |
| notRepairedDamage | Unrepaired damage (0: yes, 1: no) | Categorical |
| regionCode | Region code (anonymized) | Categorical |
| creatDate | Car listing date | Temporal |
| price | Used car transaction price (target) | Target |
| v_0 ~ v_14 | Anonymized features | Numerical |

> **Note**: The `seller` and `offerType` features have data leakage issues and are not recommended for use in modeling.

## Architecture

This project adopts a **two independent strategies + final ensemble** architecture:

```
Strategy 1: Tree Model Ensemble (424.71)
  ├── LightGBM
  └── CatBoost
       ↓
Strategy 2: Deep Learning (428)
  ├── PyTorch Embedding (456.8)
  ├── Enhanced Version (449.6)
  └── Improved Version (428)
       ↓
Final Ensemble → 416.17 (Rank #48/30000+)
```

---

## Strategy 1: Tree Model Ensemble (424.71)

### Core Idea

Utilize **LightGBM** and **CatBoost**, two gradient boosting tree models, for ensemble learning, fully leveraging the advantages of tree models in handling tabular data.

### Technical Highlights

**1. Target Transformation**
- Apply `log1p` transformation to price to make the target variable distribution closer to normal
- Use `expm1` inverse transformation to convert predictions back to original price space

**2. Feature Engineering (129 features)**
- **Temporal features**: Year/month/day extraction, car age calculation, seasonal features
- **Binning features**: power_bin, model_bin
- **Statistical features**:
  - kilometer-power group statistics (count/max/median/min/sum/std/mean)
  - brand price statistics (mean/median/std/min/max/count)
  - model price statistics and power statistics
  - fuelType/gearbox power statistics
- **V-feature crosses**: Addition/subtraction/multiplication/division combinations among v_0/v_3/v_8/v_12, and crosses with v_1/v_2/v_5/v_6
- **Business features**: power_per_year, km_per_day

**3. Training Strategy**
- 4-fold cross-validation
- LightGBM: 10,000 rounds, learning_rate=0.07, early_stopping=300
- CatBoost: 10,000 rounds, learning_rate=0.07, od_wait=300
- Categorical features directly passed to CatBoost without One-Hot encoding

**4. Ensemble Strategy**
- OOF grid search for optimal weights (step=0.01)
- Inverse MAE weights as reference

### Usage

```bash
python 424.71.py
```

Output:
- `424.71lgbm_catboost_ensemble_outputs/lgbm_catboost_ensemble_submit.csv` - Submission file
- `424.71lgbm_catboost_ensemble_outputs/lgbm_catboost_ensemble_oof.csv` - OOF predictions
- `424.71lgbm_catboost_ensemble_outputs/plots/` - Convergence curves
- `424.71lgbm_catboost_ensemble_outputs/models/` - Trained models

---

## Strategy 2: Deep Learning Optimization Journey (456.8 → 428)

### Core Idea

Build a neural network with embedding layers using **PyTorch**, handling categorical variables through embeddings to better capture relationships between categories. Through three iterations of optimization, improved from 456.8 to 428.

### Version Evolution

#### v1: Basic Embedding Model (456.8)

**Model Architecture**:
```
Input Layer
  ├── Categorical Features → Embedding Layer (dynamic dim: max(4, min(32, vocab_size^0.25)))
  └── Numerical Features → StandardScaler
       ↓
Fully Connected: Input → 512 → 256 → 128 → 64 → 1
  ├── BatchNorm1d
  ├── Dropout (0.3/0.3/0.2/0.2)
  └── ReLU
```

**Training Configuration**:
- 5-fold cross-validation
- Batch Size: 256
- Loss Function: L1Loss (MAE)
- Optimizer: Adam (lr=0.001)
- Learning Rate Scheduler: ReduceLROnPlateau (factor=0.5, patience=10)
- Early Stopping: patience=20
- Max Epochs: 2000

**Feature Engineering**:
- Categorical: model, brand, bodyType, fuelType, gearbox, notRepairedDamage
- Numerical: kilometer, power, used_year, name_count, v_0~v_14, group statistics

**Ensemble Strategy**: LightGBM (weight 0.3) + PyTorch (weight 0.7)

#### v2: Enhanced Feature Engineering (449.6)

**Improvements**:
1. **Richer temporal features**: Year/month/day, quarter, usage days, car age groups
2. **Combination features**: brand_model, brand_bodyType, brand_fuelType
3. **More group statistics**:
   - By brand (power/kilometer/used_year mean/median/std/max/min)
   - By model
   - By brand+age_group
   - By bodyType
   - By gearbox+fuelType
4. **Target encoding**: KFold target encoding for categorical features
5. **More robust scaling**: StandardScaler → RobustScaler
6. **Larger network**: First layer from 512 to 1024
7. **Optimizer improvement**: Adam → AdamW (lr=0.001, weight_decay=0.01)
8. **Batch Size**: 256 → 512

#### v3: Residual Connection Architecture (428)

**Improvements**:
1. **Residual Connections (ResidualBlock)**:
   ```python
   class ResidualBlock(nn.Module):
       def forward(self, x):
           residual = self.shortcut(x)
           x = self.fc(x) → bn → relu → dropout
           x += residual
           return relu(x)
   ```
2. **Deeper network structure**:
   ```
   Input (1024) → ResidualBlock(1024) → ResidualBlock(512) 
                → ResidualBlock(512) → ResidualBlock(256) 
                → ResidualBlock(256) → ResidualBlock(128) → Output
   ```
3. **Embedding dimension optimization**: `max(8, min(64, vocab_size^0.333))` (using cube root)
4. **Lookahead optimizer**: Improved training stability
5. **More refined LR scheduling**: factor=0.6, patience=10, min_lr=5e-7
6. **Larger early stopping patience**: patience=30
7. **Gradient clipping**: Prevent gradient explosion

### Usage

```bash
# v1: 456.8
python fusion_model_pytorch_embedding-456.8.py

# v2: 449.6
python fusion_model_pytorch_embedding_v2-449.6.py

# v3: 428
python fusion_model_pytorch_embedding_-428.py
```

---

## Final Ensemble (416.17)

### Ensemble Strategy

Ensemble the best models from both strategies:

| Model | Score | Weight Strategy |
|-------|-------|-----------------|
| Tree Model Ensemble (424.71.py) | 424.71 | Inverse MAE |
| Deep Learning (v3) | 428.0 | Inverse MAE |

**Ensemble Method**:
- MAE inverse weighted average
- Ensembling only the best two models works best
- Formula: `final = w1 * tree_pred + w2 * dl_pred`

### Why Ensemble Works

1. **Model Diversity**: Tree models and deep learning models have completely different learning mechanisms
2. **Complementarity**: Tree models excel at capturing feature interactions, deep learning excels at capturing non-linear relationships
3. **Error Cancellation**: Prediction errors from different models can cancel each other out

---

## Performance Summary

| Stage | Score | Description |
|-------|-------|-------------|
| Deep Learning v1 | 456.8 | Basic embedding model |
| Deep Learning v2 | 449.6 | Enhanced feature engineering |
| Deep Learning v3 | 428.0 | Residual connection architecture |
| Tree Model Ensemble | 424.71 | LightGBM + CatBoost |
| **Final Ensemble** | **416.17** | **Rank #48 / 30,000+** |

---

## Requirements

```
Python >= 3.8
PyTorch >= 2.0
LightGBM
CatBoost
Pandas
NumPy
Scikit-learn
Matplotlib
```

### Installation

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install torch torchvision torchaudio
pip install lightgbm catboost
pip install pandas numpy scikit-learn matplotlib
```

## Quick Start

### 1. Prepare Data

Place the following data files in the script directory:

- `used_car_train_20200313.csv` - Training set
- `used_car_testB_20200421.csv` - Test set

### 2. Run Models

```bash
# Strategy 1: Tree Model Ensemble
python 424.71.py

# Strategy 2: Deep Learning (choose any version)
python fusion_model_pytorch_embedding-456.8.py
python fusion_model_pytorch_embedding_v2-449.6.py
python fusion_model_pytorch_embedding_-428.py
```

### 3. Generate Submission Files

After running the models, CSV submission files in `SaleID, price` format will be generated, ready for upload to the TianChi platform.

## Project Structure

```
.
├── 424.71.py                               # Strategy 1: LightGBM + CatBoost Ensemble (424.71)
├── fusion_model_pytorch_embedding-456.8.py  # Strategy 2: PyTorch Embedding v1 (456.8)
├── fusion_model_pytorch_embedding_v2-449.6.py # Strategy 2: PyTorch Enhanced v2 (449.6)
├── fusion_model_pytorch_embedding_-428.py   # Strategy 2: PyTorch Residual v3 (428)
├── requirements.txt                         # Python dependencies
├── .gitignore                              # Git ignore rules
├── README.md                               # Chinese documentation
└── README_EN.md                            # English documentation (this file)
```

## Future Improvements

- [ ] Try advanced ensemble methods like Stacking / Blending
- [ ] More fine-grained hyperparameter tuning (grid search / Bayesian optimization)
- [ ] Feature selection and dimensionality reduction
- [ ] Try more model types (XGBoost, TabNet, etc.)
- [ ] Explore model correlations to optimize ensemble strategy

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

- [Alibaba Cloud TianChi Platform](https://tianchi.aliyun.com/) for providing the dataset and competition environment
- LightGBM, CatBoost, PyTorch open source communities

---

**If this project helps you, please give it a Star ⭐️**
