# Used Car Price Prediction - 二手车价格预测

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-latest-green.svg)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-latest-yellow.svg)](https://catboost.ai/)
[![License](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

基于阿里云天池大赛的二手车价格预测项目，使用 **LightGBM + CatBoost 树模型融合** 和 **PyTorch 深度学习** 两条独立策略进行预测，最终取得 **416.17 MAE** 的优秀成绩，在 **30,000+ 参赛队伍中排名第 48 名**。

## 评分规则

本项目采用 **MAE (Mean Absolute Error)** 作为评估指标：

$$MAE = \frac{\sum_{i=1}^{n} |y_i - \hat{y}_i|}{n}$$

- **MAE 越低越好**
- **低于 500 分即为优秀水平**
- 本项目最终成绩 **416.17**，远超优秀线

## 项目背景

本项目源于[阿里云天池大赛 - 二手车价格预测](https://tianchi.aliyun.com/competition/entrance/231784)，旨在通过机器学习技术预测二手车的交易价格。数据集来自某交易平台的二手车交易记录，总数据量超过40万条，包含31列变量信息，其中15列为匿名特征。

### 赛题任务

- **输入**: 二手车的各项特征（品牌、车型、使用年限、行驶里程等）
- **输出**: 预测二手车的交易价格
- **评估指标**: MAE (Mean Absolute Error)

## 数据集说明

### 数据规模

- 训练集: 15万条
- 测试集A: 5万条
- 测试集B: 5万条

### 特征说明

| 字段 | 说明 | 类型 |
|------|------|------|
| SaleID | 交易ID，唯一编码 | ID |
| name | 汽车交易名称（脱敏） | 分类 |
| regDate | 汽车注册日期，如20160101 | 时间 |
| model | 车型编码（脱敏） | 分类 |
| brand | 汽车品牌（脱敏） | 分类 |
| bodyType | 车身类型（0-7） | 分类 |
| fuelType | 燃油类型（0-6） | 分类 |
| gearbox | 变速箱（0:手动, 1:自动） | 分类 |
| power | 发动机功率 [0, 600] | 数值 |
| kilometer | 行驶里程（万km） | 数值 |
| notRepairedDamage | 未修复损坏（0:是, 1:否） | 分类 |
| regionCode | 地区编码（脱敏） | 分类 |
| creatDate | 汽车上线时间 | 时间 |
| price | 二手车交易价格（预测目标） | 目标 |
| v_0 ~ v_14 | 匿名特征 | 数值 |

> **注意**: seller 和 offerType 特征存在数据泄露问题，在实际建模中不建议使用。

## 整体架构

本项目采用 **两条独立策略 + 最终融合** 的架构：

```
策略一：树模型融合 (424.71分)
  ├── LightGBM
  └── CatBoost
       ↓
策略二：深度学习 (428分)
  ├── PyTorch嵌入层 (456.8分)
  ├── 增强版 (449.6分)
  └── 改进版 (428分)
       ↓
最终融合 → 416.17分 (排名第48/30000+)
```

---

## 策略一：树模型融合 (424.71分)

### 核心思路

使用 **LightGBM** 和 **CatBoost** 两种梯度提升树模型进行融合，充分利用树模型处理表格数据的优势。

### 技术要点

**1. 目标变换**
- 对价格进行 `log1p` 对数变换，使目标变量分布更接近正态分布
- 预测后使用 `expm1` 逆变换回原始价格空间

**2. 特征工程（129个特征）**
- **时间特征**: 年月日提取、车龄计算、季节特征
- **分桶特征**: power_bin、model_bin
- **统计特征**:
  - kilometer-power 分组统计（count/max/median/min/sum/std/mean）
  - brand 价格统计（mean/median/std/min/max/count）
  - model 价格统计和 power 统计
  - fuelType/gearbox 的 power 统计
- **V特征交叉**: v_0/v_3/v_8/v_12 之间的加减乘除组合，以及与 v_1/v_2/v_5/v_6 的交叉
- **业务特征**: power_per_year、km_per_day

**3. 训练策略**
- 4折交叉验证
- LightGBM: 10000轮，learning_rate=0.07，early_stopping=300
- CatBoost: 10000轮，learning_rate=0.07，od_wait=300
- 类别特征直接传入 CatBoost，不做 One-Hot 编码

**4. 融合策略**
- OOF 网格搜索最优权重（步长0.01）
- 逆MAE权重作为参考

### 运行方式

```bash
python 424.71.py
```

---

## 策略二：深度学习优化历程 (456.8 → 428分)

### 核心思路

使用 **PyTorch** 构建带嵌入层的神经网络，通过嵌入层处理分类变量，更好地捕捉类别间的关系。经过三次迭代优化，从 456.8 分逐步提升到 428 分。

### 版本演进

#### v1: 基础嵌入层模型 (456.8分)

**模型架构**:
```
输入层
  ├── 分类特征 → 嵌入层 (动态维度: max(4, min(32, vocab_size^0.25)))
  └── 数值特征 → StandardScaler标准化
       ↓
全连接层: 输入 → 512 → 256 → 128 → 64 → 1
  ├── BatchNorm1d
  ├── Dropout (0.3/0.3/0.2/0.2)
  └── ReLU
```

**训练配置**:
- 5折交叉验证
- Batch Size: 256
- 损失函数: L1Loss (MAE)
- 优化器: Adam (lr=0.001)
- 学习率调度: ReduceLROnPlateau (factor=0.5, patience=10)
- 早停: patience=20
- 最大迭代: 2000轮

**特征工程**:
- 分类特征: model, brand, bodyType, fuelType, gearbox, notRepairedDamage
- 数值特征: kilometer, power, used_year, name_count, v_0~v_14, 分组统计特征

**融合策略**: LightGBM (权重0.3) + PyTorch (权重0.7)

#### v2: 增强特征工程版 (449.6分)

**改进点**:
1. **更丰富的时间特征**: 年月日、季度、使用天数、车龄分组
2. **组合特征**: brand_model, brand_bodyType, brand_fuelType
3. **更多分组统计**:
   - 按 brand 分组（power/kilometer/used_year 的 mean/median/std/max/min）
   - 按 model 分组
   - 按 brand+age_group 分组
   - 按 bodyType 分组
   - 按 gearbox+fuelType 分组
4. **目标编码**: 对分类特征进行 KFold 目标编码
5. **更鲁棒的标准化**: StandardScaler → RobustScaler
6. **更大的网络**: 第一层从 512 提升到 1024
7. **优化器改进**: Adam → AdamW (lr=0.001, weight_decay=0.01)
8. **Batch Size**: 256 → 512

#### v3: 残差连接架构版 (428分)

**改进点**:
1. **残差连接 (ResidualBlock)**:
   ```python
   class ResidualBlock(nn.Module):
       def forward(self, x):
           residual = self.shortcut(x)
           x = self.fc(x) → bn → relu → dropout
           x += residual
           return relu(x)
   ```
2. **更深的网络结构**:
   ```
   输入层 (1024) → ResidualBlock(1024) → ResidualBlock(512) 
                → ResidualBlock(512) → ResidualBlock(256) 
                → ResidualBlock(256) → ResidualBlock(128) → 输出
   ```
3. **嵌入维度优化**: `max(8, min(64, vocab_size^0.333))` (使用立方根)
4. **Lookahead 优化器**: 提高训练稳定性
5. **更精细的学习率调度**: factor=0.6, patience=10, min_lr=5e-7
6. **更大的早停耐心值**: patience=30
7. **梯度裁剪**: 防止梯度爆炸

### 运行方式

```bash
# v1: 456.8分
python fusion_model_pytorch_embedding-456.8.py

# v2: 449.6分
python fusion_model_pytorch_embedding_v2-449.6.py

# v3: 428分
python fusion_model_pytorch_embedding_-428.py
```

---

## 最终融合 (416.17分)

### 融合策略

将两条策略的最优模型进行融合：

| 模型 | 得分 | 权重策略 |
|------|------|---------|
| 树模型融合 (424.71.py) | 424.71 | 基于MAE倒数 |
| 深度学习 (428分版本) | 428.0 | 基于MAE倒数 |

**融合方法**:
- 基于 MAE 倒数的加权平均
- 只融合最好的两个模型效果最佳
- 公式: `final = w1 * tree_pred + w2 * dl_pred`

### 为什么融合有效

1. **模型多样性**: 树模型和深度学习模型的学习机制完全不同
2. **互补性**: 树模型擅长捕捉特征交互，深度学习擅长捕捉非线性关系
3. **误差抵消**: 不同模型的预测误差可以相互抵消

---

## 成绩总结

| 阶段 | 得分 | 说明 |
|------|------|------|
| 深度学习 v1 | 456.8 | 基础嵌入层模型 |
| 深度学习 v2 | 449.6 | 增强特征工程 |
| 深度学习 v3 | 428.0 | 残差连接架构 |
| 树模型融合 | 424.71 | LightGBM + CatBoost |
| **最终融合** | **416.17** | **排名第 48 / 30,000+** |

---

## 环境要求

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

### 安装依赖

```bash
pip install torch torchvision torchaudio
pip install lightgbm catboost
pip install pandas numpy scikit-learn matplotlib
```

> **提示**: 使用清华镜像源加速下载：
> ```bash
> pip install -i https://pypi.tuna.tsinghua.edu.cn/simple torch lightgbm catboost pandas numpy scikit-learn matplotlib
> ```

## 快速开始

### 1. 准备数据

将以下数据文件放在脚本所在目录：

- `used_car_train_20200313.csv` - 训练集
- `used_car_testB_20200421.csv` - 测试集

### 2. 运行模型

```bash
# 策略一：树模型融合
python 424.71.py

# 策略二：深度学习（任选一个版本）
python fusion_model_pytorch_embedding-456.8.py
python fusion_model_pytorch_embedding_v2-449.6.py
python fusion_model_pytorch_embedding_-428.py
```

### 3. 生成提交文件

所有模型运行完成后会生成 `SaleID, price` 格式的 CSV 提交文件，可直接上传到天池平台。

## 项目结构

```
.
├── 424.71.py                               # 策略一：LightGBM + CatBoost 融合 (424.71分)
├── fusion_model_pytorch_embedding-456.8.py  # 策略二：PyTorch嵌入层 v1 (456.8分)
├── fusion_model_pytorch_embedding_v2-449.6.py # 策略二：PyTorch增强版 v2 (449.6分)
├── fusion_model_pytorch_embedding_-428.py   # 策略二：PyTorch残差版 v3 (428分)
└── README.md                                # 项目说明文档
```

## 后续改进方向

- [ ] 尝试 Stacking / Blending 等高级融合方法
- [ ] 更精细的超参数调优（网格搜索 / 贝叶斯优化）
- [ ] 特征选择和降维
- [ ] 尝试更多类型的模型（XGBoost, TabNet等）
- [ ] 探索模型间相关性，优化融合策略

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 致谢

- [阿里云天池平台](https://tianchi.aliyun.com/) 提供数据集和竞赛环境
- LightGBM、CatBoost、PyTorch 开源社区

---

**如果这个项目对你有帮助，欢迎 Star ⭐️**
