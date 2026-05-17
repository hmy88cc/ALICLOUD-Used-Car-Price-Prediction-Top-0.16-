# -*- coding: utf-8 -*-
"""
基于fusion_model_pytorch_embedding.py优化
特征工程增强版本，添加目标编码、交叉特征、更多分组统计等
使用PyTorch实现嵌入层处理分类变量，GPU加速
5折交叉验证，最大迭代次数2000
"""

import os
import time
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
import lightgbm as lgbm

# =========================
# 配置GPU加速（PyTorch）
# =========================
print("检查GPU设备...")
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
print(f"GPU数量: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"GPU名称: {torch.cuda.get_device_name(0)}")
    device = torch.device("cuda:0")
else:
    print("未找到GPU设备，将使用CPU")
    device = torch.device("cpu")

# 全局配置
RANDOM_STATE = 2020
N_SPLITS = 5  # 最多5折交叉验证
MAX_ITERATIONS = 2000  # 最大迭代次数不超过2000

# =========================
# 数据预处理
# =========================
def preprocess_data(train_path, test_path):
    """数据预处理函数，增强特征工程"""
    # 加载数据
    train_df = pd.read_csv(train_path, sep=" ")
    test_df = pd.read_csv(test_path, sep=" ")
    
    # 保存训练集和测试集的原始索引，以便后续分离
    train_len = len(train_df)
    test_len = len(test_df)
    print(f"调试 - 原始训练集长度: {train_len}, 原始测试集长度: {test_len}")
    
    # 合并数据便于统一处理
    df = pd.concat([train_df, test_df], ignore_index=True)
    
    # 缺失值处理
    df['bodyType'] = df['bodyType'].fillna(-1).astype(int)
    df['model'] = df['model'].fillna(-1).astype(int)
    df['fuelType'] = df['fuelType'].fillna(-1).astype(int)
    df['gearbox'] = df['gearbox'].fillna(-1).astype(int)
    df['notRepairedDamage'] = df['notRepairedDamage'].replace('-', -1).astype(float)
    
    # 异常值处理
    df['power'] = df['power'].map(lambda x: 600 if x > 600 else x)
    df['power'] = df['power'].map(lambda x: 1 if x < 1 else x)
    df['kilometer'] = df['kilometer'].map(lambda x: 20 if x > 20 else x)
    
    # 时间特征处理 - 更鲁棒的时间特征提取，不依赖pd.to_datetime
    # 提取年份、月份、季度
    
    # 处理creatDate
    df['creatDate_str'] = df['creatDate'].astype(str)
    df['creat_year'] = df['creatDate_str'].str[:4].astype(int)
    df['creat_month'] = df['creatDate_str'].str[4:6].astype(int)
    df['creat_day'] = df['creatDate_str'].str[6:8].astype(int)
    
    # 处理regDate - 更鲁棒的方式
    df['regDate_str'] = df['regDate'].astype(str)
    df['reg_year'] = df['regDate_str'].str[:4].astype(int)
    df['reg_month'] = df['regDate_str'].str[4:6].astype(int)
    df['reg_day'] = df['regDate_str'].str[6:8].astype(int)
    
    # 修复无效月份和日期
    df['creat_month'] = df['creat_month'].apply(lambda x: x if 1 <= x <= 12 else 1)
    df['creat_day'] = df['creat_day'].apply(lambda x: x if 1 <= x <= 31 else 1)
    df['reg_month'] = df['reg_month'].apply(lambda x: x if 1 <= x <= 12 else 1)
    df['reg_day'] = df['reg_day'].apply(lambda x: x if 1 <= x <= 31 else 1)
    
    # 计算季度
    df['creat_quarter'] = (df['creat_month'] - 1) // 3 + 1
    df['reg_quarter'] = (df['reg_month'] - 1) // 3 + 1
    
    # 计算使用年限
    df['used_year'] = df['creat_year'] - df['reg_year']
    # 处理异常值
    df['used_year'] = df['used_year'].apply(lambda x: x if x >= 0 and x <= 30 else 0)
    
    # 使用天数（近似）
    df['used_days'] = df['used_year'] * 365 + (df['creat_month'] - df['reg_month']) * 30 + (df['creat_day'] - df['reg_day'])
    df['used_days'] = df['used_days'].apply(lambda x: x if x >= 0 else 0)
    
    # 年龄特征（车龄分组）
    df['age_group'] = pd.cut(df['used_year'], bins=[-1, 0, 3, 6, 9, 12, 15, 20, 30], labels=False)
    
    # 品牌和型号的组合特征
    df['brand_model'] = df['brand'].astype(str) + '_' + df['model'].astype(str)
    df['brand_bodyType'] = df['brand'].astype(str) + '_' + df['bodyType'].astype(str)
    df['brand_fuelType'] = df['brand'].astype(str) + '_' + df['fuelType'].astype(str)
    
    # 基础计数特征
    df['name_count'] = df.groupby(['name'])['SaleID'].transform('count')
    df['brand_count'] = df.groupby(['brand'])['SaleID'].transform('count')
    df['model_count'] = df.groupby(['model'])['SaleID'].transform('count')
    df['brand_model_count'] = df.groupby(['brand_model'])['SaleID'].transform('count')
    
    # 高级特征交互
    df['power_kilometer_ratio'] = df['power'] / (df['kilometer'] + 1)
    df['power_per_used_year'] = df['power'] / (df['used_year'] + 1)
    df['year_power'] = df['used_year'] * df['power']
    df['kilometer_per_year'] = df['kilometer'] / (df['used_year'] + 1)
    
    # 更全面的分组统计特征
    # 1. 按品牌分组的统计
    brand_stats = df.groupby('brand')[['power', 'kilometer', 'used_year']].agg({
        'power': ['mean', 'median', 'std', 'max', 'min'],
        'kilometer': ['mean', 'median', 'std', 'max', 'min'],
        'used_year': ['mean', 'median', 'std']
    })
    brand_stats.columns = ['brand_' + '_'.join(col).strip() for col in brand_stats.columns.values]
    df = df.merge(brand_stats, on='brand', how='left')
    
    # 2. 按型号分组的统计
    model_stats = df.groupby('model')[['power', 'kilometer', 'used_year']].agg({
        'power': ['mean', 'median'],
        'kilometer': ['mean', 'median'],
        'used_year': ['mean']
    })
    model_stats.columns = ['model_' + '_'.join(col).strip() for col in model_stats.columns.values]
    df = df.merge(model_stats, on='model', how='left')
    
    # 3. 按品牌+车龄分组的统计
    brand_age_stats = df.groupby(['brand', 'age_group'])[['power', 'kilometer']].agg({
        'power': ['mean', 'median'],
        'kilometer': ['mean']
    })
    brand_age_stats.columns = ['brand_age_' + '_'.join(col).strip() for col in brand_age_stats.columns.values]
    df = df.merge(brand_age_stats, on=['brand', 'age_group'], how='left')
    
    # 4. 按bodyType分组的统计
    bodytype_stats = df.groupby('bodyType')[['power', 'kilometer', 'used_year']].agg({
        'power': ['mean', 'median'],
        'kilometer': ['mean']
    })
    bodytype_stats.columns = ['bodytype_' + '_'.join(col).strip() for col in bodytype_stats.columns.values]
    df = df.merge(bodytype_stats, on='bodyType', how='left')
    
    # 5. 按gearbox+fuelType分组的统计
    gear_fuel_stats = df.groupby(['gearbox', 'fuelType'])[['power', 'kilometer']].agg({
        'power': ['mean', 'median'],
        'kilometer': ['mean']
    })
    gear_fuel_stats.columns = ['gear_fuel_' + '_'.join(col).strip() for col in gear_fuel_stats.columns.values]
    df = df.merge(gear_fuel_stats, on=['gearbox', 'fuelType'], how='left')
    
    # 处理可能产生的新缺失值
    df = df.fillna(-1)
    
    # 分离训练集和测试集 - 使用索引位置而不是price列
    train_processed = df.iloc[:train_len].copy()
    test_processed = df.iloc[train_len:train_len+test_len].copy()
    
    print(f"调试 - 分离后训练集长度: {len(train_processed)}, 测试集长度: {len(test_processed)}")
    
    return train_processed, test_processed

# =========================
# 目标编码函数
# =========================
def target_encode(train_df, test_df, categorical_features, target_col='price', cv_folds=5):
    """对分类特征进行目标编码"""
    encoded_features = []
    
    for feature in categorical_features:
        # 创建新特征名
        encoded_feature = f'{feature}_target_enc'
        encoded_features.append(encoded_feature)
        
        # 初始化测试集编码
        test_df[encoded_feature] = 0
        
        # 初始化训练集编码
        train_df[encoded_feature] = 0
        
        # 使用KFold进行目标编码
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(train_df)):
            # 训练集的目标编码
            target_mean = train_df.iloc[train_idx].groupby(feature)[target_col].mean()
            
            # 应用到验证集
            train_df.loc[val_idx, encoded_feature] = train_df.loc[val_idx, feature].map(target_mean)
            
        # 对测试集使用完整训练集的目标编码
        target_mean = train_df.groupby(feature)[target_col].mean()
        test_df[encoded_feature] = test_df[feature].map(target_mean)
        
        # 处理缺失值
        train_df[encoded_feature] = train_df[encoded_feature].fillna(train_df[target_col].mean())
        test_df[encoded_feature] = test_df[encoded_feature].fillna(train_df[target_col].mean())
    
    return train_df, test_df, encoded_features

# =========================
# 特征定义
# =========================
def get_feature_columns():
    """定义数值特征和分类特征"""
    # 分类特征（需要使用嵌入层处理）
    cat_features = [
        'model', 'brand', 'bodyType', 'fuelType', 
        'gearbox', 'notRepairedDamage', 'creat_year', 'creat_month',
        'creat_quarter', 'reg_year', 'reg_month', 'reg_quarter',
        'age_group'
    ]
    
    # 数值特征（需要标准化处理）
    num_features = [
        'kilometer', 'power', 'used_year', 'used_days',
        'name_count', 'brand_count', 'model_count', 'brand_model_count',
        'power_kilometer_ratio', 'power_per_used_year', 'year_power', 'kilometer_per_year',
        'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5',
        'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11',
        'v_12', 'v_13', 'v_14'
    ]
    
    # 添加分组统计特征
    group_stats_features = [
        'brand_power_mean', 'brand_power_median', 'brand_power_std', 'brand_power_max', 'brand_power_min',
        'brand_kilometer_mean', 'brand_kilometer_median', 'brand_kilometer_std', 'brand_kilometer_max', 'brand_kilometer_min',
        'brand_used_year_mean', 'brand_used_year_median', 'brand_used_year_std',
        'model_power_mean', 'model_power_median',
        'model_kilometer_mean', 'model_kilometer_median',
        'model_used_year_mean',
        'brand_age_power_mean', 'brand_age_power_median',
        'brand_age_kilometer_mean',
        'bodytype_power_mean', 'bodytype_power_median',
        'bodytype_kilometer_mean',
        'gear_fuel_power_mean', 'gear_fuel_power_median',
        'gear_fuel_kilometer_mean'
    ]
    
    num_features.extend(group_stats_features)
    
    return cat_features, num_features

# =========================
# PyTorch嵌入层模型定义
# =========================
class EmbeddingTabularModel(nn.Module):
    """带嵌入层的表格数据模型"""
    def __init__(self, cat_feature_sizes, num_feature_size):
        super(EmbeddingTabularModel, self).__init__()
        
        # 嵌入层
        self.embeddings = nn.ModuleList()
        for feature_name, vocab_size in cat_feature_sizes.items():
            # 嵌入维度通常取类别数量的平方根
            embedding_dim = max(4, min(32, int(vocab_size ** 0.25)))
            self.embeddings.append(nn.Embedding(vocab_size, embedding_dim))
        
        # 计算嵌入层总输出维度
        embedding_output_dim = sum(emb.embedding_dim for emb in self.embeddings)
        
        # 全连接层 - 调整网络结构以适应更多特征
        self.fc1 = nn.Linear(embedding_output_dim + num_feature_size, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.dropout3 = nn.Dropout(0.2)
        
        self.fc4 = nn.Linear(256, 128)
        self.bn4 = nn.BatchNorm1d(128)
        self.dropout4 = nn.Dropout(0.2)
        
        self.fc5 = nn.Linear(128, 64)
        self.bn5 = nn.BatchNorm1d(64)
        self.dropout5 = nn.Dropout(0.1)
        
        self.output = nn.Linear(64, 1)
        
        # 激活函数
        self.relu = nn.ReLU()
    
    def forward(self, cat_inputs, num_inputs):
        # 处理分类特征嵌入
        embedding_outputs = []
        for i, emb_layer in enumerate(self.embeddings):
            embedding_outputs.append(emb_layer(cat_inputs[:, i]))
        
        # 拼接嵌入结果
        emb_cat = torch.cat(embedding_outputs, dim=1)
        
        # 拼接数值特征
        combined = torch.cat([emb_cat, num_inputs], dim=1)
        
        # 全连接层
        x = self.relu(self.bn1(self.fc1(combined)))
        x = self.dropout1(x)
        
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        
        x = self.relu(self.bn3(self.fc3(x)))
        x = self.dropout3(x)
        
        x = self.relu(self.bn4(self.fc4(x)))
        x = self.dropout4(x)
        
        x = self.relu(self.bn5(self.fc5(x)))
        x = self.dropout5(x)
        
        # 输出层
        x = self.output(x)
        
        return x.squeeze()

# =========================
# 训练带嵌入层的PyTorch模型（5折交叉验证）
# =========================
def train_pytorch_model(train_df, test_df, target_encoded_features):
    """训练带嵌入层的PyTorch模型，使用5折交叉验证"""
    cat_features, num_features = get_feature_columns()
    
    # 检查并筛选存在的分类特征
    available_cat_features = [f for f in cat_features if f in train_df.columns and f in test_df.columns]
    print(f"原始分类特征数量: {len(cat_features)}, 可用分类特征数量: {len(available_cat_features)}")
    
    # 将目标编码特征添加到数值特征中
    num_features_with_target = num_features.copy()
    num_features_with_target.extend(target_encoded_features)
    
    # 检查并筛选存在的数值特征
    available_num_features = [f for f in num_features_with_target if f in train_df.columns and f in test_df.columns]
    print(f"原始数值特征数量: {len(num_features_with_target)}, 可用数值特征数量: {len(available_num_features)}")
    
    # 分离特征和标签
    y_train_full = train_df['price'].values
    
    # 分类特征编码
    label_encoders = {}
    cat_feature_sizes = {}
    
    # 编码分类特征
    for feature in available_cat_features:
        encoder = LabelEncoder()
        # 合并训练集和测试集的分类特征进行编码
        all_values = pd.concat([train_df[feature], test_df[feature]])
        encoder.fit(all_values)
        
        # 编码训练集
        train_df[feature + '_encoded'] = encoder.transform(train_df[feature])
        # 编码测试集
        test_df[feature + '_encoded'] = encoder.transform(test_df[feature])
        
        label_encoders[feature] = encoder
        # 类别数量
        cat_feature_sizes[feature] = len(encoder.classes_)
    
    # 提取编码后的分类特征
    cat_features_encoded = [f + '_encoded' for f in available_cat_features]
    
    # 初始化KFold
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    
    # 存储测试集预测结果
    test_preds = np.zeros(len(test_df))
    
    print(f"开始{N_SPLITS}折PyTorch模型训练，每折最大迭代次数: {MAX_ITERATIONS}")
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_df), 1):
        print(f"\n第{fold}/{N_SPLITS}折训练...")
        
        # 划分训练集和验证集
        train_data = train_df.iloc[train_idx].copy()
        val_data = train_df.iloc[val_idx].copy()
        
        # 数值特征标准化 - 使用RobustScaler更鲁棒
        num_scaler = RobustScaler()
        X_train_num = num_scaler.fit_transform(train_data[available_num_features])
        X_val_num = num_scaler.transform(val_data[available_num_features])
        X_test_num = num_scaler.transform(test_df[available_num_features])
        
        # 提取分类特征
        X_train_cat = train_data[cat_features_encoded].values
        X_val_cat = val_data[cat_features_encoded].values
        X_test_cat = test_df[cat_features_encoded].values
        
        # 提取标签
        y_train = train_data['price'].values
        y_val = val_data['price'].values
        
        # 转换为PyTorch张量
        # 分类特征需要是长整型
        X_train_cat_tensor = torch.tensor(X_train_cat, dtype=torch.long).to(device)
        X_val_cat_tensor = torch.tensor(X_val_cat, dtype=torch.long).to(device)
        X_test_cat_tensor = torch.tensor(X_test_cat, dtype=torch.long).to(device)
        
        # 数值特征是浮点型
        X_train_num_tensor = torch.tensor(X_train_num, dtype=torch.float32).to(device)
        X_val_num_tensor = torch.tensor(X_val_num, dtype=torch.float32).to(device)
        X_test_num_tensor = torch.tensor(X_test_num, dtype=torch.float32).to(device)
        
        # 标签是浮点型
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
        y_val_tensor = torch.tensor(y_val, dtype=torch.float32).to(device)
        
        # 创建数据集和数据加载器
        train_dataset = TensorDataset(X_train_cat_tensor, X_train_num_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_cat_tensor, X_val_num_tensor, y_val_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True, num_workers=0)  # 减少workers避免内存问题
        val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False, num_workers=0)
        
        # 初始化模型
        model = EmbeddingTabularModel(cat_feature_sizes, len(available_num_features)).to(device)
        
        # 定义损失函数和优化器
        criterion = nn.L1Loss()  # MAE损失
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8, min_lr=1e-6)
        
        # 训练模型
        best_val_mae = float('inf')
        patience = 25
        patience_counter = 0
        
        for epoch in range(MAX_ITERATIONS):
            model.train()
            train_loss = 0.0
            
            for cat_batch, num_batch, y_batch in train_loader:
                optimizer.zero_grad()
                
                # 前向传播
                outputs = model(cat_batch, num_batch)
                loss = criterion(outputs, y_batch)
                
                # 反向传播和优化
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * cat_batch.size(0)
            
            train_loss /= len(train_loader.dataset)
            
            # 验证模型
            model.eval()
            val_loss = 0.0
            val_preds = []
            
            with torch.no_grad():
                for cat_batch, num_batch, y_batch in val_loader:
                    outputs = model(cat_batch, num_batch)
                    loss = criterion(outputs, y_batch)
                    val_loss += loss.item() * cat_batch.size(0)
                    val_preds.extend(outputs.cpu().numpy())
            
            val_loss /= len(val_loader.dataset)
            val_mae = mean_absolute_error(y_val, val_preds)
            
            # 更新学习率
            scheduler.step(val_loss)
            
            # 打印训练进度
            if (epoch + 1) % 100 == 0:
                print(f"Epoch [{epoch+1}/{MAX_ITERATIONS}], Train Loss: {train_loss:.4f}, Val MAE: {val_mae:.4f}")
            
            # 早停机制
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                patience_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(), f'best_model_fold{fold}.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"早停触发，停止训练。最佳验证MAE: {best_val_mae:.4f}")
                    break
        
        # 加载最佳模型
        model.load_state_dict(torch.load(f'best_model_fold{fold}.pth'))
        
        # 预测测试集
        model.eval()
        test_preds_fold = []
        
        # 测试集批次预测
        batch_size = 512
        for i in range(0, len(test_df), batch_size):
            end_idx = min(i + batch_size, len(test_df))
            
            cat_batch = X_test_cat_tensor[i:end_idx]
            num_batch = X_test_num_tensor[i:end_idx]
            
            with torch.no_grad():
                outputs = model(cat_batch, num_batch)
                test_preds_fold.extend(outputs.cpu().numpy())
        
        # 累加测试集预测结果
        test_preds += np.array(test_preds_fold) / N_SPLITS
        
        # 删除临时保存的模型文件
        os.remove(f'best_model_fold{fold}.pth')
    
    # 生成结果
    results = pd.DataFrame({
        'SaleID': test_df['SaleID'],
        'price2': test_preds
    })
    
    return results

# =========================
# 训练LightGBM模型（5折交叉验证）
# =========================
def train_lgbm_model(train_df, test_df, target_encoded_features):
    """训练LightGBM模型，使用5折交叉验证"""
    cat_features, num_features = get_feature_columns()
    
    # 将目标编码特征添加到数值特征中
    num_features_with_target = num_features.copy()
    num_features_with_target.extend(target_encoded_features)
    
    # 定义特征列表
    feature_choose = cat_features + num_features_with_target
    
    # 检查特征是否存在
    available_features = [f for f in feature_choose if f in train_df.columns and f in test_df.columns]
    print(f"原始特征数量: {len(feature_choose)}, 可用特征数量: {len(available_features)}")
    
    # 分离特征和标签
    X_train_full = train_df[available_features]
    y_train_full = train_df['price']
    X_test = test_df[available_features]
    
    # 初始化KFold
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    
    # 存储各折预测结果
    oof_preds = np.zeros(len(X_train_full))
    test_preds = np.zeros(len(X_test))
    
    print(f"开始{N_SPLITS}折LightGBM训练，每折最大迭代次数: {MAX_ITERATIONS}")
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_full, y_train_full), 1):
        print(f"\n第{fold}/{N_SPLITS}折训练...")
        
        # 划分训练集和验证集
        X_train, X_val = X_train_full.iloc[train_idx], X_train_full.iloc[val_idx]
        y_train, y_val = y_train_full.iloc[train_idx], y_train_full.iloc[val_idx]
        
        # 构建LightGBM模型，优化参数
        model_lgbm = lgbm.LGBMRegressor(
            n_estimators=MAX_ITERATIONS,
            learning_rate=0.015,
            boosting_type='gbdt',
            objective='regression_l1',
            max_depth=-1,
            num_leaves=63,
            min_child_samples=20,
            feature_fraction=0.85,
            bagging_freq=1,
            bagging_fraction=0.85,
            lambda_l1=0.1,
            lambda_l2=0.2,
            random_state=RANDOM_STATE,
            metric='mae',
            n_jobs=-1
        )
        
        # 训练模型
        model_lgbm.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgbm.early_stopping(100),
                lgbm.log_evaluation(100)
            ]
        )
        
        # 验证集预测
        oof_preds[val_idx] = model_lgbm.predict(X_val)
        
        # 调试：检查X_test的形状和内容
        print(f"调试 - X_test形状: {X_test.shape}, X_test类型: {type(X_test)}")
        if X_test.shape[1] == 0:
            print("错误：X_test没有特征列")
        elif len(X_test.shape) == 1:
            print("错误：X_test是一维的，需要转换为二维")
            X_test_2d = X_test.values.reshape(-1, 1) if hasattr(X_test, 'values') else X_test.reshape(-1, 1)
            test_preds += model_lgbm.predict(X_test_2d) / N_SPLITS
        else:
            test_preds += model_lgbm.predict(X_test) / N_SPLITS
    
    # 计算CV MAE
    cv_mae = mean_absolute_error(y_train_full, oof_preds)
    print(f"\nLightGBM {N_SPLITS}折CV MAE: {cv_mae:.4f}")
    
    # 生成结果
    results = pd.DataFrame({
        'SaleID': test_df['SaleID'],
        'price1': test_preds
    })
    
    return results

# =========================
# 主函数
# =========================
def main():
    """主函数"""
    print("=" * 60)
    print("开始训练优化特征工程的融合模型")
    print("=" * 60)
    
    # 数据路径
    train_file = 'used_car_train_20200313.csv'
    test_file = 'used_car_testB_20200421.csv'
    
    # 数据预处理
    print("数据预处理...")
    train_processed, test_processed = preprocess_data(train_file, test_file)
    
    # 调试：检查预处理后的数据形状
    print(f"调试 - 训练集形状: {train_processed.shape}, 测试集形状: {test_processed.shape}")
    if test_processed.empty:
        print("错误：预处理后的测试集为空")
        # 查看测试集的price列分布
        print(f"调试 - 测试集price列非空数量: {test_processed['price'].notnull().sum()}")
        print(f"调试 - 训练集price列非空数量: {train_processed['price'].notnull().sum()}")
    
    # 目标编码 - 选择重要的分类特征进行目标编码
    print("\n进行目标编码...")
    cat_features_to_encode = ['brand', 'model', 'bodyType', 'fuelType', 'gearbox']
    train_processed, test_processed, target_encoded_features = target_encode(
        train_processed, test_processed, cat_features_to_encode, target_col='price'
    )
    
    print(f"目标编码特征: {target_encoded_features}")
    
    # 训练LightGBM模型
    print("\n训练LightGBM模型...")
    lgbm_results = train_lgbm_model(train_processed, test_processed, target_encoded_features)
    
    # 训练带嵌入层的PyTorch模型
    print("\n训练带嵌入层的PyTorch模型...")
    pytorch_results = train_pytorch_model(train_processed, test_processed, target_encoded_features)
    
    # 模型融合 - 调整权重
    print("\n模型融合...")
    results = pd.merge(lgbm_results, pytorch_results, on='SaleID')
    
    # 根据模型性能动态调整权重（这里使用经验权重）
    results['price'] = results['price1'] * 0.4 + results['price2'] * 0.6
    
    # 生成最终提交文件
    print("\n生成提交文件...")
    final_results = results[['SaleID', 'price']]
    submit_file = 'fusion_pytorch_embedding_v2_submit.csv'
    final_results.to_csv(submit_file, encoding='utf8', index=0)
    
    print(f"\n提交文件已保存: {submit_file}")
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()