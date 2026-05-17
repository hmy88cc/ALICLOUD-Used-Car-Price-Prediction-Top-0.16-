# -*- coding: utf-8 -*-
"""
基于Fusion model-446.py优化，使用PyTorch实现嵌入层处理分类变量
添加GPU加速，限制迭代次数≤2000，实现5折交叉验证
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
from sklearn.preprocessing import LabelEncoder, StandardScaler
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
    """数据预处理函数，分离数值特征和分类特征"""
    # 加载数据
    train_df = pd.read_csv(train_path, sep=" ")
    test_df = pd.read_csv(test_path, sep=" ")
    
    # 合并数据便于统一处理
    df = pd.concat([train_df, test_df], ignore_index=True)
    
    # 缺失值处理
    df['bodyType'] = df['bodyType'].fillna(-1).astype(int)
    df['model'] = df['model'].fillna(-1).astype(int)
    df['fuelType'] = df['fuelType'].fillna(-1).astype(int)
    df['gearbox'] = df['gearbox'].fillna(-1).astype(int)
    df['notRepairedDamage'] = df['notRepairedDamage'].replace('-', -1).astype(float)
    df['power'] = df['power'].map(lambda x: 600 if x > 600 else x)
    
    # 特征工程
    df['creatDate'] = df['creatDate'].astype(str).str[:4].astype(int)
    df['regDate'] = df['regDate'].astype(str).str[:4].astype(int)
    df['used_year'] = df['creatDate'] - df['regDate']
    df['name_count'] = df.groupby(['name'])['SaleID'].transform('count')
    
    # 分组统计特征
    kk = ['kilometer', 'power']
    t1 = df.groupby(kk[0], as_index=False)[kk[1]].agg({
        f'{kk[0]}_{kk[1]}_count': 'count',
        f'{kk[0]}_{kk[1]}_max': 'max',
        f'{kk[0]}_{kk[1]}_median': 'median',
        f'{kk[0]}_{kk[1]}_min': 'min',
        f'{kk[0]}_{kk[1]}_sum': 'sum',
        f'{kk[0]}_{kk[1]}_std': 'std',
        f'{kk[0]}_{kk[1]}_mean': 'mean'
    })
    df = pd.merge(df, t1, on=kk[0], how='left')
    
    # 分离训练集和测试集
    train_processed = df[df['price'].notnull()].copy()
    test_processed = df[df['price'].isnull()].copy()
    
    return train_processed, test_processed

# =========================
# 特征定义
# =========================
def get_feature_columns():
    """定义数值特征和分类特征"""
    # 分类特征（需要使用嵌入层处理）
    cat_features = [
        'model', 'brand', 'bodyType', 'fuelType', 
        'gearbox', 'notRepairedDamage'
    ]
    
    # 数值特征（需要标准化处理）
    num_features = [
        'kilometer', 'power', 'used_year', 'name_count',
        'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5',
        'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11',
        'v_12', 'v_13', 'v_14',
        'kilometer_power_count', 'kilometer_power_max',
        'kilometer_power_median', 'kilometer_power_min',
        'kilometer_power_sum', 'kilometer_power_std',
        'kilometer_power_mean'
    ]
    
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
        
        # 全连接层
        self.fc1 = nn.Linear(embedding_output_dim + num_feature_size, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout3 = nn.Dropout(0.2)
        
        self.fc4 = nn.Linear(128, 64)
        self.bn4 = nn.BatchNorm1d(64)
        self.dropout4 = nn.Dropout(0.2)
        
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
        
        # 输出层
        x = self.output(x)
        
        return x.squeeze()

# =========================
# 训练带嵌入层的PyTorch模型（5折交叉验证）
# =========================
def train_pytorch_model(train_df, test_df):
    """训练带嵌入层的PyTorch模型，使用5折交叉验证"""
    cat_features, num_features = get_feature_columns()
    
    # 分离特征和标签
    y_train_full = train_df['price'].values
    
    # 分类特征编码
    label_encoders = {}
    cat_feature_sizes = {}
    
    # 编码分类特征
    for feature in cat_features:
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
    cat_features_encoded = [f + '_encoded' for f in cat_features]
    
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
        
        # 数值特征标准化
        num_scaler = StandardScaler()
        X_train_num = num_scaler.fit_transform(train_data[num_features])
        X_val_num = num_scaler.transform(val_data[num_features])
        X_test_num = num_scaler.transform(test_df[num_features])
        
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
        
        train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
        
        # 初始化模型
        model = EmbeddingTabularModel(cat_feature_sizes, len(num_features)).to(device)
        
        # 定义损失函数和优化器
        criterion = nn.L1Loss()  # MAE损失
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
        
        # 训练模型
        best_val_mae = float('inf')
        patience = 20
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
        batch_size = 256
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
def train_lgbm_model(train_df, test_df):
    """训练LightGBM模型，使用5折交叉验证"""
    cat_features, num_features = get_feature_columns()
    
    # 定义特征列表
    feature_choose = cat_features + num_features
    
    # 分离特征和标签
    X_train_full = train_df[feature_choose]
    y_train_full = train_df['price']
    X_test = test_df[feature_choose]
    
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
        
        # 构建LightGBM模型，限制迭代次数
        model_lgbm = lgbm.LGBMRegressor(
            n_estimators=MAX_ITERATIONS,
            learning_rate=0.02,
            boosting_type='gbdt',
            objective='regression_l1',
            max_depth=-1,
            num_leaves=31,
            min_child_samples=20,
            feature_fraction=0.8,
            bagging_freq=1,
            bagging_fraction=0.8,
            lambda_l2=2,
            random_state=RANDOM_STATE,
            metric='mae'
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
        
        # 测试集预测，取平均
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
    print("开始训练带嵌入层的融合模型")
    print("=" * 60)
    
    # 数据路径
    train_file = 'used_car_train_20200313.csv'
    test_file = 'used_car_testB_20200421.csv'
    
    # 数据预处理
    print("数据预处理...")
    train_processed, test_processed = preprocess_data(train_file, test_file)
    
    # 训练LightGBM模型
    print("\n训练LightGBM模型...")
    lgbm_results = train_lgbm_model(train_processed, test_processed)
    
    # 训练带嵌入层的PyTorch模型
    print("\n训练带嵌入层的PyTorch模型...")
    pytorch_results = train_pytorch_model(train_processed, test_processed)
    
    # 模型融合
    print("\n模型融合...")
    results = pd.merge(lgbm_results, pytorch_results, on='SaleID')
    
    # 权重融合（可以根据CV结果调整权重）
    results['price'] = results['price1'] * 0.3 + results['price2'] * 0.7
    
    # 生成最终提交文件
    print("\n生成提交文件...")
    final_results = results[['SaleID', 'price']]
    submit_file = 'fusion_pytorch_embedding_submit.csv'
    final_results.to_csv(submit_file, encoding='utf8', index=0)
    
    print(f"\n提交文件已保存: {submit_file}")
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()