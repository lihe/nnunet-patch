# 代码备份信息

## 📌 备份时间
2025-10-19

## 📦 备份内容
原始 nnUNet 代码（在进行 ROI-based 修改之前）

## 🔖 备份标识
- **Tag**: `v0.1-baseline`
- **Branch**: `backup-original-nnunet`
- **Commit**: `8c4184d` (merge)

## 🔄 如何恢复到此版本

### 方法 1: 使用 Tag（推荐）
```bash
# 查看当前标签
git tag -l

# 恢复到基线版本
git checkout v0.1-baseline

# 如果需要基于此版本创建新分支
git checkout -b my-new-branch v0.1-baseline
```

### 方法 2: 使用备份分支
```bash
# 切换到备份分支
git checkout backup-original-nnunet

# 或者基于备份分支创建新分支
git checkout -b my-roi-modifications backup-original-nnunet
```

### 方法 3: 临时查看备份代码
```bash
# 临时查看某个文件的备份版本
git show v0.1-baseline:path/to/file.py

# 恢复某个文件到备份版本
git checkout v0.1-baseline -- path/to/file.py
```

## 📊 代码库信息
- **总大小**: 16MB
- **Python 文件数**: 196 个
- **主要模块**: preprocessing, training, inference, experiment_planning

## 🚀 后续修改计划
准备实现 ROI-based nnU-Net 优化：
1. 添加 ROI 提取模块 (`nnunetv2/preprocessing/roi_extraction.py`)
2. 创建 ROI 预处理器 (`nnunetv2/preprocessing/preprocessors/roi_preprocessor.py`)
3. 添加 ROI 推理器 (`nnunetv2/inference/roi_predictor.py`)
4. 支持人工交互式定位

## 💡 提示
- 在进行大的修改前，建议基于 `v0.1-baseline` 创建新分支
- 定期提交修改，方便回滚
- 使用有意义的提交信息

## 📝 恢复示例

### 完全回退到备份版本
```bash
# 方案1: 硬重置（会丢失当前所有修改，谨慎使用）
git reset --hard v0.1-baseline

# 方案2: 创建新分支从头开始
git checkout -b roi-implementation-v2 v0.1-baseline
```

### 对比当前版本与备份版本
```bash
# 查看文件差异
git diff v0.1-baseline

# 查看提交差异
git log v0.1-baseline..HEAD

# 查看特定文件的差异
git diff v0.1-baseline -- path/to/file.py
```

---
**备份创建者**: lihe  
**备份说明**: 原始 nnUNet 代码库，基于官方 https://github.com/MIC-DKFZ/nnUNet.git

