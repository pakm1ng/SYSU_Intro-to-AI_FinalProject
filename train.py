import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
import os

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"当前使用的计算设备: {device}")

DATA_DIR = r"C:\Users\Ming\Desktop\大学\人工智能导论\大作业\dataset"
NUM_CLASSES = 5             # 选择的品牌数量
BATCH_SIZE = 32             # 每次喂给 AI 多少张照片
NUM_EPOCHS = 10             # 总共复习多少遍
LEARNING_RATE = 0.001       # 学习率：AI 每次纠正错误的幅度

# ==========================================
# 1. 数据预处理与读取 
# ==========================================
print("正在读取和预处理照片...")

# 定义训练集和验证集的图片处理方式
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),       # 随机裁剪（数据增强，防止死记硬背）
        transforms.RandomHorizontalFlip(),       # 随机水平翻转
        transforms.ToTensor(),                   # 转换为 AI 能看懂的数字矩阵
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),                  
        transforms.CenterCrop(224),              
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# 【核心功能】：使用 ImageFolder 自动读取文件夹结构！
# 它会自动把 'train/nike' 里的图片打上标签 0，'train/starbucks' 打上标签 1
image_datasets = {
    x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
    for x in ['train', 'val']
}

# DataLoader: 负责把照片打包成 Batch_size 的小车，一批批运给模型
dataloaders = {
    'train': torch.utils.data.DataLoader(image_datasets['train'], batch_size=BATCH_SIZE,
                                         shuffle=True, num_workers=0),
    'val':   torch.utils.data.DataLoader(image_datasets['val'],   batch_size=BATCH_SIZE,
                                         shuffle=False, num_workers=0),
}

dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
class_names = image_datasets['train'].classes
print(f"成功读取类别: {class_names}")
print(f"训练集数量: {dataset_sizes['train']} 张, 验证集数量: {dataset_sizes['val']} 张")

# ==========================================
# 2. 构建模型 (迁移学习)
# ==========================================
print("正在加载 ResNet50 预训练模型...")
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

# 替换掉最后一层（洗脑）：原本输出 1000 类，现在改成你们的 NUM_CLASSES 类
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, NUM_CLASSES)

# 将模型发送到 GPU 或 CPU
model = model.to(device)

# 定义损失函数 (交叉熵损失，专门用于分类任务)
criterion = nn.CrossEntropyLoss()

# 定义优化器 (Adam 是最常用的优化算法)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 2.5. 继承历史最佳成绩（防止低分覆盖高分模型）
# ==========================================
MODEL_PATH = 'best_logo_model.pth'
best_acc = 0.0  # 历史最佳正确率

if os.path.exists(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    # 兼容新旧格式：新版是包含 best_acc 的字典，旧版是裸 state_dict
    if isinstance(checkpoint, dict) and 'best_acc' in checkpoint:
        saved_acc = checkpoint['best_acc']
        best_acc = saved_acc.item() if torch.is_tensor(saved_acc) else saved_acc
        print(f"发现历史最佳模型，正确率: {best_acc:.4f}")
    else:
        model.load_state_dict(checkpoint)
        model.eval()
        corrects = 0
        with torch.no_grad():
            for inputs, labels in dataloaders['val']:
                inputs, labels = inputs.to(device), labels.to(device)
                _, preds = torch.max(model(inputs), 1)
                corrects += torch.sum(preds == labels.data)
        best_acc = (corrects.double() / dataset_sizes['val']).item()
        print(f"发现旧版模型，评估正确率: {best_acc:.4f}")
        # 评估完重建新模型，从头训练
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        model = model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print(f"本次训练必须超越 {best_acc:.4f} 才会覆盖保存")
else:
    print("未发现已有模型，将从零开始训练")

# ==========================================
# 3. 开始喂照片
# ==========================================
print("=== 开始特训 ===")

for epoch in range(NUM_EPOCHS):
    print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
    print('-' * 10)

    # 每个 epoch 包含训练 (train) 和验证 (val) 两个阶段
    for phase in ['train', 'val']:
        if phase == 'train':
            model.train()
        else:
            model.eval()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders[phase]:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()  # 清空之前的错误记录

            # 前向传播 (让模型看图猜品牌)
            # 训练时开启梯度计算，验证时用 torch.no_grad() 省显存
            with torch.set_grad_enabled(phase == 'train'):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)  # 计算猜得有多离谱

            # 只有在训练阶段才打手心纠正错误 (反向传播)
            if phase == 'train':
                loss.backward()
                optimizer.step()

            # 统计这一批的错误率和正确率
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        # 计算这一轮的整体成绩
        epoch_loss = running_loss / dataset_sizes[phase]
        epoch_acc = running_corrects.double() / dataset_sizes[phase]

        print(f'{phase} 阶段 - 错误率(Loss): {epoch_loss:.4f} 正确率(Acc): {epoch_acc:.4f}')

        # 如果这次考试成绩是历史最高，就保存下来
        if phase == 'val' and epoch_acc > best_acc:
            best_acc = epoch_acc
            # 保存模型 + 正确率，下次运行时自动继承，低分不会覆盖
            torch.save({
                'model_state_dict': model.state_dict(),
                'best_acc': epoch_acc,
                'class_names': class_names,
            }, MODEL_PATH)
            print(f"创造新纪录！正确率 {best_acc:.4f}，已保存模型。")

print(f'\n=== 特训结束 ===')
print(f'最高验证集正确率: {best_acc:.4f}')
print('生成 best_logo_model.pth 文件')