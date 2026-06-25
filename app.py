import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import gradio as gr
from PIL import Image

# ==========================================
# 1. 核心配置
# ==========================================
CLASS_NAMES = ["adidas", "apple", "cocacola", "nike", "starbucks"] 
NUM_CLASSES = len(CLASS_NAMES)

# 自动选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 读取你的精确绝对路径
# ==========================================
MODEL_PATH = r"C:\Users\Ming\Desktop\大学\人工智能导论\best_logo_model.pth"

print("正在加载Logo识别模型...")
model = models.resnet50(weights=None)  # 不加载预训练权重，用自己的
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, NUM_CLASSES) # 修改为 5 类

try:
    # 使用绝对路径 MODEL_PATH 来读取模型（兼容新旧两种保存格式）
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        saved_acc = checkpoint.get('best_acc', '未知')
        acc_str = f"{saved_acc.item()*100:.2f}%" if torch.is_tensor(saved_acc) else f"{saved_acc*100:.2f}%" if isinstance(saved_acc, float) else str(saved_acc)
        print(f"成功加载模型！正确率: {acc_str}")
    else:
        model.load_state_dict(checkpoint)
        print(f"成功注入模型权重！路径: {MODEL_PATH}")
except FileNotFoundError:
    print(f"报错：在路径 {MODEL_PATH} 下没有找到你的 pth 文件，请检查路径是否复制正确！")

model = model.to(device)
model.eval() # 切换到测试交卷模式

# ==========================================
# 3. 图像预处理（必须和训练时的 val 阶段完全一致）
# ==========================================
transform = transforms.Compose([
    transforms.Resize(256),                  
    transforms.CenterCrop(224),              
    transforms.ToTensor(),                   
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==========================================
# 4. 核心预测逻辑
# ==========================================
def predict_image(input_image):
    if input_image is None:
        return "请先上传一张图片"
    
    img = Image.fromarray(input_image.astype('uint8'), 'RGB')
    img_t = transform(img)
    img_t = torch.unsqueeze(img_t, 0).to(device)
    
    with torch.no_grad():
        outputs = model(img_t)
    
    # 计算概率
    probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    confidence, index = torch.max(probabilities, 0)
    
    class_id = index.item()
    brand_name = CLASS_NAMES[class_id]
    confidence_score = confidence.item() * 100
    
    return f"【系统识别结果】: {brand_name}\n【AI 置信度】: {confidence_score:.2f}%"

# ==========================================
# 5. 简易 Web 界面布局
# ==========================================
demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(label="上传/粘贴/拍摄品牌图片", sources=["upload", "clipboard", "webcam"]),
    outputs=gr.Textbox(label="智能化后端诊断分析结果"),
    title="商标识别系统",
)

if __name__ == "__main__":
    demo.launch(share=False)