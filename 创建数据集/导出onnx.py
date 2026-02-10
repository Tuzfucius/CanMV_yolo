from ultralytics import YOLO

# 加载你训练好的模型
model = YOLO("E:\littleCar2\CanMVProject\model\RGB_circle.pt")

# 导出为 ONNX 格式
# imgsz 必须与你训练时一致（如 320 或 640）
# simplify=True 会自动简化算子，提高兼容性
model.export(format="onnx", imgsz=320, simplify=True, opset=12)