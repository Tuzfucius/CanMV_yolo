from ultralytics import YOLO

# 加载你训练好的模型
model = YOLO("E:\littleCar2\CanMVProject\model\RGB_circle.pt")

# 导出为 ONNX 格式
# imgsz 必须与你训练时一致（如 320 或 640）
# simplify=True 会自动简化算子，提高兼容性
model.export(format="onnx", imgsz=320, simplify=True, opset=12)

# 之后操作：https://www.kendryte.com/k230_canmv/zh/main/zh/example/ai/YOLO%E5%A4%A7%E4%BD%9C%E6%88%98.html



'''
1. E:\littleCar2\CanMVProject\test_yolov5\classify 这个文件夹下进行cmd
2. conda activate low_numpy (依赖包在里面)
3. python to_kmodel.py --target k230 --model E:\littleCar2\CanMVProject\model\RGB_circle.onnx --dataset ../test --input_width 224 --input_height 224 --ptq_option 0

'''