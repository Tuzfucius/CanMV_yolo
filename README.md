# K230 YOLOv8 Detector Project / K230 YOLOv8 目标检测项目

[English](#english-version) | [中文版](#中文版)

---

## English Version

This project provides a complete workflow for training YOLOv8 models, converting them to `.kmodel` format, and running high-performance hardware-accelerated inference on the Canaan K230 CanMV platform.

### Project Structure
- `CanMV_code/`: MicroPython inference code for K230.
- `model/`: Storage for `.pt`, `.onnx`, and converted `.kmodel` files.
- `test_yolov5/`: Modified scripts for ONNX to Kmodel conversion (supporting classify, detect, and segment).
- `创建数据集/` (Dataset Creation): Scripts for exporting trained models to ONNX.

### 🛠 Fixes and Enhancements to `test_yolov5`
The original `test_yolov5` package had several compatibility issues with modern Python environments (e.g., `nncase` 2.x, `onnx` 1.14+, `Pillow` 10+). We have implemented the following fixes:

1.  **Deprecated API Fixes**:
    - Replaced `onnx.mapping.TENSOR_TYPE_TO_NP_TYPE` with `onnx.helper.tensor_dtype_to_np_dtype`.
    - Replaced `input_shapes` parameter in `onnxsim.simplify` with `overwrite_input_shapes`.
    - Updated `Image.BILINEAR` to `Image.Resampling.BILINEAR` for Pillow 10+ compatibility.
2.  **Naming & Categorization**:
    - Added `--output` argument to `to_kmodel.py` to support custom output paths.
    - Default detection models now output with a `_det.kmodel` suffix to avoid confusion with classification models.
3.  **Pre-processing Configuration**:
    - Ensured `detect/to_kmodel.py` uses the correct YOLO normalization parameters (`mean=[0,0,0], std=[1,1,1]`).

### Usage Workflow

#### 1. Export ONNX
Use `创建数据集/导出onnx.py` to export your YOLOv8 model:
```python
model.export(format="onnx", imgsz=320, simplify=True, opset=12)
```

#### 2. Convert to Kmodel (on PC)
Navigate to the `test_yolov5/detect` directory and run the conversion (using `conda` environment):
```bash
python to_kmodel.py --target k230 --model ../../model/RGB_circle.onnx --dataset ../test --input_width 320 --input_height 320 --ptq_option 0
```
This produces `RGB_circle_det.kmodel`.

#### 3. Inference on K230
1. Copy the `.kmodel` file to the `/data/` directory of your K230 device.
2. Run `CanMV_code/2026-2-11.py`. This script includes:
   - Hardware-accelerated YOLOv8 inference.
   - Real-time FPS display in the top-left corner.
   - Proper resource management with `try...finally`.

---

## 中文版

本项目提供了从 YOLOv8 模型训练、导出、Kmodel 格式转换到在嘉楠 K230 CanMV 平台上进行高性能硬件加速推理的完整流程。

### 项目结构
- `CanMV_code/`: K230 端运行的 MicroPython 推理代码。
- `model/`: 存放 `.pt`、`.onnx` 以及转换后的 `.kmodel` 文件。
- `test_yolov5/`: 修改后的 ONNX 转 Kmodel 脚本包（支持分类、检测、分割）。
- `创建数据集/`: 包含将训练好的模型导出为 ONNX 的脚本。

### 🛠 对 `test_yolov5` 的修复与优化
原始 `test_yolov5` 脚本包在现代 Python 环境（如 `nncase` 2.x, `onnx` 1.14+, `Pillow` 10+）下存在兼容性问题。我们进行了以下修复：

1.  **弃用 API 修复**:
    - 将 `onnx.mapping.TENSOR_TYPE_TO_NP_TYPE` 替换为 `onnx.helper.tensor_dtype_to_np_dtype`。
    - 将 `onnxsim.simplify` 中的 `input_shapes` 参数更新为 `overwrite_input_shapes`。
    - 适配 Pillow 10+，将 `Image.BILINEAR` 更新为 `Image.Resampling.BILINEAR`。
2.  **功能增强**:
    - 为 `to_kmodel.py` 添加了 `--output` 参数，支持自定义输出文件名。
    - 检测模型默认添加 `_det.kmodel` 后缀，以便与分类模型区分。
3.  **预处理配置修正**:
    - 明确 `detect/to_kmodel.py` 使用 YOLO 检测任务专用的归一化参数（`mean=[0,0,0], std=[1,1,1]`）。

### 使用流程

#### 1. 导出 ONNX
使用 `创建数据集/导出onnx.py` 导出模型：
```python
model.export(format="onnx", imgsz=320, simplify=True, opset=12)
```

#### 2. 转换为 Kmodel (PC 端)
进入 `test_yolov5/detect` 目录（注意检测任务必须用 detect 目录下的脚本）：
```bash
python to_kmodel.py --target k230 --model ../../model/RGB_circle.onnx --dataset ../test --input_width 320 --input_height 320 --ptq_option 0
```
转换后生成 `RGB_circle_det.kmodel`。

#### 3. K230 端推理
1. 将 `.kmodel` 文件拷贝至 K230 的 `/data/` 目录。
2. 运行 `CanMV_code/2026-2-11.py`。该脚本包含：
   - 硬件加速的 YOLOv8 推理逻辑。
   - **左上角实时 FPS 显示**。
   - 完善的 `try...finally` 异常处理，确保资源正常释放。

### 参考文献
- [嘉楠官方 K230 CanMV YOLOv5 示例](https://www.kendryte.com/k230_canmv/zh/main/zh/example/ai/YOLO%E5%A4%A7%E4%BD%9C%E6%88%98.html#yolov5)
