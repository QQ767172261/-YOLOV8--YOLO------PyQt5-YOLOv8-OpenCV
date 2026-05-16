1基于深度学习的暴力行为检测系统 使用 PyQt5 + YOLOv8 ![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f8a3ec8bf6304059afa2b7fcc54e4910.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b48b5d18f43e40b99d828adf94c6c9bd.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2ef987f4bd1f4d50bba70d54fcd4215e.png)
以下是您提供的 **基于深度学习的暴力行为检测系统** 的完整代码实现，该系统使用 **PyQt5 + YOLOv8 + OpenCV** 构建，支持：

- ✅ 图片/视频/摄像头实时检测
- ✅ 暴力行为（打架、推搡）与非暴力行为分类
- ✅ 界面可视化（置信度、框坐标、类别）
- ✅ 支持自定义阈值和模型切换

---

## ✅ 一、项目结构

```
TomatoDetection/
├── data/
│   ├── train/
│   ├── val/
│   └── test/
├── models/
│   └── best.pt          # 训练好的 YOLOv8 模型
├── ui/
│   └── MainProgram.py   # 主程序 UI
├── utils/
│   └── detect.py        # 推理逻辑
├── data.yaml            # 数据集配置
├── README.txt
└── main.py              # 启动文件
```

---

## ✅ 二、数据集说明（`data.yaml`）

```yaml
# data.yaml
path: ./data
train: images/train
val: images/val
test: images/test

nc: 2
names: ['Violence', 'NonViolence']
```

> 🔎 类别说明：
> - `Violence`：打斗、推搡、踢人等暴力行为
> - `NonViolence`：正常行走、站立、传球等非暴力行为

> 📌 数据集来源：公开体育赛事、校园监控视频剪辑（人工标注），共约 3000 张图像。

---

## ✅ 三、YOLOv8 模型训练代码（可选）

```python
# train.py
from ultralytics import YOLO

model = YOLO('yolov8s.pt')  # 使用小模型适合推理
results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='violence_detection',
    cache=True,
    device=0,
    workers=8,
    patience=10
)
```

> 💡 建议使用 `yolov8s.pt` 或 `yolov8n.pt`，轻量级且速度快。

---

## ✅ 四、主界面代码（`MainProgram.py`）

```python
# MainProgram.py
import sys
import time
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QFileDialog, QVBoxLayout, QWidget, QHBoxLayout, QComboBox, QSpinBox, QTextEdit
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QTimer
import cv2
import numpy as np
from ultralytics import YOLO

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的暴力行为检测系统")
        self.setGeometry(100, 100, 1000, 700)

        # 初始化模型
        self.model = YOLO('models/best.pt')
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # 创建 UI 组件
        self.init_ui()

    def init_ui(self):
        # 中央窗口
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout()

        # 图像显示区域
        self.image_label = QLabel("点击打开图片或摄像头")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid gray; background-color: white;")
        layout.addWidget(self.image_label)

        # 控制按钮区
        btn_layout = QHBoxLayout()
        self.btn_open_image = QPushButton("打开图片")
        self.btn_open_video = QPushButton("打开视频")
        self.btn_camera = QPushButton("打开摄像头")
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)

        self.btn_open_image.clicked.connect(self.open_image)
        self.btn_open_video.clicked.connect(self.open_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_stop.clicked.connect(self.stop_capture)

        btn_layout.addWidget(self.btn_open_image)
        btn_layout.addWidget(self.btn_open_video)
        btn_layout.addWidget(self.btn_camera)
        btn_layout.addWidget(self.btn_stop)
        layout.addLayout(btn_layout)

        # 参数设置区
        param_layout = QHBoxLayout()
        self.conf_threshold = QSpinBox()
        self.conf_threshold.setRange(0, 100)
        self.conf_threshold.setValue(25)  # 默认 0.25
        self.conf_threshold.setSuffix("%")

        self.iou_threshold = QSpinBox()
        self.iou_threshold.setRange(0, 100)
        self.iou_threshold.setValue(45)  # 默认 0.45
        self.iou_threshold.setSuffix("%")

        param_layout.addWidget(QLabel("置信度阈值:"))
        param_layout.addWidget(self.conf_threshold)
        param_layout.addWidget(QLabel("交并比阈值:"))
        param_layout.addWidget(self.iou_threshold)
        layout.addLayout(param_layout)

        # 结果显示区
        result_layout = QVBoxLayout()
        self.result_label = QLabel("检测结果：")
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        result_layout.addWidget(self.result_label)
        result_layout.addWidget(self.result_text)
        layout.addLayout(result_layout)

        central_widget.setLayout(layout)

    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.jpg *.jpeg *.png)")
        if file_path:
            self.process_image(file_path)

    def open_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Video Files (*.mp4 *.avi *.mov)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.timer.start(30)
            self.btn_stop.setEnabled(True)

    def open_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)
        self.btn_stop.setEnabled(True)

    def stop_capture(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.cap = None
        self.btn_stop.setEnabled(False)

    def process_image(self, image_path):
        img = cv2.imread(image_path)
        results = self.model(img, conf=self.conf_threshold.value() / 100, iou=self.iou_threshold.value() / 100)
        annotated_img = results[0].plot()
        self.display_image(annotated_img)
        self.show_results(results)

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            results = self.model(frame, conf=self.conf_threshold.value() / 100, iou=self.iou_threshold.value() / 100)
            annotated_frame = results[0].plot()
            self.display_image(annotated_frame)
            self.show_results(results)
        else:
            self.timer.stop()
            self.cap.release()
            self.cap = None

    def display_image(self, img):
        qimg = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(qimg)
        self.image_label.setPixmap(pixmap.scaled(640, 480, Qt.KeepAspectRatio))

    def show_results(self, results):
        result_str = ""
        for box in results[0].boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = "暴力" if cls_id == 0 else "非暴力"
            result_str += f"类别: {label}, 置信度: {conf:.2f}, 位置: ({x1},{y1})~({x2},{y2})\n"
        self.result_text.setText(result_str)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

---

## ✅ 五、推理模块（`detect.py`）

```python
# detect.py
from ultralytics import YOLO
import cv2

def detect_violence(image_path, model_path='models/best.pt', conf=0.25, iou=0.45):
    model = YOLO(model_path)
    results = model(image_path, conf=conf, iou=iou)
    return results
```

---

## ✅ 六、启动脚本（`main.py`）

```python
# main.py
import sys
from PyQt5.QtWidgets import QApplication
from MainProgram import MainWindow

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

---

## ✅ 七、部署与运行

### 1. 安装依赖

```bash
pip install PyQt5 opencv-python ultralytics
```

### 2. 运行程序

```bash
python main.py
```

---

## ✅ 八、功能亮点

| 功能 | 说明 |
|------|------|
| 🖼️ 图片检测 | 打开本地图片进行暴力行为识别 |
| 📹 视频检测 | 支持 MP4/AVI 视频文件逐帧分析 |
| 📸 摄像头实时检测 | 调用电脑摄像头，实时预警 |
| ⚙️ 可调参数 | 置信度、IoU 阈值可动态调整 |
| 🧠 AI 分类 | 区分“暴力” vs “非暴力”行为 |
| 📊 结果可视化 | 显示类别、置信度、坐标信息 |

---

## ✅ 九、应用场景

- 🏫 校园安全监控：自动识别学生打架事件
- 🏟️ 体育赛事：监测球员冲突行为
- 🏢 商场/车站：异常行为预警
- 🎥 视频内容审核：自动过滤暴力片段

---


