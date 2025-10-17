from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
import sys, cv2, os, numpy as np

# =========================================================
# 全局常量
DATASET_DIR = 'dataset'
MODEL_FILE = 'trainer.yml'
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
RTSP_URL = "rtsp://admin:new123456@172.16.2.13:554/stream1"
# =========================================================
# 工具函数
def assure_dirs():
    os.makedirs(DATASET_DIR, exist_ok=True)

def get_images_and_labels():
    faces, ids, label_dict = [], [], {}
    current_id = 0
    for person in os.listdir(DATASET_DIR):
        person_dir = os.path.join(DATASET_DIR, person)
        if not os.path.isdir(person_dir):
            continue
        label_dict[current_id] = person
        for file in os.listdir(person_dir):
            img_path = os.path.join(person_dir, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                ids.append(current_id)
        current_id += 1
    return faces, np.array(ids), label_dict

# =========================================================
# 主窗口
class CameraWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("多人脸录制 + 识别")
        self.resize(900, 600)

        # ---------------- 左侧 QLabel ----------------
        self.label = QLabel()
        self.label.setMinimumSize(640, 480)
        self.label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.label.setStyleSheet("background-color: black;")

        # ---------------- 右侧控件 ----------------
        self.lineEdit = QLineEdit()
        self.lineEdit.setPlaceholderText("输入名字后点录制")

        self.btn_record = QPushButton("开始录制")
        self.btn_startcv = QPushButton("开始浏览")
        self.btn_train  = QPushButton("训练模型")
        self.btn_recog  = QPushButton("开始识别")

        vbox = QVBoxLayout()
        vbox.addWidget(QLabel("名字:"))
        vbox.addWidget(self.lineEdit)
        vbox.addWidget(self.btn_record)
        vbox.addWidget(self.btn_startcv)
        vbox.addWidget(self.btn_train)
        vbox.addWidget(self.btn_recog)
        vbox.addStretch()

        hbox = QHBoxLayout(self)
        hbox.addWidget(self.label, 1)
        hbox.addLayout(vbox)

        # ---------------- OpenCV ----------------
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "错误", "无法打开摄像头")
            sys.exit()

        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()

        # ---------------- 状态 ----------------
        self.recording_name = None
        self.rec_count = 0
        self.recording = False
        self.recognizing = False
        self.label_dict = {}

        # ---------------- 信号 ----------------
        self.btn_record.clicked.connect(self.slot_record)
        self.btn_train.clicked.connect(self.slot_train)
        self.btn_recog.clicked.connect(self.slot_recog)

        # ---------------- 定时器 ----------------
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    # -----------------------------------------------------
    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))

        # 1️⃣ 先把人脸框出来（无论录制/识别）
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # 2️⃣ 录制模式下，把绿框截成灰度图保存
        if self.recording:
            for (x, y, w, h) in faces:
                roi = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
                person_dir = os.path.join(DATASET_DIR, self.recording_name)
                os.makedirs(person_dir, exist_ok=True)
                cv2.imwrite(f"{person_dir}/{self.rec_count}.jpg", roi)
                self.rec_count += 1
                if self.rec_count >= 30:
                    self.recording = False
                    self.btn_record.setText("开始录制")
                    QMessageBox.information(self, "完成", f"{self.recording_name} 已采集30张")
                    break

        # 3️⃣ 识别模式下，在绿框上写名字
        if self.recognizing and len(faces):
            for (x, y, w, h) in faces:
                roi = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
                id_pred, conf = self.recognizer.predict(roi)
                name = self.label_dict.get(id_pred, "Unknown") if conf < 70 else "Unknown"
                cv2.putText(frame, name, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # 4️⃣ 显示到 QLabel
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, w * ch, QImage.Format_RGB888)
        self.label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # -----------------------------------------------------
    def slot_record(self):
        name = self.lineEdit.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请先输入名字")
            return
        self.recording_name = name
        self.rec_count = 0
        self.recording = True
        self.recognizing = False
        self.btn_record.setText("录制中...")

    def slot_train(self):
        assure_dirs()
        faces, ids, self.label_dict = get_images_and_labels()
        if len(faces) == 0:
            QMessageBox.warning(self, "提示", "没有样本可训练")
            return
        self.recognizer.train(faces, ids)
        self.recognizer.write(MODEL_FILE)
        np.save("label_dict.npy", self.label_dict)
        QMessageBox.information(self, "完成", "模型训练成功！")

    def slot_recog(self):
        if not os.path.exists(MODEL_FILE):
            QMessageBox.warning(self, "提示", "请先训练模型")
            return
        self.recognizer.read(MODEL_FILE)
        self.label_dict = np.load("label_dict.npy", allow_pickle=True).item()
        self.recognizing = not self.recognizing
        self.btn_recog.setText("停止识别" if self.recognizing else "开始识别")

    # -----------------------------------------------------
    def closeEvent(self, event):
        self.timer.stop()
        self.cap.release()
        super().closeEvent(event)

# =========================================================
if __name__ == '__main__':
    assure_dirs()
    app = QApplication(sys.argv)
    w = CameraWidget()
    w.show()
    sys.exit(app.exec())