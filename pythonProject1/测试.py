from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
import sys, cv2, os, numpy as np

DATASET_DIR = 'dataset'
MODEL_FILE  = 'trainer.yml'
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

# --------- 工具函数 ----------
def assure_dirs():
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)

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

# --------- UI ----------
class Ui_Form(object):
    def setupUi(self, Form):
        Form.setObjectName("Form")
        Form.resize(806, 527)
        self.horizontalLayout = QHBoxLayout(Form)

        self.label = QLabel(Form)
        self.label.setObjectName("label")
        self.horizontalLayout.addWidget(self.label)

        self.vbox = QVBoxLayout()
        self.lineEdit = QLineEdit()
        self.lineEdit.setPlaceholderText("输入名字后点录制")
        self.btn_record = QPushButton("开始录制")
        self.btn_train  = QPushButton("训练模型")
        self.btn_recog  = QPushButton("开始识别")
        self.vbox.addWidget(self.lineEdit)
        self.vbox.addWidget(self.btn_record)
        self.vbox.addWidget(self.btn_train)
        self.vbox.addWidget(self.btn_recog)
        self.horizontalLayout.addLayout(self.vbox)

class CameraWidget(QFrame):
    def __init__(self):
        super().__init__()
        self.ui = Ui_Form()
        self.ui.setupUi(self)
        self.setWindowTitle("多人脸录制+识别")

        # 摄像头
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.ui.label.setText("无法打开摄像头")
            return

        # 定时器
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

        # 状态
        self.recording_name = None
        self.rec_count = 0
        self.recording = False
        self.recognizing = False
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        self.label_dict = {}

        # 按钮
        self.ui.btn_record.clicked.connect(self.slot_record)
        self.ui.btn_train.clicked.connect(self.slot_train)
        self.ui.btn_recog.clicked.connect(self.slot_recog)

    # ---------- 帧刷新 ----------
    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret: return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100,100))

        # 录制模式
        if self.recording:
            for (x,y,w,h) in faces:
                roi = gray[y:y+h, x:x+w]
                roi = cv2.resize(roi, (200,200))
                person_dir = os.path.join(DATASET_DIR, self.recording_name)
                os.makedirs(person_dir, exist_ok=True)
                cv2.imwrite(f"{person_dir}/{self.rec_count}.jpg", roi)
                self.rec_count += 1
                if self.rec_count == 30:
                    self.recording = False
                    QMessageBox.information(self, "完成", f"{self.recording_name} 已采集30张")
                    self.ui.btn_record.setText("开始录制")
                    break

        # 识别模式
        if self.recognizing and faces.any():
            for (x,y,w,h) in faces:
                roi = cv2.resize(gray[y:y+h, x:x+w], (200,200))
                id_pred, conf = self.recognizer.predict(roi)
                name = self.label_dict.get(id_pred, "Unknown") if conf < 70 else "Unknown"
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                cv2.putText(frame, name, (x,y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        # 显示
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h,w,ch = rgb.shape
        qimg = QImage(rgb.data, w, h, w*ch, QImage.Format_RGB888)
        self.ui.label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.ui.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # ---------- 槽 ----------
    def slot_record(self):
        name = self.ui.lineEdit.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "先输入名字")
            return
        self.recording_name = name
        self.rec_count = 0
        self.recording = True
        self.recognizing = False
        self.ui.btn_record.setText("录制中...")

    def slot_train(self):
        faces, ids, self.label_dict = get_images_and_labels()
        if len(faces) == 0:
            QMessageBox.warning(self, "提示", "没有样本")
            return
        self.recognizer.train(faces, ids)
        self.recognizer.write(MODEL_FILE)
        np.save("label_dict.npy", self.label_dict)
        QMessageBox.information(self, "完成", "模型训练成功！")

    def slot_recog(self):
        if not os.path.exists(MODEL_FILE):
            QMessageBox.warning(self, "提示", "先训练模型")
            return
        self.recognizer.read(MODEL_FILE)
        self.label_dict = np.load("label_dict.npy", allow_pickle=True).item()
        self.recognizing = not self.recognizing
        self.recording = False
        self.ui.btn_recog.setText("停止识别" if self.recognizing else "开始识别")

    # ---------- 退出 ----------
    def closeEvent(self, e):
        self.timer.stop()
        self.cap.release()

if __name__ == '__main__':
    assure_dirs()
    app = QApplication(sys.argv)
    w = CameraWidget()
    w.show()
    sys.exit(app.exec())