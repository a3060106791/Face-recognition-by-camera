
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
import sys
import cv2



class Ui_Form(object):
    def setupUi(self, Form):
        if not Form.objectName():
            Form.setObjectName(u"Form")
        Form.resize(806, 527)
        self.horizontalLayout = QHBoxLayout(Form)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.label = QLabel(Form)
        self.label.setObjectName(u"label")

        self.horizontalLayout.addWidget(self.label)

        self.verticalLayout = QVBoxLayout()
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.pushButton = QPushButton(Form)
        self.pushButton.setObjectName(u"pushButton")

        self.verticalLayout.addWidget(self.pushButton)

        self.pushButton_2 = QPushButton(Form)
        self.pushButton_2.setObjectName(u"pushButton_2")

        self.verticalLayout.addWidget(self.pushButton_2)


        self.horizontalLayout.addLayout(self.verticalLayout)


        self.retranslateUi(Form)

        QMetaObject.connectSlotsByName(Form)
    # setupUi

    def retranslateUi(self, Form):
        Form.setWindowTitle(QCoreApplication.translate("Form", u"Form", None))
        self.label.setText("")
        self.pushButton.setText(QCoreApplication.translate("Form", u"\u5f00\u59cb\u5f55\u5236\u4eba\u8138", None))
        self.pushButton_2.setText(QCoreApplication.translate("Form", u"\u5f00\u59cb\u8bc6\u522b", None))
    # retranslateUi

class CameraWidget(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        # -------------------- 界面 --------------------
        self.setWindowTitle("Camera + OpenCV 人脸识别")
        self.resize(640, 480)
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setMinimumSize(320, 240)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)

        # -------------------- 人脸识别准备 --------------------
        # 载入 Haar 级联文件（OpenCV 自带）
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        # -------------------- 摄像头 --------------------
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.label.setText("无法打开摄像头！")
            return

        # -------------------- 定时器 --------------------
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)        # 30ms ≈ 33 FPS

    # ---------- 每帧更新 ----------
    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        # 转灰度（检测人脸用）
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 检测人脸
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=5, minSize=(80, 80))

        # 在彩色图上画框
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # BGR → RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame.shape
        qimg = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
        self.label.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # ---------- 退出时释放 ----------
    def closeEvent(self, e):
        self.timer.stop()
        self.cap.release()
        super().closeEvent(e)

    # Esc 退出
    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.close()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = CameraWidget()
    w.show()
    sys.exit(app.exec())