import sys
import pickle
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QTextEdit, QPushButton, QMessageBox
)

DAILY_MODEL_PATH = "daily_predict.pkl"
H3_MODEL_PATH    = "3_hourly_predict.pkl"

class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Crypto AI (Daily / 3-Hourly)")
        self.resize(800, 520)

        self.daily_model = self.load_model(DAILY_MODEL_PATH)
        self.h3_model = self.load_model(H3_MODEL_PATH)

        layout = QVBoxLayout()

        top = QHBoxLayout()
        top.addWidget(QLabel("Mode:"))
        self.mode = QComboBox()
        self.mode.addItems(["daily", "3-hourly"])
        top.addWidget(self.mode)
        top.addStretch()
        layout.addLayout(top)

        self.text = QTextEdit()
        self.text.setPlaceholderText("Haberleri buraya yapıştır (her satır 1 haber)")
        layout.addWidget(self.text)

        btn_row = QHBoxLayout()
        self.btn = QPushButton("Predict")
        self.btn.clicked.connect(self.predict)
        btn_row.addStretch()
        btn_row.addWidget(self.btn)
        layout.addLayout(btn_row)

        self.out = QLabel("Sonuç burada görünecek.")
        layout.addWidget(self.out)

        self.setLayout(layout)

    def load_model(self, path):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Model Load Error", f"{path} yüklenemedi:\n{e}")
            raise

    def predict(self):
        lines = [ln.strip() for ln in self.text.toPlainText().split("\n") if ln.strip()]
        if not lines:
            QMessageBox.warning(self, "Uyarı", "Lütfen en az 1 haber satırı gir.")
            return

        doc = " ".join(lines)

        mode = self.mode.currentText()
        model = self.daily_model if mode == "daily" else self.h3_model

        # LogisticRegression: predict_proba var
        proba_up = float(model.predict_proba([doc])[0, 1])
        decision = "UP" if proba_up > 0.55 else "DOWN" if proba_up < 0.45 else "NEUTRAL"

        self.out.setText(
            f"Mode: {mode}\n"
            f"UP probability: {proba_up:.3f}\n"
            f"Decision: {decision}\n"
            f"(Not: Bu karar, eşikler 0.45/0.55 ile veriliyor.)"
        )

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = App()
    w.show()
    sys.exit(app.exec_())




    