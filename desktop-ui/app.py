import sys
import os
import pickle
import numpy as np

#segmentation fault hatası almamak için sklearn'ün bazı alt modüllerini explicit olarak import ediyoruz
import sklearn.linear_model
import sklearn.ensemble
import sklearn.svm
import sklearn.naive_bayes
import sklearn.tree
import sklearn.neighbors
import sklearn.pipeline
import sklearn.feature_extraction.text

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QTextEdit, QPushButton, QMessageBox
)

# --------------------------------------------------
# BASE PATH
# --------------------------------------------------
if getattr(sys, 'frozen', False):
    # Running as compiled executable
    BASE_DIR = os.path.dirname(sys.executable)
    # Handle macOS .app bundle structure if necessary, though sticking models next to binary is easiest for now
    # If inside .app/Contents/MacOS, we might want to look there or in Resources. 
    # For onedir (dist/CryptoAI), sys.executable is inside that dir.
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print(f"DEBUG: BASE_DIR detected as: {BASE_DIR}")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# --------------------------------------------------
# MODEL LOADER
# --------------------------------------------------
def load_model_registry():
    """
    'models' klasöründeki .pkl dosyalarını tarar.
    'vectorizer' içeren dosyaları atlar, çünkü onlar tek başına model değildir.
    """
    registry = {}
    if not os.path.exists(MODEL_DIR):
        return registry

    for filename in sorted(os.listdir(MODEL_DIR)):
        if filename.endswith(".pkl"):
            model_name = os.path.splitext(filename)[0]
            # Skip vectorizer files or helper files not meant to be main models
            if "vectorizer" in model_name:
                continue
            registry[model_name] = os.path.join(MODEL_DIR, filename)
    
    return registry

# --------------------------------------------------
# APP
# --------------------------------------------------
class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Crypto AI")
        self.resize(820, 540)

        self.model_registry = load_model_registry()
        self.loaded_models = {}

        layout = QVBoxLayout()

        # -------- UI SETUP --------
        top = QHBoxLayout()
        top.addWidget(QLabel("Model:"))
        self.model_box = QComboBox()
        if not self.model_registry:
            self.model_box.addItem("No models found in 'models' folder")
            self.model_box.setEnabled(False)
        else:
            self.model_box.addItems(self.model_registry.keys())
        top.addWidget(self.model_box)
        top.addStretch()
        layout.addLayout(top)

        self.text = QTextEdit()
        self.text.setPlaceholderText("Haberleri buraya yapıştır (her satır = 1 haber)")
        layout.addWidget(self.text)
        btn = QPushButton("Predict")
        btn.clicked.connect(self.predict)
        layout.addWidget(btn)
        self.out = QLabel("Sonuç burada görünecek.")
        layout.addWidget(self.out)
        self.setLayout(layout)

    def unwrap_model(self, loaded_object, model_path_origin):
        """
        Yüklenen nesnenin yapısını analiz eder ve standart bir formata dönüştürür.
        """
        # Case 1: Nesne, 'model' ve 'vectorizer' içeren bir sözlük (bundle) ise
        if isinstance(loaded_object, dict):
            # Special handling for TF Bundle
            if loaded_object.get("type") == "dense_nn_tf":
                # Check for referenced files BEFORE importing TF
                model_file = loaded_object.get("model_path")
                vec_file = loaded_object.get("vectorizer_path")
                
                model_full_path = os.path.join(MODEL_DIR, model_file)
                vec_full_path = os.path.join(MODEL_DIR, vec_file)

                if not os.path.exists(model_full_path):
                    # Fail gracefully without crashing
                    raise FileNotFoundError(f"Missing referenced model file: {model_file}")
                if not os.path.exists(vec_full_path):
                    raise FileNotFoundError(f"Missing referenced vectorizer file: {vec_file}")
                
                # Only import TF if files exist
                try:
                    import tensorflow as tf
                    from tensorflow.keras.models import load_model as load_keras_model
                except ImportError:
                     raise ImportError("TensorFlow not installed/available for this model.")

                # Load the vectorizer
                with open(vec_full_path, "rb") as fv:
                    vectorizer = pickle.load(fv)
                
                # Load the keras model
                keras_model = load_keras_model(model_full_path)

                return {
                    "type": "tf_bundle",
                    "vectorizer": vectorizer,
                    "model": keras_model
                }

            # Standard sklearn bundle
            if "model" in loaded_object and "vectorizer" in loaded_object:
                return {
                    "type": "bundle",
                    "vectorizer": loaded_object["vectorizer"],
                    "model": loaded_object["model"]
                }
        
        # Case 2: Nesne doğrudan bir scikit-learn pipeline/model ise
        if hasattr(loaded_object, "predict"):
            return {"type": "pipeline", "model": loaded_object}

        raise ValueError("Unsupported model format in .pkl file.")

    def get_model(self, model_path):
        """
        Modeli önbellekten yükler veya diskten okuyup yapısını analiz eder.
        """
        if model_path in self.loaded_models:
            return self.loaded_models[model_path]

        try:
            with open(model_path, "rb") as f:
                raw_model = pickle.load(f)
            
            # Modeli analiz et ve standart formata getir
            model = self.unwrap_model(raw_model, model_path)
            self.loaded_models[model_path] = model
            return model
        except Exception as e:
            QMessageBox.critical(self, "Model Yükleme Hatası", f"{os.path.basename(model_path)} yüklenemedi:\n{e}")
            return None

    def compute_proba(self, model_obj, text):
        """
        Farklı model yapıları için (pipeline/bundle) güvenli olasılık hesaplar.
        """
        # --- Helper for Sklearn Models ---
        def sklearn_predict(mdl, X_input):
            # 1. Try predict_proba
            if hasattr(mdl, "predict_proba"):
                # Returns shape (n_samples, n_classes), we want probability of class 1 (UP)
                try:
                    return float(mdl.predict_proba(X_input)[0, 1])
                except Exception:
                    pass # Fallback

            # 2. Try decision_function
            if hasattr(mdl, "decision_function"):
                try:
                    score = float(mdl.decision_function(X_input)[0])
                    # Sigmoid for binary classification
                    return 1 / (1 + np.exp(-score))
                except Exception:
                    pass

            # 3. Fallback to predict
            try:
                pred = int(mdl.predict(X_input)[0])
                # Return pseudo-probability
                return 0.99 if pred == 1 else 0.01
            except Exception:
                raise ValueError("Model does not support predict, predict_proba, or decision_function.")

        # --- Case 1: Pipeline ---
        if model_obj["type"] == "pipeline":
            return sklearn_predict(model_obj["model"], [text])

        # --- Case 2: Bundle (Sklearn) ---
        if model_obj["type"] == "bundle":
            vec = model_obj["vectorizer"]
            mdl = model_obj["model"]
            X = vec.transform([text])
            return sklearn_predict(mdl, X)

        # --- Case 3: TF Bundle ---
        if model_obj["type"] == "tf_bundle":
            vec = model_obj["vectorizer"]
            mdl = model_obj["model"]
            X = vec.transform([text]).toarray() # Keras usually expects dense array
            # Assuming output is a probability (sigmoid)
            pred = mdl.predict(X)
            return float(pred[0][0])
            
        raise ValueError(f"Unknown model type: {model_obj.get('type')}")

    def predict(self):
        text_input = self.text.toPlainText().strip()
        if not text_input:
            QMessageBox.warning(self, "Uyarı", "En az 1 haber gir.")
            return

        if not self.model_registry:
            QMessageBox.critical(self, "Hata", "Hiç model bulunamadı.")
            return

        model_name = self.model_box.currentText()
        model_path = self.model_registry[model_name]

        try:
            # get_model artık analiz edilmiş, standart bir sözlük dönecek
            model_object = self.get_model(model_path)
            if model_object is None:
                return 

            proba_up = self.compute_proba(model_object, text_input)

        except Exception as e:
            QMessageBox.critical(self, "Tahmin Hatası", f"Tahmin sırasında bir hata oluştu:\n{e}")
            return

        decision = (
            "UP" if proba_up > 0.55
            else "DOWN" if proba_up < 0.45
            else "NEUTRAL"
        )

        self.out.setText(
            f"Model: {model_name}\n\n"
            f"UP Probability: {proba_up:.3f}\n"
            f"Decision: {decision}"
        )

# --------------------------------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = App()
    w.show()
    sys.exit(app.exec_())