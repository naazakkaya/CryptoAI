# New Model Research & Feasibility Report

## 1. Current Status
*   **Data Available:** 
    *   `haberler.txt`: Contains historical news text with timestamps.
    *   `daily-predict/btc.csv`: Contains historical Bitcoin price data.
*   **Environment Constraints:**
    *   `tensorflow`/`keras`: **BROKEN** (Segmentation Fault). Deep Learning models (LSTM, CNN, Transformer) cannot be trained in the current environment without fixing the installation.
    *   `scikit-learn`: **WORKING**.

## 2. Proposed Models for Text + Price Prediction

### A. Dense Neural Network (MLP) - *Feasible & Recommended*
*   **Type:** Multi-Layer Perceptron (Feed-Forward).
*   **Implementation:** `sklearn.neural_network.MLPClassifier`.
*   **Why:** Can model non-linear relationships between text features (words) and market movement better than Logistic Regression.
*   **Compatibility:** Fully compatible with the current Desktop UI (supports `predict_proba`).
*   **Structure:** Input (TF-IDF Vector) -> Hidden Layer(s) (e.g., 128 neurons, ReLU) -> Output (Up/Down).

### B. Gradient Boosting (XGBoost / LightGBM) - *Feasible*
*   **Type:** Ensemble of Decision Trees.
*   **Implementation:** `xgboost` or `sklearn.ensemble.GradientBoostingClassifier`.
*   **Why:** Often achieves State-of-the-Art (SOTA) results on tabular and text-classification tasks (when text is vectorized). Handles overfitting well.
*   **Compatibility:** Can be saved as a standard pickle bundle.

### C. Recurrent Neural Networks (LSTM/GRU) - *Not Feasible (Env Issue)*
*   **Type:** Sequential Deep Learning.
*   **Why:** Ideally best for this task because news affects prices *over time* (sequence matters). A Dense NN treats each day independently.
*   **Constraint:** Requires working TensorFlow or PyTorch.

### D. Transformer (BERT/RoBERTa) - *Not Feasible (Env Issue)*
*   **Type:** Pre-trained NLP models.
*   **Why:** Far superior understanding of news sentiment than TF-IDF.
*   **Constraint:** Requires TensorFlow/PyTorch and significant computational power (GPU).

## 3. Implementation Plan (Dense NN)
We will proceed with **Option A (MLPClassifier)** as it fulfills the user's request for a "Dense NN" while bypassing the broken TensorFlow environment.

**Workflow:**
1.  **Parse** `haberler.txt` (Regex split).
2.  **Load** `btc.csv` and calculate target labels (Next Day Price > Current Price = 1).
3.  **Merge** datasets by Date.
4.  **Vectorize** text using `TfidfVectorizer`.
5.  **Train** `MLPClassifier` (Hidden Layer Sizes: `(100,)`, Activation: `relu`, Solver: `adam`).
6.  **Save** as `desktop-ui/models/dense_mlp_bundle.pkl`.
