# Bitcoin News Prediction Models Report

## 1. Daily & 3-Hourly Models Analysis

**Question:** Are the `daily predict` and `3 hourly predict` models LSTM?
**Answer:** **No.**

**Details:**
*   **Model Files:** `daily_predict.pkl` and `3_hourly_predict.pkl`
*   **Architecture:** Both are **Logistic Regression** models.
*   **Library:** **Scikit-learn** (`sklearn`).
*   **Structure:** They are saved as Scikit-learn `Pipeline` objects, consisting of:
    1.  `TfidfVectorizer`: Converts text to numerical features.
    2.  `LogisticRegression`: Performs the classification.

## 2. Other Models in `desktop-ui/models`

All other models found in the directory are also **classification models** designed to predict market direction (e.g., UP/DOWN).

### Scikit-learn Models (saved as dictionaries)
The following files are Python dictionaries containing a `model` object and a `vectorizer` object:

*   **`logistic_regression_3h.pkl`**: Standard Logistic Regression.
*   **`naive_bayes_3h.pkl`**: Multinomial Naive Bayes (`MultinomialNB`).
*   **`sgd_3h.pkl`**: Stochastic Gradient Descent Classifier (`SGDClassifier`).
*   **`linear_svm_3h.pkl`**: Linear Support Vector Classification (`LinearSVC`).
*   **`passive_aggressive_3h.pkl`**: Passive Aggressive Classifier (`PassiveAggressiveClassifier`).

### TensorFlow / Keras Model (Bundle)
*   **`dense_nn_bundle.pkl`**: This file contains metadata (`type: dense_nn_tf`) for a Dense Neural Network.
    *   **Status:** **INCOMPLETE / MISSING FILE**.
    *   It points to a file named `dense_nn_model.h5` which **does not exist** in the repository.
    *   It also references `tfidf_vectorizer.pkl` (which exists).
    *   Unless `dense_nn_model.h5` is recovered, this model cannot be loaded.

## 3. Desktop UI Application Update Feasibility

**Question:** Can the `desktop-ui` application be rewritten to select and run all these models?
**Answer:** **Yes, with modifications.**

### Required Changes:

1.  **Dynamic Model Loading:**
    *   Instead of hardcoding `daily_predict.pkl` and `3_hourly_predict.pkl`, the app should scan the `models/` directory for available `.pkl` files.
    *   It needs a **Model Handler** to support different file structures:
        *   **Pipeline Type:** (Current daily/3-hourly) Call directly.
        *   **Dictionary Type:** Extract `model` and `vectorizer`. Transform text -> Predict.
        *   **Bundle Type:** (If fixed) Load Keras model + vectorizer.

2.  **Prediction Logic Adaptation:**
    *   The current app uses `predict_proba()` with custom thresholds (0.45 / 0.55).
    *   **Challenge:** Models like `LinearSVC` and `PassiveAggressiveClassifier` do **not** support `predict_proba()` by default.
    *   **Solution:** The app must check for `predict_proba` capability.
        *   If available: Use existing probability logic.
        *   If unavailable: Use `predict()` (returns class 0/1) or `decision_function()` (distance from hyperplane) to show a simple "UP/DOWN" result without probability confidence.

3.  **Missing File Handling:**
    *   The app should gracefully ignore or gray out `dense_nn_bundle.pkl` if the required `.h5` file is missing.
