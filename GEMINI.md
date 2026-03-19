# Project Overview

This project is a desktop application that predicts Bitcoin price movements based on news headlines. It uses machine learning models to classify news as positive, negative, or neutral, and then makes a prediction about whether the price will go up, down, or stay the same.

The application is built using Python and the PyQt5 library for the user interface. The machine learning models are built using scikit-learn.

The project is divided into three main parts:

*   **`app.py`**: The main entry point for the desktop application.
*   **`daily-predict/`**: Contains the Jupyter notebook and data for building the daily prediction model.
*   **`hourly-predict/`**: Contains the Jupyter notebook and data for building the 3-hourly prediction model.

## Building and Running

### Prerequisites

*   Python 3
*   PyQt5
*   scikit-learn
*   pandas
*   numpy

You can install the required packages using pip:

```bash
pip install PyQt5 scikit-learn pandas numpy
```

### Running the Application

To run the application, execute the following command in the root directory of the project:

```bash
python app.py
```

This will open the main window of the application. You can then enter news headlines into the text box and click the "Predict" button to see the prediction.

### Building the Models

The machine learning models are created using the Jupyter notebooks in the `daily-predict/` and `hourly-predict/` directories. To build the models, you will need to run the notebooks.

**Note:** The notebooks have dependencies on files that are not included in the repository (`haberler.txt`). You will need to obtain this file to run the notebooks.

## Development Conventions

The code is written in Python and follows the PEP 8 style guide. The machine learning models are built using scikit-learn and saved as pickle files. The user interface is built using PyQt5.
