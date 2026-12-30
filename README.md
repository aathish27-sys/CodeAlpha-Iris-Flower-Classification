# Iris Flower Classification

**CodeAlpha Data Science Internship – Task 1**

## Project Overview

Iris Flower Classification is a Machine Learning project that predicts the species of an Iris flower based on its physical measurements.

The project uses a Random Forest Classifier to classify flowers into three categories: Iris-setosa, Iris-versicolor, and Iris-virginica.

## Dataset

The dataset contains 150 flower observations and four numerical features.

**Input Features:**
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

**Target Variable:**
- Species

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

## Machine Learning Algorithm

Random Forest Classifier.

## Project Workflow

1. Dataset loading and inspection.
2. Data preprocessing.
3. Exploratory Data Analysis (EDA).
4. Data visualisation.
5. Training and testing data splitting.
6. Random Forest model training.
7. Model evaluation.
8. Prediction of new Iris flower species.

## Model Performance

- Training samples: 120
- Testing samples: 30
- Test accuracy in the initial implementation: 90%

## How to Run

Clone the repository:

```bash
git clone https://github.com/aathish27-sys/CodeAlpha-Iris-Flower-Classification.git
```

Navigate to the project directory:

```bash
cd CodeAlpha-Iris-Flower-Classification
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the project:

```bash
python iris_classification.py
```

Enter the four flower measurements when prompted to obtain a species prediction.

## Sample Prediction

**Input:**
- Sepal Length: 5.1
- Sepal Width: 3.5
- Petal Length: 1.4
- Petal Width: 0.2

**Output:** Iris-setosa

## Conclusion

The project demonstrates the application of supervised Machine Learning for multiclass classification. The Random Forest model successfully learns patterns from Iris flower measurements and predicts the corresponding flower species.

---

Developed as part of the CodeAlpha Data Science Internship.
