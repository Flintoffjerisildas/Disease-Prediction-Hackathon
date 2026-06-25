### 🌟 Welcome to CardioShield AI!

This project is an end-to-end Machine Learning prototype that predicts the risk of heart disease based on patient clinical indicators. It is divided into two distinct components:
1. **The Brain (`train_model.py`):** An offline machine learning script that trains a model on historical patient records and saves its knowledge.
2. **The Face (`app.py`):** An interactive web application built with Streamlit that loads the saved model, lets users input new patient data, and shows the risk prediction in real-time.

Here is a complete breakdown of how everything works from the ground up.

---

### 1. The Dataset (`heart.csv`)
The dataset is a tabular dataset containing clinical features of **1,025 patients**. Each row represents a patient, and columns represent their health metrics.

Here is what the **13 features** mean:
*   **`age`:** Age of the patient (years).
*   **`sex`:** 1 = Male, 0 = Female.
*   **`cp` (Chest Pain Type):** Angina chest pain types ranging from `0` (typical angina symptoms) to `3` (completely asymptomatic).
*   **`trestbps` (Resting Blood Pressure):** Measured in mm Hg. (Normal is typically under 120).
*   **`chol` (Serum Cholesterol):** Measured in mg/dl. (Healthy levels are typically under 200).
*   **`fbs` (Fasting Blood Sugar):** Fasting blood sugar levels. `1` if > 120 mg/dl (indicators of potential diabetes/pre-diabetes), `0` otherwise.
*   **`restecg` (Resting ECG):** Electrocardiograph results at rest (ranges from `0` to `2`).
*   **`thalach` (Max Heart Rate):** The maximum heart rate achieved by the patient during stress testing.
*   **`exang` (Exercise Angina):** Did exercise induce chest pain? `1` = Yes, `0` = No.
*   **`oldpeak` (ST Depression):** ST wave depression segment induced by exercise relative to rest (reflects cardiac stress, measured as a float).
*   **`slope` (ST Slope):** Slope of the peak exercise ST segment (ranges from `0` to `2`).
*   **`ca` (Major Vessels):** Number of major blood vessels (0-4) colored by fluoroscopy.
*   **`thal` (Thalassemia):** A blood disorder score ranging from `0` to `3`.
*   **`target` (The Label):** **`1`** if the patient has heart disease, **`0`** if they do not. This is what we want our model to predict!

---

### 2. How the Brain Works (`train_model.py`)
This script uses **scikit-learn** to train a classification algorithm called **Logistic Regression**. 

```
               [Raw Dataset (heart.csv)]
                          │
            ┌─────────────┴─────────────┐
     [Features (X)]               [Target (y)]
 (age, chol, thalach...)       (target: 1 or 0)
            │                           │
   ┌────────┴────────┐         ┌────────┴────────┐
[80% Train]   [20% Test]    [80% Train]   [20% Test]
    │                           │
    └───────────┬───────────────┘
          [Model Training] ──> Fits weights to X_train and y_train
                │
         [Accuracy Test] ──> Tests on X_test, compares predictions to y_test (79.51% Accuracy)
                │
          [Save Model] ──> Saves trained weights to 'heart_model.pkl'
```

#### Code Breakdown:
1.  **Loading Data:** `pd.read_csv('heart.csv')` reads the dataset into a pandas DataFrame (a table structure).
2.  **Splitting Target:** `X = data.drop(columns=['target'])` separates the diagnostic features from the actual result `y = data['target']`.
3.  **Train/Test Split:** `train_test_split(X, y, test_size=0.2, random_state=42)` reserves 20% of the dataset to evaluate the model's accuracy on patients it hasn't seen during training.
4.  **Logistic Regression:**
    *   Despite its name, **Logistic Regression** is used for *classification* (predicting categories like 0 or 1).
    *   It calculates a weighted sum of the inputs and applies a mathematical function (the *sigmoid function*) to output a probability between `0` (0% risk) and `1` (100% risk).
    *   `model.fit(X_train, y_train)` adjusts the weights of the formula based on our training data.
5.  **Evaluation:** We run the model on `X_test` and compare it with the true answers `y_test`. Our model achieved **79.51% accuracy**, meaning it correctly classifies nearly 8 out of 10 test patients.
6.  **Saving:** `joblib.dump(model, 'heart_model.pkl')` freezes the trained math formula (including the coefficients/weights it learned) and writes it into a binary file so we don't have to retrain the model every time the web page reloads.

---

### 3. How the Web Application Works (`app.py`)
This script uses **Streamlit**, a Python library that allows developers to create beautiful web pages without writing HTML/CSS/JavaScript.

```
       [User Input (Sliders, Dropdowns)]
                       │
        (Translates text options to numbers)
                       │
                       ▼
             [Loads 'heart_model.pkl']
                       │
               [Predict Button]
                       │
      ┌────────────────┴────────────────┐
 [Classifies patient as 1 or 0]   [Calculates Risk %]
      │                                 │
      └────────────────┬────────────────┘
                       ▼
          [Beautiful Result Alerts]
  (Red gradient for High Risk, Green for Low Risk)
```

#### Code Breakdown:
1.  **Page Setup:** `st.set_page_config` sets up the browser tab title and default dark sidebar.
2.  **Custom Styling:** We use `st.markdown("<style>...</style>")` to inject vanilla CSS. This gives the app its premium layout:
    *   Custom font face (`Outfit` from Google Fonts).
    *   Glassmorphic translucent container cards (`backdrop-filter: blur(10px)`).
    *   Coral-to-red gradients for titles, buttons, and alert modules.
    *   Subtle hover transitions on buttons.
3.  **User Inputs:** We use `st.slider` and `st.selectbox` inside three structured columns (`st.columns(3)`).
4.  **Data Translation:** Machine learning models only understand numerical inputs. In `app.py`, we translate user-friendly drop-down options into the numbers expected by the model. For example:
    *   `Male` is translated to `1`, `Female` to `0`.
    *   `Typical Angina` is translated to `0`, `Asymptomatic` to `3`.
5.  **Model Loading:** `joblib.load('heart_model.pkl')` restores the trained model into memory when the page loads.
6.  **Prediction:** When the user clicks **Analyze Cardiac Risk**:
    *   It bundles the input values into a single-row DataFrame.
    *   `model.predict(features)` returns `0` (no heart disease) or `1` (heart disease).
    *   `model.predict_proba(features)` returns the probability percentages (e.g., `[0.85, 0.15]` means 85% chance of healthy, 15% chance of heart disease). We display this percentage so the user sees a spectrum of risk instead of just a binary yes/no.
7.  **Dynamic Rendering:** Based on whether the risk is high or low, Streamlit dynamically renders either a coral-red warning card or a bright-green wellness success card with lifestyle recommendations.

---

### 4. Running the App
To run the web application, Streamlit runs a local web server on your computer. When you run `streamlit run app.py`, it starts a background process that listens to browser requests on port `8501`. Every time you adjust a slider on the web page, the script executes from top to bottom, reads the updated inputs, runs the prediction formula, and displays the result!