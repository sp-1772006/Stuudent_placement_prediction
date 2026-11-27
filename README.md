# Student Placement Prediction System

A full-stack Machine Learning web application built with **FastAPI**, **Scikit-learn**, and **HTML/CSS/JavaScript** that predicts whether a student is likely to get placed using a pre-trained Scikit-learn Pipeline (`placement_model.pkl`).

## Project Structure

```text
Student_Placement_prediction/
├── placement_model.pkl          # Pre-trained Scikit-learn Pipeline (not retrained)
├── backend/
│   ├── main.py                  # FastAPI app, startup model loading, endpoints
│   ├── schemas.py               # Pydantic validation schemas
│   └── requirements.txt         # Python dependencies
├── frontend/
│   ├── index.html               # Web UI structure
│   ├── style.css                # White & blue responsive styling
│   └── script.js                # Fetch API integration & error handling
└── README.md
```

---

## 1. Create and Activate a Virtual Environment

Open a terminal in the project root directory (`Student_Placement_prediction`):

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 2. Install Dependencies

Install only the required backend dependencies:

```bash
pip install -r backend/requirements.txt
```

---

## 3. Start the FastAPI Backend

Run Uvicorn from inside the `backend` folder (or specify `--app-dir backend`):

```bash
cd backend
uvicorn main:app --reload
```

Or from the project root:

```bash
uvicorn main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

You can verify the backend immediately:
- Root check: `http://127.0.0.1:8000/`
- Model health check: `http://127.0.0.1:8000/health`

---

## 4. Open the Frontend Website

In a second terminal (from the project root), serve the `frontend/` directory using Python's built-in HTTP server:

```bash
python -m http.server 5500 --directory frontend
```

Then open your browser to:

`http://127.0.0.1:5500`

*(You can also open `frontend/index.html` directly in a browser, as CORS is enabled on the FastAPI backend.)*

---

## 5. Test the API Using Swagger UI

FastAPI automatically generates interactive Swagger UI documentation:

1. Ensure the backend is running (`http://127.0.0.1:8000`).
2. Open **`http://127.0.0.1:8000/docs`** in your browser.
3. Expand **`POST /predict`** and click **Try it out**.
4. Use a sample payload such as:

```json
{
  "IQ": 112,
  "Prev_Sem_Result": 8.2,
  "CGPA": 8.5,
  "Academic_Performance": 8,
  "Internship_Experience": "Yes",
  "Extra_Curricular_Score": 7,
  "Communication_Skills": 8,
  "Projects_Completed": 4
}
```

5. Click **Execute** to inspect the JSON response (`prediction`, `placement_probability`, and `message`).

---

## 6. How the Saved Pipeline Performs Preprocessing Automatically

`placement_model.pkl` is a complete fitted `sklearn.pipeline.Pipeline` containing two stages:

1. **`preprocess` (`ColumnTransformer`)**:
   - **`cat` Pipeline** for `Internship_Experience` (`"Yes"` / `"No"`):
     - `SimpleImputer(strategy="most_frequent")` fills missing values.
     - `OrdinalEncoder()` converts `"No"` / `"Yes"` to numeric values.
   - **`num` Pipeline** for `IQ`, `Prev_Sem_Result`, `CGPA`, `Academic_Performance`, `Extra_Curricular_Score`, `Communication_Skills`, and `Projects_Completed`:
     - `SimpleImputer(strategy="median")` fills missing numerical values using the medians learned during training.
2. **`model` (`RandomForestClassifier`)**:
   - Consumes the transformed feature array and outputs `"Yes"` or `"No"` via `model.predict()`.

Because all preprocessing is encapsulated inside `placement_model.pkl`, the FastAPI backend never performs manual imputation, encoding, or scaling—it simply converts validated JSON inputs into a raw Pandas `DataFrame` (mapping JSON `null` to `numpy.nan` so `SimpleImputer` handles missing values) and passes it directly to `model.predict()`.

---

## 7. How Frontend, Backend, and ML Model Communicate

1. **User Input (Frontend)**: The user fills out the 8 student profile fields in `frontend/index.html`.
2. **Client Validation & Fetch (`frontend/script.js`)**: On submit, JavaScript prevents page reload, checks numeric/categorical inputs, builds a JSON object, and sends an asynchronous `POST` request to `http://127.0.0.1:8000/predict`.
3. **Request Validation (`backend/schemas.py`)**: FastAPI validates the JSON against `StudentPlacementInput` (rejecting strings like `"eight"`, out-of-range numbers, missing keys, and unknown categories with HTTP `422` messages).
4. **DataFrame & Inference (`backend/main.py`)**: The backend converts the validated object into a 1-row `pandas.DataFrame` and passes it to the pre-loaded `placement_model.pkl` Pipeline.
5. **Response & UI Update**: FastAPI returns JSON (`prediction`, `placement_probability`, `message`), and JavaScript renders the result card (or a clear error card if validation or the network fails).
