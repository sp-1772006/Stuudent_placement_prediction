const API_BASE_URL = "http://127.0.0.1:8000";

const form = document.getElementById("placement-form");
const predictBtn = document.getElementById("predict-btn");
const resetBtn = document.getElementById("reset-btn");
const allowMissingCheckbox = document.getElementById("allow-missing");

const apiStatusBadge = document.getElementById("api-status-badge");
const apiStatusText = document.getElementById("api-status-text");

const emptyCard = document.getElementById("empty-card");
const loadingCard = document.getElementById("loading-card");
const errorCard = document.getElementById("error-card");
const errorTitle = document.getElementById("error-title");
const errorMessage = document.getElementById("error-message");

const resultCard = document.getElementById("result-card");
const resultBadge = document.getElementById("result-badge");
const resultHeading = document.getElementById("result-heading");
const resultMessage = document.getElementById("result-message");
const probabilityBlock = document.getElementById("probability-block");
const probabilityValue = document.getElementById("probability-value");
const probabilityBar = document.getElementById("probability-bar");

const NUMERIC_FIELDS = [
  { name: "IQ", label: "IQ Score", min: 40, max: 200, integer: false },
  { name: "Prev_Sem_Result", label: "Previous Semester Result", min: 0, max: 10, integer: false },
  { name: "CGPA", label: "CGPA", min: 0, max: 11, integer: false },
  { name: "Academic_Performance", label: "Academic Performance", min: 0, max: 10, integer: false },
  { name: "Extra_Curricular_Score", label: "Extra-Curricular Score", min: 0, max: 10, integer: false },
  { name: "Communication_Skills", label: "Communication Skills", min: 0, max: 10, integer: false },
  { name: "Projects_Completed", label: "Projects Completed", min: 0, max: 50, integer: true },
];

const CATEGORICAL_FIELDS = [
  { name: "Internship_Experience", label: "Internship Experience", allowed: ["Yes", "No"] },
];

function setOutputView(activeCard) {
  [emptyCard, loadingCard, errorCard, resultCard].forEach((card) => {
    card.classList.add("hidden");
  });
  activeCard.classList.remove("hidden");
}

function clearFieldErrors() {
  form.querySelectorAll("input, select").forEach((el) => {
    el.classList.remove("input-invalid");
  });
}

function showError(title, message) {
  errorTitle.textContent = title;
  errorMessage.textContent = message;
  setOutputView(errorCard);
}

function showResult(data) {
  const isPlaced = data.prediction === "Yes";

  resultCard.classList.remove("result-yes", "result-no");
  resultCard.classList.add(isPlaced ? "result-yes" : "result-no");

  resultBadge.textContent = isPlaced ? "Likely Placed" : "Needs Improvement";
  resultHeading.textContent = `Prediction: ${data.prediction}`;
  resultMessage.textContent = data.message || "Prediction completed.";

  if (typeof data.placement_probability === "number") {
    const pct = Math.max(0, Math.min(100, data.placement_probability));
    probabilityValue.textContent = `${pct.toFixed(1)}%`;
    probabilityBar.style.width = `${pct}%`;
    probabilityBlock.classList.remove("hidden");
  } else {
    probabilityBlock.classList.add("hidden");
  }

  setOutputView(resultCard);
}

async function checkBackendHealth() {
  apiStatusBadge.className = "status-pill status-checking";
  apiStatusText.textContent = "Checking API...";

  try {
    const response = await fetch(`${API_BASE_URL}/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
    });

    const data = await response.json().catch(() => null);
    if (response.ok && data && data.model_loaded) {
      apiStatusBadge.className = "status-pill status-online";
      apiStatusText.textContent = "API & Model Ready";
    } else {
      apiStatusBadge.className = "status-pill status-offline";
      apiStatusText.textContent = data?.error ? "Model Not Loaded" : "Backend Unavailable";
    }
  } catch {
    apiStatusBadge.className = "status-pill status-offline";
    apiStatusText.textContent = "Backend Offline";
  }
}

function collectAndValidatePayload() {
  clearFieldErrors();
  const allowMissing = allowMissingCheckbox.checked;
  const payload = {};
  const errors = [];

  for (const field of NUMERIC_FIELDS) {
    const inputEl = document.getElementById(field.name);
    const raw = inputEl.value.trim();

    if (raw === "") {
      if (allowMissing) {
        payload[field.name] = null;
        continue;
      }
      inputEl.classList.add("input-invalid");
      errors.push(`${field.label} is required.`);
      continue;
    }

    const num = Number(raw);
    if (!Number.isFinite(num)) {
      inputEl.classList.add("input-invalid");
      errors.push(`${field.label} must be a valid number.`);
      continue;
    }

    if (field.integer && !Number.isInteger(num)) {
      inputEl.classList.add("input-invalid");
      errors.push(`${field.label} must be a whole integer.`);
      continue;
    }

    if (num < field.min || num > field.max) {
      inputEl.classList.add("input-invalid");
      errors.push(`${field.label} must be between ${field.min} and ${field.max}.`);
      continue;
    }

    payload[field.name] = num;
  }

  for (const field of CATEGORICAL_FIELDS) {
    const selectEl = document.getElementById(field.name);
    const raw = selectEl.value.trim();

    if (raw === "") {
      if (allowMissing) {
        payload[field.name] = null;
        continue;
      }
      selectEl.classList.add("input-invalid");
      errors.push(`${field.label} is required.`);
      continue;
    }

    if (!field.allowed.includes(raw)) {
      selectEl.classList.add("input-invalid");
      errors.push(`${field.label} must be one of: ${field.allowed.join(", ")}.`);
      continue;
    }

    payload[field.name] = raw;
  }

  if (errors.length > 0) {
    return { valid: false, errorText: errors.join(" ") };
  }

  return { valid: true, payload };
}

function extractApiErrorMessage(responseBody, statusCode) {
  if (!responseBody) {
    return `Server returned HTTP ${statusCode} with an invalid or empty JSON response.`;
  }
  if (typeof responseBody.message === "string" && responseBody.message.trim()) {
    return responseBody.message;
  }
  if (typeof responseBody.detail === "string" && responseBody.detail.trim()) {
    return responseBody.detail;
  }
  if (Array.isArray(responseBody.detail) && responseBody.detail.length > 0) {
    return responseBody.detail
      .map((item) => item.msg || JSON.stringify(item))
      .join("; ");
  }
  return `Server returned HTTP ${statusCode}.`;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const validation = collectAndValidatePayload();
  if (!validation.valid) {
    showError("Invalid or Missing Input", validation.errorText);
    return;
  }

  predictBtn.disabled = true;
  setOutputView(loadingCard);

  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(validation.payload),
    });

    let responseData;
    try {
      responseData = await response.json();
    } catch {
      showError(
        "Invalid Server Response",
        `Received non-JSON response (HTTP ${response.status}) from the backend.`
      );
      return;
    }

    if (!response.ok) {
      const apiMsg = extractApiErrorMessage(responseData, response.status);
      showError(`API Error (HTTP ${response.status})`, apiMsg);
      return;
    }

    if (!responseData || typeof responseData.prediction !== "string") {
      showError(
        "Unexpected Response Format",
        "The backend responded without a valid prediction field."
      );
      return;
    }

    showResult(responseData);
  } catch (networkError) {
    showError(
      "Backend Server Unreachable",
      `Could not connect to ${API_BASE_URL}. Please ensure the FastAPI backend is running. (${networkError.message})`
    );
  } finally {
    predictBtn.disabled = false;
  }
});

resetBtn.addEventListener("click", () => {
  clearFieldErrors();
  setOutputView(emptyCard);
});

apiStatusBadge.addEventListener("click", checkBackendHealth);

window.addEventListener("DOMContentLoaded", checkBackendHealth);
