const fileInput = document.getElementById("csvFile");
const button = document.getElementById("forecastBtn");
const statusText = document.getElementById("status");
const dropZone = document.getElementById("dropZone");
const fileName = document.getElementById("fileName");
const usage = document.getElementById("usage");
const forecastTime = document.getElementById("forecastTime");
let selectedFile = null;

function selectFile(file) {
    selectedFile = null;
    usage.textContent = "— kWh";
    forecastTime.textContent = "Awaiting forecast";
    if (!file) {
        fileName.textContent = "No file selected";
        return;
    }
    if (!file.name.toLowerCase().endsWith(".csv")) {
        fileName.textContent = "No file selected";
        statusText.textContent = "Please select a CSV file.";
        return;
    }
    selectedFile = file;
    fileName.textContent = file.name;
    statusText.textContent = "";
}

fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
["dragenter", "dragover"].forEach(eventName => {
    dropZone.addEventListener(eventName, event => {
        event.preventDefault();
        dropZone.classList.add("active");
    });
});
["dragleave", "drop"].forEach(eventName => {
    dropZone.addEventListener(eventName, event => {
        event.preventDefault();
        dropZone.classList.remove("active");
        if (eventName === "drop") selectFile(event.dataTransfer.files[0]);
    });
});

button.addEventListener("click", async () => {
    if (!selectedFile) {
        statusText.textContent = "Please select a CSV file first.";
        return;
    }
    const form = new FormData();
    form.append("file", selectedFile);
    button.disabled = true;
    statusText.textContent = "Running forecast...";
    try {
        const response = await fetch("/predict", { method: "POST", body: form });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(typeof data.detail === "string" ? data.detail : "Forecast failed.");
        }
        usage.textContent = data.predicted_usage_kwh + " kWh";
        forecastTime.textContent = data.forecast_time;
        statusText.textContent = "Forecast complete.";
    } catch (error) {
        statusText.textContent = error.message;
    } finally {
        button.disabled = false;
    }
});

