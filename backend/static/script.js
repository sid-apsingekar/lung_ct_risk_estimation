const input = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const loading = document.getElementById("loading");

input.addEventListener("change", () => {
    const file = input.files[0];
    if (!file) return;

    preview.src = URL.createObjectURL(file);
    preview.style.display = "block";
});

function getFormData() {
    if (input.files.length === 0) {
        alert("Please upload an image first");
        return null;
    }
    const fd = new FormData();
    fd.append("image", input.files[0]);
    return fd;
}

function predict() {
    const fd = getFormData();
    if (!fd) return;

    loading.style.display = "block";

    fetch("/predict", { method: "POST", body: fd })
        .then(res => res.json())
        .then(data => {
            loading.style.display = "none";

            const confidence = Math.round(data.cancer_probability * 100);

            document.getElementById("result").innerHTML = `
                <h3>Prediction Result</h3>
                <p><b>Risk Level:</b> ${data.risk_level}</p>
                <p><b>Recommended Action:</b> ${data.recommended_action}</p>
                <p><b>Cancer Probability:</b> ${confidence}%</p>

                <div class="confidence-bar">
                    <div class="confidence-fill" style="width:${confidence}%"></div>
                </div>
            `;
        })
        .catch(() => {
            loading.style.display = "none";
            alert("Prediction failed");
        });
}

function explain() {
    const fd = getFormData();
    if (!fd) return;

    loading.style.display = "block";

    fetch("/explain", { method: "POST", body: fd })
        .then(res => res.json())
        .then(data => {
            loading.style.display = "none";

            document.getElementById("result").innerHTML = `
                <h3>Explanation Result</h3>
                <p><b>Prediction:</b> ${data.prediction}</p>
                <p><b>Confidence:</b> ${Math.round(data.confidence * 100)}%</p>
                <p><b>Risk Level:</b> ${data.risk_level}</p>
            `;

            document.getElementById("gradcam-section").style.display = "block";
            if (data.gradcam_overlay) {
    document.getElementById("gradcam-section").style.display = "block";
    document.getElementById("gradcam-image").src =
        "data:image/png;base64," + data.gradcam_overlay;
} else {
    document.getElementById("gradcam-section").style.display = "none";
}

        })
        .catch(() => {
            loading.style.display = "none";
            alert("Explain failed");
        });
}
