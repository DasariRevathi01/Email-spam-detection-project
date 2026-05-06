const EXAMPLES = {
  spam1: "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
  spam2: "Congratulations! You have won a free iPhone 15 Pro! Click here to claim your prize: www.freegift.com/claim?id=12345. Limited time offer! Act now!",
  ham1: "Hey, just wanted to remind you about our meeting at 3pm today in the conference room. Please bring the project report.",
  ham2: "Are you free Friday evening for dinner? Thinking of trying that new Italian restaurant downtown. Let me know!",
};

const textarea = document.getElementById("message-input");
const charCount = document.getElementById("char-count");
const analyzeBtn = document.getElementById("analyze-btn");
const resultSection = document.getElementById("result-section");
const resultContent = document.getElementById("result-content");

textarea.addEventListener("input", () => {
  charCount.textContent = textarea.value.length;
});

function loadExample(key) {
  textarea.value = EXAMPLES[key] || "";
  charCount.textContent = textarea.value.length;
  textarea.focus();
  textarea.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function analyzeText() {
  const text = textarea.value.trim();
  if (!text) {
    textarea.focus();
    textarea.style.borderColor = "#ef4444";
    setTimeout(() => (textarea.style.borderColor = ""), 1500);
    return;
  }

  setLoading(true);
  hideResult();

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    const data = await response.json();

    if (!response.ok) {
      showError(data.error || "Prediction failed. Please try again.");
      return;
    }

    showResult(data);
  } catch (err) {
    showError("Could not connect to the server. Make sure Flask is running.");
  } finally {
    setLoading(false);
  }
}

function setLoading(loading) {
  const btnContent = analyzeBtn.querySelector(".btn-content");
  const btnLoader = analyzeBtn.querySelector(".btn-loader");
  analyzeBtn.disabled = loading;
  if (loading) {
    btnContent.classList.add("hidden");
    btnLoader.classList.remove("hidden");
  } else {
    btnContent.classList.remove("hidden");
    btnLoader.classList.add("hidden");
  }
}

function hideResult() {
  resultSection.classList.add("hidden");
  resultContent.innerHTML = "";
}

function showResult(data) {
  const isSpam = data.label === "Spam";
  const confidence = data.confidence;
  const spamProb = data.spam_probability;
  const hamProb = (100 - spamProb).toFixed(2);

  const iconSvg = isSpam
    ? `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`
    : `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`;

  const description = isSpam
    ? "This message shows strong indicators of spam — promotional language, suspicious links, or deceptive content."
    : "This message appears to be legitimate. No significant spam indicators were detected.";

  resultContent.innerHTML = `
    <div class="result-box ${isSpam ? "result-spam" : "result-ham"}">
      <div class="result-icon">${iconSvg}</div>
      <div class="result-body">
        <p class="result-label">${isSpam ? "Spam Detected" : "Not Spam"}</p>
        <p class="result-description">${description}</p>
        <div class="confidence-area">
          <div class="confidence-header">
            <span class="confidence-label">Confidence</span>
            <span class="confidence-value">${confidence}%</span>
          </div>
          <div class="progress-track">
            <div class="progress-fill" id="progress-fill" style="width: 0%"></div>
          </div>
          <div class="spam-prob-row">
            <span>Spam probability: ${spamProb}%</span>
            <span>Not spam: ${hamProb}%</span>
          </div>
        </div>
      </div>
    </div>
  `;

  resultSection.classList.remove("hidden");

  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      const fill = document.getElementById("progress-fill");
      if (fill) fill.style.width = `${confidence}%`;
    });
  });

  resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function showError(message) {
  resultContent.innerHTML = `
    <div class="error-box">
      <div class="error-icon">
        <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>
        </svg>
      </div>
      <p class="error-text">${message}</p>
    </div>
  `;
  resultSection.classList.remove("hidden");
}

textarea.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    analyzeText();
  }
});
