// Change this if your FastAPI server runs elsewhere
const API_URL = "http://127.0.0.1:8000/predict";

const form = document.getElementById("form");
const btn = document.getElementById("btn");
const btnText = document.getElementById("btnText");
const result = document.getElementById("result");
const countrySelect = document.getElementById("country");

COUNTRIES.forEach(c => {
  const o = document.createElement("option");
  o.value = o.textContent = c;
  countrySelect.appendChild(o);
});

const INT_FIELDS = ["Age", "Daily_Unlocks"];
const FLOAT_FIELDS = ["Avg_Daily_Usage_Hours", "Study_Hours", "Physical_Activity_Hours", "Sleep_Hours_Per_Night"];

function show(html, cls) {
  result.className = "result " + cls;
  result.innerHTML = html;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!form.reportValidity()) return;

  const payload = Object.fromEntries(new FormData(form).entries());
  INT_FIELDS.forEach(k => payload[k] = parseInt(payload[k], 10));
  FLOAT_FIELDS.forEach(k => payload[k] = parseFloat(payload[k]));

  btn.disabled = true;
  btnText.textContent = "Predicting…";
  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      const msg = Array.isArray(data.detail)
        ? data.detail.map(d => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("<br>")
        : escapeHtml(data.detail || "Request failed");
      show(msg, "err");
    } else {
      showScore(data.predicted_mental_health_score);
    }
  } catch (err) {
    show("Could not reach the API at " + escapeHtml(API_URL) + ". Is the FastAPI server running?", "err");
  } finally {
    btn.disabled = false;
    btnText.textContent = "Predict Score";
  }
});

// Score is on a 0-10 scale; colour and describe it
function showScore(score) {
  const pct = Math.max(0, Math.min(score / 10, 1));
  let color = "#ef4444", text = "Needs attention";
  if (score >= 7) { color = "#22c55e"; text = "Good mental health"; }
  else if (score >= 5) { color = "#f59e0b"; text = "Moderate"; }
  show(`
    <div class="label">Predicted Mental Health Score</div>
    <div class="gauge">
      <svg width="190" height="190" viewBox="0 0 190 190">
        <circle class="track" cx="95" cy="95" r="80"/>
        <circle class="bar" id="bar" cx="95" cy="95" r="80" stroke="${color}"/>
      </svg>
      <div class="num">${score}</div>
    </div>
    <div class="verdict" style="background:${color}26;color:${color}">${text}</div>`, "ok");
  requestAnimationFrame(() => requestAnimationFrame(() => {
    document.getElementById("bar").style.strokeDashoffset = 502 * (1 - pct);
  }));
  result.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
