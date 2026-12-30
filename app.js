const $ = (s) => document.querySelector(s);
const ids = ["air_temp", "process_temp", "rpm", "torque", "tool_wear"];
const shown = { air_temp: "v-air", process_temp: "v-process", rpm: "v-rpm", torque: "v-torque", tool_wear: "v-wear" };
let kind = "M";

function values() {
  const out = { type: kind };
  ids.forEach((k) => { out[k] = parseFloat($("#" + k).value); });
  return out;
}

function paintValues() {
  ids.forEach((k) => {
    const v = parseFloat($("#" + k).value);
    $("#" + shown[k]).textContent = k === "rpm" || k === "tool_wear" ? v.toFixed(0) : v.toFixed(1);
  });
}

async function predict() {
  const res = await fetch("/api/predict", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(values())
  });
  const data = await res.json();
  const pct = data.proba * 100;
  $("#pct").textContent = pct.toFixed(1);
  const arc = $("#arc");
  arc.style.strokeDashoffset = String(258 - (258 * Math.min(1, data.proba)) / 1);
  arc.style.stroke = data.level === "danger" ? "var(--red)" : data.level === "warn" ? "var(--amber)" : "var(--mint)";
  const label = $("#label");
  label.textContent = data.label_ar;
  label.className = "label " + data.level;
}

async function meta() {
  const data = await (await fetch("/api/meta")).json();
  const r = data.results;
  $("#s-ap").textContent = r.test_average_precision.toFixed(3);
  $("#s-auc").textContent = r.test_roc_auc.toFixed(3);
  $("#s-rec").textContent = r.recall_at_80pct_precision.toFixed(3);
  $("#s-rows").textContent = r.rows.toLocaleString("en-US");
  const names = { rpm: "سرعة الدوران", temp_diff: "فرق الحرارة", strain: "الإجهاد", power: "القدرة", tool_wear: "تآكل القطعة", air_temp: "حرارة الهواء" };
  const max = Math.max(...r.top_features.map((f) => f.importance));
  $("#bars").innerHTML = r.top_features.map((f) =>
    `<li><span>${names[f.feature] || f.feature}</span><span class="bar"><i style="width:${(f.importance / max * 100).toFixed(0)}%"></i></span><em>${f.importance.toFixed(2)}</em></li>`
  ).join("");
}

async function rows() {
  const data = await (await fetch("/api/rows")).json();
  $("#rows").innerHTML = data.rows.map((r, i) => {
    const cls = r.proba >= 0.5 ? "hi" : r.proba >= 0.15 ? "mid" : "lo";
    return `<tr>
      <td>${String(i + 1).padStart(2, "0")}</td>
      <td>${r.rpm.toFixed(0)}</td>
      <td>${r.torque.toFixed(1)}</td>
      <td>${r.tool_wear.toFixed(0)}</td>
      <td>${r.temp_diff.toFixed(1)}</td>
      <td>${r.power.toFixed(0)}</td>
      <td class="p ${cls}">${(r.proba * 100).toFixed(1)}%</td>
      <td class="${r.failure ? "yes" : "no"}">${r.failure ? "عطل" : "لا"}</td>
    </tr>`;
  }).join("");
}

$("#random").addEventListener("click", async () => {
  const s = await (await fetch("/api/sample")).json();
  ids.forEach((k) => { if (s[k] !== undefined) $("#" + k).value = s[k]; });
  paintValues();
  predict();
});

document.querySelectorAll(".seg button").forEach((b) => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".seg button").forEach((x) => x.classList.remove("on"));
    b.classList.add("on");
    kind = b.dataset.type;
    predict();
  });
});

ids.forEach((k) => $("#" + k).addEventListener("input", () => { paintValues(); predict(); }));

paintValues();
meta();
rows();
predict();
