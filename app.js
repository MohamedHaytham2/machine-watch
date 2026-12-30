const $ = (s) => document.querySelector(s);
const ids = ["air_temp", "process_temp", "rpm", "torque", "tool_wear"];
const shown = { air_temp: "v-air", process_temp: "v-process", rpm: "v-rpm", torque: "v-torque", tool_wear: "v-wear" };
let kind = "M";

// English is the default; Arabic is a real switch that also mirrors the page to RTL.
const T = {
  en: {
    title: "Machine Watch · condition from sensor readings",
    brand: "Machine Watch",
    tagline: "Machine condition from sensor readings",
    chip: "AI4I 2020 data · UCI",
    sensors_title: "Sensor readings",
    sensors_hint: "Move any slider and the probability updates instantly.",
    air_temp: "Air temperature", process_temp: "Process temperature", rpm: "Rotational speed",
    torque: "Torque", wear: "Tool wear",
    unit_k: "K", unit_rpm: "rpm", unit_torque: "N·m", unit_wear: "min",
    random: "Random real row",
    verdict_title: "Failure probability",
    label_ok: "Healthy: readings in the safe range",
    verdict_small: "The call is at 50%: above that the machine is at risk.",
    stats_title: "The model on data it never saw",
    s_rec: "recall at 80% precision", s_rows: "rows in the data",
    top_features: "Most important readings",
    table_title: "Top 14 riskiest rows from the test set",
    table_hint: "The last column is the truth from the data, not the model's guess.",
    th_speed: "speed", th_torque: "torque", th_wear: "wear", th_diff: "temp diff",
    th_power: "power", th_proba: "probability", th_failure: "actual failure",
    footer: "Rebuilt from an idea, all the code new · UCI AI4I 2020 data · MH©2027",
    failed: "failed", no: "no",
    features: { rpm: "rotational speed", temp_diff: "temperature diff", strain: "strain", power: "power", tool_wear: "tool wear", air_temp: "air temperature" }
  },
  ar: {
    title: "مرصد · متابعة حالة الماكينة",
    brand: "مرصد",
    tagline: "متابعة حالة الماكينة من قراءات الحساسات",
    chip: "بيانات AI4I 2020 · UCI",
    sensors_title: "قراءات الحساسات",
    sensors_hint: "حرّك أي مؤشر، والاحتمال يتحدث فورًا.",
    air_temp: "حرارة الهواء", process_temp: "حرارة العملية", rpm: "سرعة الدوران",
    torque: "العزم", wear: "تآكل القطعة",
    unit_k: "كلفن", unit_rpm: "دورة/د", unit_torque: "نيوتن·م", unit_wear: "دقيقة",
    random: "صف حقيقي عشوائي",
    verdict_title: "احتمال التعطل",
    label_ok: "سليمة: القراءات في المدى الآمن",
    verdict_small: "القرار عند 50%: فوقها تعتبر الماكينة في خطر.",
    stats_title: "الموديل على بيانات لم يرها",
    s_rec: "recall عند دقة 80%", s_rows: "صف في البيانات",
    top_features: "أهم القراءات",
    table_title: "أعلى 14 صف خطرًا من مجموعة الاختبار",
    table_hint: "العمود الأخير هو الحقيقة من البيانات، مش توقع الموديل.",
    th_speed: "سرعة", th_torque: "عزم", th_wear: "تآكل", th_diff: "فرق الحرارة",
    th_power: "القدرة", th_proba: "الاحتمال", th_failure: "عطل فعلي",
    footer: "مشروع من إعادة بناء فكرة، الكود كله جديد · بيانات UCI AI4I 2020 · MH©2027",
    failed: "عطل", no: "لا",
    features: { rpm: "سرعة الدوران", temp_diff: "فرق الحرارة", strain: "الإجهاد", power: "القدرة", tool_wear: "تآكل القطعة", air_temp: "حرارة الهواء" }
  }
};

let lang = "en";
let lastPredict = null;
let lastMeta = null;
let lastRows = null;

function t(key) { return (T[lang] && T[lang][key]) || T.en[key] || key; }

function applyLang(next) {
  lang = next === "ar" ? "ar" : "en";
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.title = t("title");
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (key === "label_ok" && lastPredict) return;
    el.textContent = t(key);
  });
  document.querySelectorAll(".langs button").forEach((b) => {
    b.classList.toggle("on", b.dataset.lang === lang);
  });
  if (lastPredict) paintLabel(lastPredict);
  if (lastMeta) paintMeta(lastMeta);
  if (lastRows) paintRows(lastRows);
}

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

function paintLabel(data) {
  const label = $("#label");
  label.textContent = (lang === "en" ? data.label_en : data.label_ar) || data.label_en || data.label_ar;
  label.className = "label " + data.level;
  label.removeAttribute("data-i18n");
}

async function predict() {
  const res = await fetch("/api/predict", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(values())
  });
  const data = await res.json();
  lastPredict = data;
  const pct = data.proba * 100;
  $("#pct").textContent = pct.toFixed(1);
  const arc = $("#arc");
  arc.style.strokeDashoffset = String(258 - (258 * Math.min(1, data.proba)) / 1);
  arc.style.stroke = data.level === "danger" ? "var(--red)" : data.level === "warn" ? "var(--amber)" : "var(--mint)";
  paintLabel(data);
}

function paintMeta(data) {
  const r = data.results;
  $("#s-ap").textContent = r.test_average_precision.toFixed(3);
  $("#s-auc").textContent = r.test_roc_auc.toFixed(3);
  $("#s-rec").textContent = r.recall_at_80pct_precision.toFixed(3);
  $("#s-rows").textContent = r.rows.toLocaleString("en-US");
  const names = T[lang].features;
  const max = Math.max(...r.top_features.map((f) => f.importance));
  $("#bars").innerHTML = r.top_features.map((f) =>
    `<li><span>${names[f.feature] || f.feature}</span><span class="bar"><i style="width:${(f.importance / max * 100).toFixed(0)}%"></i></span><em>${f.importance.toFixed(2)}</em></li>`
  ).join("");
}

async function meta() {
  const data = await (await fetch("/api/meta")).json();
  lastMeta = data;
  paintMeta(data);
}

function paintRows(data) {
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
      <td class="${r.failure ? "yes" : "no"}">${r.failure ? t("failed") : t("no")}</td>
    </tr>`;
  }).join("");
}

async function rows() {
  const data = await (await fetch("/api/rows")).json();
  lastRows = data;
  paintRows(data);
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

document.querySelectorAll(".langs button").forEach((b) => {
  b.addEventListener("click", () => applyLang(b.dataset.lang));
});

ids.forEach((k) => $("#" + k).addEventListener("input", () => { paintValues(); predict(); }));

applyLang("en");
paintValues();
meta();
rows();
predict();
