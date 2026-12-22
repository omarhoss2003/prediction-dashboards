const $ = (id) => document.getElementById(id);
const dark = matchMedia("(prefers-color-scheme: dark)");
let data = null;    // the dataset on screen
let trained = null; // the last trained model
let explored = null;

async function api(path, options) {
  const response = await fetch(path, options);
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(result.error || "Something went wrong. Try again.");
  return result;
}
const post = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

// Runs an action, shows its error if it fails, and blocks its button meanwhile.
async function attempt(action, button) {
  $("error").hidden = true;
  if (button) button.disabled = true;
  try { await action(); } catch (error) {
    $("error").textContent = error.message;
    $("error").hidden = false;
    $("error").scrollIntoView({ block: "nearest" });
  } finally { if (button) button.disabled = false; }
}

const number = (value) => value.toLocaleString("en", { maximumSignificantDigits: 4 });
const percent = (value) => (100 * value).toFixed(1) + "%";
const columnInfo = (name) => data.columns.find((column) => column.name === name);
// Plotly reads tags such as <b> in text, so names from a file are escaped.
const plain = (value) => String(value ?? "missing")
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function fill(select, options, chosen) {
  select.replaceChildren(...options.map(([value, text]) => new Option(text, value)));
  if (chosen !== undefined) select.value = chosen;
}

// ---- charts ----
function colors() {
  const style = getComputedStyle(document.documentElement);
  const read = (name) => style.getPropertyValue(name).trim();
  return { ink: read("--ink"), muted: read("--muted"), line: read("--line"),
           series: read("--series"), surface: read("--surface") };
}
function plot(id, traces, layout) {
  const c = colors();
  const axis = { gridcolor: c.line, zerolinecolor: c.line, automargin: true, color: c.muted };
  Plotly.react(id, traces, {
    paper_bgcolor: c.surface, plot_bgcolor: c.surface, font: { color: c.ink, family: "system-ui, sans-serif" },
    margin: { l: 56, r: 16, t: 20, b: 50 }, showlegend: false, bargap: 0.12, ...layout,
    xaxis: { ...axis, ...layout.xaxis }, yaxis: { ...axis, ...layout.yaxis },
  }, { responsive: true, displayModeBar: false });
}

function drawExplore() {
  if (!explored) return;
  const c = colors();
  const { x, y, rows } = explored;
  const isNumber = (name) => columnInfo(name).kind === "number";
  const read = (name, index) => rows.map((row) => isNumber(name) ? row[index] : plain(row[index]));
  const xs = read(x, 0);
  const title = (name) => ({ title: { text: plain(name) }, type: isNumber(name) ? "linear" : "category" });
  if (!y) {
    plot("explore", [{ type: "histogram", x: xs, marker: { color: c.series }, hovertemplate: "%{x}<br>%{y} rows<extra></extra>" }],
      { xaxis: title(x), yaxis: { title: { text: "Rows" } } });
    return;
  }
  const ys = read(y, x === y ? 0 : 1);
  if (isNumber(x) && isNumber(y)) {
    plot("explore", [{ type: "scatter", mode: "markers", x: xs, y: ys, marker: { color: c.series, size: 8, opacity: 0.6 },
      hovertemplate: "%{x}, %{y}<extra></extra>" }], { xaxis: title(x), yaxis: title(y) });
  } else if (isNumber(x) !== isNumber(y)) {
    plot("explore", [{ type: "box", x: xs, y: ys, orientation: isNumber(y) ? "v" : "h", marker: { color: c.series } }],
      { xaxis: title(x), yaxis: title(y) });
  } else {
    plot("explore", [{ type: "histogram2d", x: xs, y: ys, colorscale: [[0, c.surface], [1, c.series]],
      hovertemplate: "%{x}, %{y}<br>%{z} rows<extra></extra>" }], { xaxis: title(x), yaxis: title(y) });
  }
}

function drawResults() {
  if (!trained) return;
  const c = colors();
  const top = [...trained.importance].reverse();
  const positions = top.map((_, i) => i);
  plot("importance", [{ type: "bar", orientation: "h", x: top.map((d) => d.value), y: positions,
    text: top.map((d) => plain(d.name)), textposition: "none", marker: { color: c.series }, hovertemplate: "%{text}<br>%{x:.3f}<extra></extra>" }],
    { yaxis: { tickvals: positions, ticktext: top.map((d) => plain(d.name.length > 22 ? d.name.slice(0, 21) + "…" : d.name)), showgrid: false },
      xaxis: { title: { text: "Score lost when scrambled" } } });

  if (trained.task === "regression") {
    const { actual, predicted } = trained.scatter;
    const all = [...actual, ...predicted];
    const ends = [Math.min(...all), Math.max(...all)];
    $("fit-title").textContent = "Predicted against actual";
    plot("fit", [
      { type: "scatter", mode: "lines", x: ends, y: ends, line: { color: c.muted, width: 1, dash: "dash" }, hoverinfo: "skip" },
      { type: "scatter", mode: "markers", x: actual, y: predicted, marker: { color: c.series, size: 8, opacity: 0.7 },
        hovertemplate: "Actual %{x:.4~g}<br>Predicted %{y:.4~g}<extra></extra>" },
    ], { xaxis: { title: { text: "Actual (dashed line = perfect)" } }, yaxis: { title: { text: "Predicted" } } });
  } else {
    const { labels, matrix } = trained.confusion;
    const names = labels.map(plain);
    $("fit-title").textContent = "Where it was right and wrong";
    plot("fit", [{ type: "heatmap", x: names, y: names, z: matrix, text: matrix, texttemplate: "%{text}",
      colorscale: [[0, c.surface], [1, c.series]], showscale: false, xgap: 2, ygap: 2,
      hovertemplate: "Actual %{y}<br>Predicted %{x}<br>%{z} rows<extra></extra>" }],
      { xaxis: { title: { text: "Predicted" }, type: "category" }, yaxis: { title: { text: "Actual" }, type: "category", autorange: "reversed" } });
  }
}

// ---- data ----
async function explore() {
  const wanted = data.id, x = $("x").value, y = $("y").value;
  const query = new URLSearchParams([["column", x], ...(y ? [["column", y]] : [])]);
  const result = await api(`/api/datasets/${wanted}/values?${query}`);
  if (data.id !== wanted || $("x").value !== x || $("y").value !== y) return; // a newer choice won
  explored = { x, y, rows: result.rows };
  $("sampled").textContent = result.shown < result.total
    ? `Showing a random ${number(result.shown)} of ${result.total.toLocaleString("en")} rows.` : "";
  drawExplore();
}

async function show(dataset) {
  data = dataset;
  trained = null;
  $("results").hidden = $("predict-section").hidden = true;
  const missing = data.columns.reduce((sum, column) => sum + column.missing, 0);
  $("size").textContent = `${data.rows.toLocaleString("en")} rows, ${data.columns.length} columns, ${missing.toLocaleString("en")} missing values`;
  const names = data.columns.map((column) => [column.name, column.name]);
  fill($("x"), names, data.target);
  fill($("y"), [["", "Count of rows"], ...names], data.columns.find((c) => c.name !== data.target).name);
  fill($("target"), names, data.target);
  await explore();
}

$("dataset").addEventListener("change", () => attempt(async () => show(await api(`/api/datasets/${$("dataset").value}`))));
$("file").addEventListener("change", () => attempt(async () => {
  if (!$("file").files.length) return;
  const body = new FormData();
  body.append("file", $("file").files[0]);
  const dataset = await api("/api/datasets", { method: "POST", body });
  $("dataset").add(new Option(dataset.title, dataset.id, true, true));
  $("file").value = "";
  await show(dataset);
}));
for (const id of ["x", "y"]) $(id).addEventListener("change", () => attempt(explore));

// ---- training and predictions ----
$("train").addEventListener("submit", (event) => {
  event.preventDefault();
  attempt(async () => {
    const wanted = data.id;
    const result = await post("/api/train", { dataset: wanted, target: $("target").value, model: $("model").value });
    if (data.id !== wanted) return;
    trained = result;
    $("metrics").replaceChildren(...trained.metrics.map((metric) => {
      const box = document.createElement("div"), term = document.createElement("dt"), value = document.createElement("dd");
      term.textContent = metric.name;
      value.textContent = metric.format === "percent" ? percent(metric.value) : number(metric.value);
      box.append(term, value);
      return box;
    }));
    $("split").textContent = `${trained.model} trained on ${trained.train_rows} rows and scored on ${trained.test_rows} it had not seen.`;
    $("inputs").replaceChildren(...trained.inputs.map((field) => {
      const label = document.createElement("label");
      let input;
      if (field.kind === "number") {
        input = document.createElement("input");
        input.type = "number"; input.step = "any"; input.required = true;
        input.value = Number(field.default.toPrecision(6));
        input.title = `The data runs from ${number(field.min)} to ${number(field.max)}`;
      } else {
        input = document.createElement("select");
        fill(input, field.options.map((option) => [option, option]), field.default);
      }
      input.name = field.name;
      label.append(field.name, input);
      return label;
    }));
    $("answer").replaceChildren();
    $("results").hidden = $("predict-section").hidden = false;
    drawResults();
  }, event.submitter);
});

$("predict").addEventListener("submit", (event) => {
  event.preventDefault();
  attempt(async () => {
    const inputs = Object.fromEntries([...$("inputs").querySelectorAll("input, select")].map((input) => [input.name, input.value]));
    const model = trained.id, target = trained.target;
    const result = await post("/api/predict", { model, inputs });
    if (trained?.id !== model) return;
    const answer = document.createElement("strong");
    answer.textContent = typeof result.prediction === "number" ? number(result.prediction) : result.prediction;
    $("answer").replaceChildren(`Predicted ${target}: `, answer);
    if (result.chances) {
      const list = document.createElement("ul");
      result.chances.sort((a, b) => b.value - a.value).slice(0, 5).forEach((chance) => {
        const item = document.createElement("li");
        item.textContent = `${chance.label}: ${percent(chance.value)}`;
        list.append(item);
      });
      $("answer").append(list);
    }
  }, event.submitter);
});

dark.addEventListener("change", () => { drawExplore(); drawResults(); });

document.addEventListener("DOMContentLoaded", () => attempt(async () => {
  const list = await api("/api/datasets");
  fill($("dataset"), list.map((item) => [item.id, item.title]));
  await show(await api(`/api/datasets/${list[0].id}`));
}));
