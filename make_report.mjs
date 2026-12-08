/** Build the English course report from completed, non-demo experiments. */
import fs from "node:fs/promises";
import { createHash } from "node:crypto";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const workspace = path.dirname(fileURLToPath(import.meta.url));
const runtime = path.join(os.homedir(), ".cache/codex-runtimes/codex-primary-runtime/dependencies");
const modules = process.env.ARTIFACT_TOOL_MODULES || path.join(runtime, "node/node_modules");
process.env.RUNTIME_NODE_MODULES ||= modules;
const skill = process.env.PRESENTATIONS_SKILL_DIR || path.join(
  os.homedir(), ".codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations"
);
const fromFile = file => import(pathToFileURL(file).href);
const { Presentation, PresentationFile } = await fromFile(path.join(
  modules, "@oai/artifact-tool/dist/artifact_tool.mjs"
));
const { default: JSZip } = await fromFile(path.join(modules, "jszip/lib/index.js"));
const { finalizePresentation, makeSpeakerNotesParagraphs } = await fromFile(path.join(
  skill, "container_tools/artifact_tool_utils.mjs"
));
const { defineLayoutSlot, fillLayoutSlot } = await fromFile(path.join(
  skill, "container_tools/native_layout_slots.mjs"
));
const { values: args } = parseArgs({
  options: {
    results: { type: "string", default: "results" },
    supplement: { type: "string", default: "supplement" },
    data: { type: "string", default: "data/btcusdt_1h.csv" },
    output: { type: "string", default: "report/final_project.pptx" },
    name: { type: "string", default: "________________________" },
    "student-id": { type: "string", default: "________________" },
    github: { type: "string", default: "____________________________________" },
  },
});
const { results, supplement, data, output } = Object.fromEntries(
  ["results", "supplement", "data", "output"].map(key => [key, path.resolve(args[key])])
);
const readJSON = async filename => JSON.parse(await fs.readFile(filename, "utf8"));
async function readCSV(filename) {
  const [header, ...lines] = (await fs.readFile(filename, "utf8")).trimEnd().split(/\r?\n/);
  const keys = header.split(",");
  // The experiment CSVs contain numeric values, space-delimited names and ISO dates.
  return lines.map(line => Object.fromEntries(line.split(",").map((value, i) => [keys[i], value])));
}
const priceBytes = await fs.readFile(data);
const audit = await readJSON(data.replace(/\.csv$/i, ".audit.json")).catch(error => {
  if (error.code === "ENOENT") return null;
  throw error;
});
const [meta, summary, metrics, learning, curves, prices, feeSummary, pairedRisk] = await Promise.all([
  readJSON(path.join(results, "metadata.json")),
  ...["summary", "metrics", "learning", "curves"].map(file => readCSV(path.join(results, file + ".csv"))),
  readCSV(data),
  readCSV(path.join(supplement, "fee_summary.csv")),
  readCSV(path.join(supplement, "paired_risk.csv")),
]);
if (meta.demo || prices.length !== meta.rows || createHash("sha256").update(priceBytes).digest("hex") !== meta.sha256) {
  throw new Error("Report requires the same real market CSV used for the experiment.");
}
const methodNames = ["Cash", "Buy & Hold", "Momentum", "DQN", "DDQN", "DDQN risk 5", "DDQN risk 20"];
const labels = ["Cash only", "Buy and hold", "24h momentum", "DQN", "DDQN λ=0", "DDQN λ=5", "DDQN λ=20"];
const short = ["Cash", "Buy & hold", "Momentum", "DQN", "DDQN 0", "DDQN 5", "DDQN 20"];
const colors = ["#818895", "#1E252E", "#8B6531", "#6E51A4", "#1A658E", "#0E7D6A", "#C35A38"];
const rows = methodNames.map(method => summary.find(row => row.method === method));
const formatNumber = new Intl.NumberFormat("en-US");
const num = n => n === "" || n === undefined || n === null ? NaN : Number(n);
const integer = n => formatNumber.format(n);
const pct = (n, digits = 1) => Number.isFinite(n) ? `${(100 * n).toFixed(digits)}%` : "—";
const dec = (n, digits = 2) => Number.isFinite(n) ? n.toFixed(digits) : "—";
const values = metric => rows.map(row => num(row[metric + "_mean"]));
const [returns, mdd] = ["return", "mdd"].map(values);
const date = str => str.slice(0, 10);
const split = meta.split;
const testYear = String(split.test.start).slice(0, 4);
const valYear = String(split.val.start).slice(0, 4);
const trainYears = `${String(split.train.start).slice(0, 4)}–${String(split.train.end).slice(0, 4)}`;
const marketYears = `${date(prices[0].timestamp).slice(0, 4)}–${testYear}`;
const candidates = [3, 4, 5, 6];
const ranked = [...methodNames.keys()].sort((a, b) => returns[b] - returns[a]);
const best = ranked[0];
const bestRL = [...candidates].sort((a, b) => returns[b] - returns[a])[0];
const fee = pct(meta.fee, 2);
const feeLevels = [0, 0.00025, 0.0005, 0.001, 0.002];
const feeLabels = ["0%", "0.025%", "0.05%", "0.10%", "0.20%"];
function feeRow(splitName, method, feeRate = meta.fee) {
  const row = feeSummary.find(row => row.split === splitName && row.method === method && num(row.fee) === feeRate);
  if (!row) throw new Error(`Missing fee replay for ${splitName}, ${method}, ${feeRate}.`);
  return row;
}
function pairedRow(comparison, metric) {
  const row = pairedRisk.find(row => row.split === "test" && row.comparison === comparison
    && row.metric === metric && num(row.fee) === meta.fee);
  if (!row) throw new Error(`Missing test paired analysis for ${comparison}, ${metric}.`);
  return row;
}
const signed = n => `${n < 0 ? "−" : "+"}${Math.abs(n).toFixed(2)}`;
const percentagePoints = (n, digits = 2) => (100 * n).toFixed(digits);
const pairText = row => [num(row.mean), num(row.ci_low), num(row.ci_high)].map(n => signed(100 * n));
const pairCell = row => {
  const [center, low, high] = pairText(row);
  return `${center} [${low}, ${high}]`;
};
const testReplay = methodNames.map(method => feeRow("test", method));
const validationReplay = methodNames.map(method => feeRow("validation", method));
const seedRows = (method, dataset = metrics) => dataset.filter(row => row.method === method);
if (candidates.some(index => seedRows(methodNames[index]).length !== meta.seeds.length) || meta.seeds.length < 3) {
  throw new Error("All four methods need at least three completed runs.");
}
const binanceURL = "https://github.com/binance/binance-public-data";
const datasetTerms = "https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md";
const datasetLicense = "https://creativecommons.org/licenses/by-nc-sa/4.0/";
const dqnPaper = "Mnih et al. (2015), Human-level control through deep reinforcement learning, https://doi.org/10.1038/nature14236";
const ddqnPaper = "van Hasselt, Guez & Silver (2016), Deep Reinforcement Learning with Double Q-learning, https://arxiv.org/abs/1509.06461";
const experimentSource = "Source  Project backtest using Binance Vision BTCUSDT spot data, CC BY-NC-SA 4.0";
const reportDataSource = "results/summary.csv and results/metrics.csv, held-out test only.";
const replaySource = "Source  Frozen-policy replay of Binance Vision BTCUSDT spot data, CC BY-NC-SA 4.0";
const replayDataSource = "supplement/fee_summary.csv, mean by method, split and fee. All policies use the original frozen actions.";
const pairedDataSource = "supplement/paired_risk.csv, 2025 test at 0.10%, paired seed means and two-sided 95% Student-t intervals.";

const W = 1280, H = 720, M = 72;
const P = {
  paper: "#FBFAF7", white: "#FFFFFF", ink: "#18292E", secondary: "#4A6166",
  light: "#D7E2DE", accent: "#006C5B", accentPale: "#E2F1EC",
  dark: "#102B30", bright: "#93DAC3", pale: "#C6DDD9", tawny: "#A44932",
};
const font = "Arial";
const invisible = { fill: "none", width: 0, style: "solid" };
const presentation = Presentation.create({ slideSize: { width: W, height: H } });
const bodyMaster = presentation.masters.add("Project report");
const layout = presentation.layouts.add("Research body");
layout.setParentLayoutId(bodyMaster.id);
const coverMaster = presentation.masters.add("Project cover");
const coverLayout = presentation.layouts.add("Research cover");
coverLayout.setParentLayoutId(coverMaster.id);

const box = (left, top, width, height) => ({ left, top, width, height });
function shape(slide, name, position, fill) {
  return slide.shapes.add({ name, geometry: "rect", position, fill, line: invisible });
}
function style(size, opts = {}) {
  return {
    typeface: font, color: P.ink, fontSize: `${size}pt`, insets: 0,
    wrap: "square", autoFit: "none", alignment: "left", verticalAlignment: "top", ...opts,
  };
}
function text(slide, name, value, position, size, opts = {}) {
  const object = slide.shapes.add({ name, geometry: "textbox", position, fill: "none", line: invisible });
  object.text = value;
  object.text.style = style(size, opts);
  return object;
}
const titleSlot = defineLayoutSlot(layout, {
  name: "Title", type: "title", index: 0, position: box(M, 72, 1136, 60),
  style: style(33, { bold: true, wrap: "none" }),
});
const subSlot = defineLayoutSlot(layout, {
  name: "Subtitle", type: "subtitle", index: 1, position: box(M, 140, 1136, 55),
  style: style(16, { color: P.secondary }),
});
const coverTitle = defineLayoutSlot(coverLayout, {
  name: "Title", type: "title", index: 0, position: box(M, 151, 1120, 214),
  style: style(43, { bold: true, color: P.white }),
});
function notes(slide, cues, sources = []) {
  slide.speakerNotes.text = makeSpeakerNotesParagraphs({ cues, sources });
}
function body(section, title, subtitle, source = "") {
  const slide = presentation.slides.add({ layoutId: layout.id });
  slide.background.fill = P.paper;
  fillLayoutSlot(slide, titleSlot, title);
  fillLayoutSlot(slide, subSlot, subtitle);
  text(slide, "Section", section.toUpperCase(), box(M, 36, 980, 24), 11, { bold: true, color: P.accent });
  shape(slide, "Footer rule", box(M, 664, 1136, 1), P.light);
  if (source) text(slide, "Source", source, box(M, 675, 1050, 18), 9.5, { color: P.secondary, italic: true });
  text(slide, "Page number", String(presentation.slides.items.length).padStart(2, "0"),
    box(1151, 674, 57, 20), 9.5, { color: P.secondary, alignment: "right" });
  return slide;
}
function paragraphs(slide, sections, { x = M, y = 220, w = 520, pitch = 135 } = {}) {
  sections.forEach(([heading, content], index) => {
    const top = y + index * pitch;
    text(slide, "Panel heading", heading, box(x, top, w, 38), 20, { bold: true });
    text(slide, heading + " description", content, box(x, top + 42, w, pitch - 44), 16, { color: P.secondary });
  });
}
function callout(slide, value, bounds) {
  shape(slide, "Callout background", bounds, P.accentPale);
  text(slide, "Key interpretation", value, box(bounds.left + 21, bounds.top + 14, bounds.width - 42, bounds.height - 20),
    17, { color: P.dark, bold: true });
}
function nativeTable(slide, values, widths, { x = M, y = 211, rowHeight = 48, size = 15 } = {}) {
  const width = widths.reduce((a, b) => a + b, 0);
  const table = slide.tables.add({
    rows: values.length, columns: widths.length, left: x, top: y,
    width, height: rowHeight * values.length, values, columnWidths: widths,
  });
  table.styleOptions = { headerRow: false, bandedRows: false };
  table.borders.assign({ style: "solid", fill: P.light, width: 1 });
  values.forEach((row, r) => {
    table.rows[r].height = rowHeight;
    row.forEach((_, c) => {
      const cell = table.getCell(r, c);
      cell.fill = r === 0 ? P.dark : r % 2 === 0 ? P.accentPale : P.white;
      cell.text.style = style(size, {
        color: r === 0 ? P.white : P.ink, bold: r === 0 || c === 0,
        alignment: c === 0 ? "left" : "right", verticalAlignment: "middle",
        insets: { left: 9, right: 9, top: 4, bottom: 4 },
      });
    });
  });
}
const chartSources = {};
const nativeChartSlides = new Set();
const nativeTableSlides = [6, 10, 13, 14, 17, 19];
let chartCount = 0;
const grid = { fill: P.light, style: "solid", width: 1 };
const axisText = { typeface: font, fontSize: "10pt", fill: P.secondary };
function chart(slide, type, bounds, categories, series, source, opts = {}) {
  const { hasLegend = true, numberFormat = "0%", categoryName = "Category", ...other } = opts;
  chartSources[++chartCount] = { source, categoryName };
  nativeChartSlides.add(presentation.slides.items.length);
  slide.charts.add(type, {
    position: bounds, categories, series, hasLegend,
    legend: { position: "top", overlay: false, textStyle: { ...axisText, fontSize: "11pt" } },
    chartFill: P.paper, plotAreaFill: P.paper,
    xAxis: { textStyle: axisText, tickLabelPosition: "low", line: grid },
    yAxis: { textStyle: axisText, numberFormatCode: numberFormat, line: grid, majorGridlines: grid },
    ...other,
  });
}
function seriesLine(name, values, color, numberFormat = "0%", marker = "none") {
  return {
    name, values, valuesFormatCode: numberFormat, fill: color, smooth: false,
    line: { fill: color, style: "solid", width: 2.5 }, marker: { symbol: marker },
  };
}
const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
const quarterlyPrices = new Map();
for (const row of prices) {
  const [year, month] = row.timestamp.split("-");
  quarterlyPrices.set(`${year} Q${Math.ceil(Number(month) / 3)}`, num(row.close));
}
const qp = [...quarterlyPrices];
const steps = [...new Set(learning.map(row => num(row.step)))].sort((a, b) => a - b);
const meanValidation = candidates.map(i => {
  const method = methodNames[i];
  return steps.map(step => mean(seedRows(method, learning).filter(row => num(row.step) === step).map(row => num(row.val_return))));
});
const testEnds = new Map();
const peaks = new Map();
for (const row of curves) {
  const day = date(row.timestamp);
  const marker = `${row.method}:${row.seed}`;
  const equity = num(row.equity);
  const peak = Math.max(peaks.get(marker) ?? 1, equity);
  peaks.set(marker, peak);
  const monthKey = day.slice(0, 7);
  if (!testEnds.has(monthKey)) testEnds.set(monthKey, new Map());
  testEnds.get(monthKey).set(marker, { method: row.method, equity, drawdown: equity / peak - 1 });
}
const months = [...testEnds.keys()].sort();
const trajectory = (measure, initial) => methodNames.map((method, index) => seriesLine(
  short[index],
  [initial, ...months.map(month => mean([...testEnds.get(month).values()].filter(row => row.method === method).map(row => row[measure])))],
  colors[index], measure === "equity" ? "0.00" : "0%"
));
const monthLabels = ["Start", ...months.map(month => new Intl.DateTimeFormat("en", {
  month: "short", timeZone: "UTC",
}).format(new Date(month + "-01T00:00:00Z")))];

// 01 — Cover
{
  const slide = presentation.slides.add({ layoutId: coverLayout.id });
  slide.background.fill = P.dark;
  text(slide, "Course", "REINFORCEMENT LEARNING FINAL PROJECT", box(M, 82, 1100, 30), 13,
    { color: P.bright, bold: true });
  fillLayoutSlot(slide, coverTitle, "Risk-Aware Deep\nReinforcement Learning for\nCryptocurrency Trading");
  text(slide, "Subtitle", `Binance BTCUSDT spot, hourly data from ${marketYears}`,
    box(M, 391, 1100, 42), 21, { color: P.pale });
  shape(slide, "Cover rule", box(M, 451, 1136, 1), "#496B6D");
  text(slide, "Name", `Name   ${args.name}`, box(M, 489, 700, 34), 16, { color: P.white });
  text(slide, "Student ID", `Student ID   ${args["student-id"]}`, box(M, 533, 700, 34), 16, { color: P.white });
  text(slide, "GitHub repository", `GitHub   ${args.github}`, box(M, 577, 1136, 34), 16, { color: P.white });
  notes(slide, ["Introduce the task as an hourly exposure decision. The same data support both policy training and a chronologically separate evaluation."], [binanceURL]);
}

// 02 — Main result
{
  const slide = body("Findings", `${labels[best]} leads on ${testYear} net return`,
    `Seven strategies traded the same held-out BTCUSDT hours under a ${fee} cost per position switch`, experimentSource);
  const entries = [
    [pct(returns[best], 2), labels[best], "Highest cumulative net return"],
    [pct(returns[bestRL], 2), labels[bestRL], "Highest mean return among the RL groups"],
    [pct(mdd[6], 2), labels[6], "Mean maximum drawdown with the larger penalty"],
  ];
  entries.forEach(([value, label, detail], i) => {
    const x = M + i * 388;
    shape(slide, "Metric rule", box(x, 258, 350, 3), i === 0 ? P.accent : P.light);
    text(slide, "Metric value", value, box(x, 287, 350, 86), 49, { bold: true, color: i === 0 ? P.accent : P.ink });
    text(slide, "Strategy", label, box(x, 386, 350, 35), 20, { bold: true });
    text(slide, "Metric definition", detail, box(x, 433, 324, 78), 16, { color: P.secondary });
  });
  callout(slide, "Each RL result averages independent training seeds on the same market path.", box(M, 560, 1136, 60));
  notes(slide, ["Use this ranking as a description of the 2025 test. The uncertainty analysis later in the deck is conditional on that year."], [reportDataSource]);
}

// 03 — Objective
{
  const slide = body("Research design", "Hourly exposure as a sequential decision",
    "The agent learns a target position while accounting for the cost of switching its current exposure");
  paragraphs(slide, [
    ["Trading objective", "Grow net portfolio wealth in a cash-or-BTC spot portfolio."],
    ["Algorithm comparison", "Hold the network and reward fixed while comparing the DQN and Double DQN targets."],
    ["Reward ablation", "Train Double DQN at λ = 0, 5 and 20 to measure changes in return, drawdown and trading frequency."],
  ], { w: 533, pitch: 137 });
  paragraphs(slide, [
    ["Cash only", "Stay in cash and keep equity at its initial value."],
    ["Buy and hold", "Enter long at the first eligible open and keep full exposure."],
    ["Time-series momentum", "Go long when the previous 24 completed hourly log returns sum to a positive value."],
  ], { x: 671, w: 537, pitch: 137 });
  notes(slide, ["Compare three transparent rules to see whether the learned policies justify their added complexity. Past market prices are exogenous in the simulator."], ["Project experiment.py, baseline actions and configured methods."]);
}

// 04 — Data and splits
{
  const slide = body("Data", "BTC price and chronological partitions",
    `${integer(meta.rows)} hourly candles from the Binance spot market. The chart shows quarter-end closes in USDT`,
    "Source  Binance Vision BTCUSDT spot monthly archives, CC BY-NC-SA 4.0");
  chart(slide, "line", box(M, 197, 1136, 333), qp.map(([q]) => q),
    [seriesLine("BTC close (USDT)", qp.map(([, price]) => price), P.accent, "#,##0")],
    "Binance public data, data/btcusdt_1h.csv, quarter-end close in USDT.",
    { numberFormat: "#,##0", hasLegend: false, categoryName: "Quarter" });
  const partitionText = [
    [`Train  ${trainYears}`, split.train.decisions],
    [`Validation  ${valYear}`, split.val.decisions],
    [`Test  ${testYear}`, split.test.decisions],
  ];
  [0, 1, 2].forEach(i => {
    const x = M + i * 388;
    shape(slide, "Chronological partition", box(x, 549, 356, 4), [P.accent, colors[4], colors[6]][i]);
    text(slide, "Partition", partitionText[i][0], box(x, 566, 356, 31), 18, { bold: true });
    text(slide, "Eligible decisions", `${integer(partitionText[i][1])} eligible decisions`, box(x, 607, 356, 27), 13,
      { color: P.secondary });
  });
  notes(slide, ["The last open of each partition closes its last trade interval. A decision is eligible only if its next open is in the same partition."],
    [binanceURL, "results/metadata.json, split. Chart samples the last hourly close of each quarter."]);
}

// 05 — Data safeguards
{
  const slide = body("Data", "Preprocessing uses only completed bars",
    `Hourly timestamps use UTC across the ${marketYears} sample`, "Source  Binance Vision and the project data integrity checks");
  paragraphs(slide, [
    ["Check archive integrity", audit ? `Verify ${audit.archives_verified} monthly ZIP archives against Binance’s SHA-256. Convert both timestamp units to UTC.`
      : "Verify the market data hash against the experiment record. Convert timestamps to UTC."],
    ["Exclude unavailable hours", meta.missing_market_hours
      ? `${meta.missing_market_hours} missing or partial hours fell in training. Rebuild history after gaps without filling prices.`
      : "Check for missing or duplicate timestamps and invalid OHLCV values."],
    ["Build chronological features", "Use completed bars only. The first valid observation requires 25 hours of history."],
  ], { w: 526, pitch: 135 });
  paragraphs(slide, [
    ["Fit on training observations", "Estimate all feature means and standard deviations using eligible training states."],
    ["Freeze transformations", "Apply the same scaler in validation and test. Clip scaled market features to ±10."],
    ["Separate the evaluation periods", "Choose model checkpoints on validation. Each position’s return remains within its own partition."],
  ], { x: 671, w: 537, pitch: 135 });
  notes(slide, ["State uses completed bars only and may include earlier history at a partition boundary. The training scaler uses eligible training states. Rewards settle at the next open within the same partition.",
    ...(meta.missing_market_hours && audit
      ? [`The audit lists ${audit.absent_monthly_timestamps.length} absent hours and ${meta.missing_market_hours - audit.absent_monthly_timestamps.length} partial candles. Validation and test have complete hourly coverage.`] : [])],
    [binanceURL, "download_data.py, data/btcusdt_1h.audit.json, experiment.py and test_env.py."]);
}

// 06 — State and action
{
  const slide = body("Environment", "State, position and target actions",
    "The position variable identifies whether changing exposure will incur a fee at the next execution");
  nativeTable(slide, [
    ["Market or portfolio input", "Count", "Latest observation"],
    ["Hourly log-close return lags", "24", "Last completed bar"],
    ["Rolling return volatility", "1", "24 completed returns"],
    ["Rolling return momentum", "1", "Sum of 24 completed returns"],
    ["Log-transformed BTC volume", "1", "Last completed bar"],
    ["Current position", "1", "Cash or long before order"],
  ], [278, 74, 342], { rowHeight: 53, size: 14 });
  paragraphs(slide, [
    ["Action 0  Cash", "Set BTC exposure to zero."],
    ["Action 1  Long BTC", "Set BTC exposure to 100%."],
    ["Portfolio constraints", "Positions are unlevered and long-only. A repeated action keeps the existing position."],
  ], { x: 817, y: 220, w: 389, pitch: 117 });
  notes(slide, ["Current position is appended after scaling the market features. A long position persists through subsequent actions of 1."], ["experiment.py, feature construction, environment observation and action execution."]);
}

// 07 — Timing
{
  const slide = body("Environment", "The next open determines the holding return",
    "A policy observes the completed history before it selects a target for open t");
  const timeline = [
    ["Through bar t−1", "Observe completed returns, volatility, momentum and volume."],
    ["At open t", `Set the target position. Charge ${fee} of wealth if exposure switches.`],
    ["At open t+1", "Mark portfolio equity and compute the reward for the preceding interval."],
  ];
  for (let i = 0; i < timeline.length; i++) {
    const x = M + i * 388;
    shape(slide, "Timeline rule", box(x, 259, 356, 3), i === 0 ? P.accent : P.light);
    text(slide, "Panel heading", timeline[i][0], box(x, 289, 356, 40), 22, { bold: true });
    text(slide, "Timing detail", timeline[i][1], box(x, 338, 331, 100), 17, { color: P.secondary });
  }
  callout(slide, "Every strategy starts in cash. Final equity is marked at the last open, with no forced sale.", box(M, 522, 1136, 82));
  notes(slide, ["The state excludes all values from bar t. The historical open at t is the assumed execution price. Simulation results depend on this fill assumption."], ["experiment.py, environment step and evaluation."]);
}

// 08 — Reward
{
  const slide = body("Environment", "Downside risk enters the training reward",
    "The loss penalty grows with the square of negative hourly net returns");
  const formulae = [
    ["Wealth multiplier", "Gₜ = (1 − c|aₜ − pₜ|) [1 + aₜ(Oₜ₊₁ / Oₜ − 1)]"],
    ["Net return and equity", "gₜ = Gₜ − 1      Wₜ₊₁ = Wₜ Gₜ"],
    ["Shaped reward", "Rₜ = 100 [ln(Gₜ) − λ min(0, gₜ)²]"],
  ];
  formulae.forEach(([heading, formula], i) => {
    const y = 223 + 105 * i;
    text(slide, "Panel heading", heading, box(M, y, 300, 38), 18, { bold: true });
    text(slide, "Formula", formula, box(383, y - 3, 825, 49), 23, { color: P.accent, bold: true });
    shape(slide, "Formula divider", box(M, y + 61, 1136, 1), P.light);
  });
  text(slide, "Notation", `aₜ is target exposure, pₜ is current exposure, Oₜ is the open price and c is the ${fee} switch fee.`,
    box(M, 563, 1136, 50), 15, { color: P.secondary });
  notes(slide, ["Transaction costs enter the net return before the downside term. Reported test equity compounds only market returns and these costs."], ["experiment.py, TradingEnv.step."]);
}

// 09 — Q-learning
{
  const slide = body("Algorithms", "DQN and Double DQN use different targets",
    "Both estimate one action value for cash and one for long BTC", "Sources  Mnih et al. (2015), van Hasselt, Guez & Silver (2016)");
  paragraphs(slide, [
    ["DQN", "The target network both selects and values the best next action."],
    ["Double DQN", "The online network selects the next action. The target network evaluates that selection."],
    ["Shared network", "The 28 inputs feed ReLU layers of 128 and 64 units, then two action values."],
  ], { w: 529, pitch: 136 });
  text(slide, "DQN target", "y = r + γ(1 − d) maxₐ Qtarget(s′, a)", box(640, 254, 568, 50), 20, { color: P.accent, bold: true });
  text(slide, "Double DQN action", "a* = arg maxₐ Qonline(s′, a)", box(640, 386, 568, 39), 20, { color: P.accent, bold: true });
  text(slide, "Double DQN target", "y = r + γ(1 − d) Qtarget(s′, a*)", box(640, 426, 568, 39), 20, { color: P.accent, bold: true });
  text(slide, "Terminal flag", "d = 1 at a terminal transition", box(640, 542, 568, 36), 15, { color: P.secondary });
  notes(slide, ["The split between selection and evaluation can reduce overestimation. The experiment compares the resulting policies and does not estimate Q-value bias directly."], [dqnPaper, ddqnPaper, "experiment.py, QNet and Bellman target."]);
}

// 10 — Training
{
  const slide = body("Experiments", "Four configurations share the training budget",
    `${integer(meta.steps)} environment transitions per run × ${meta.seeds.length} seeds × 4 configurations`);
  nativeTable(slide, [
    ["Configuration", "Q target", "Downside λ"],
    ["DQN", "DQN", "0"],
    ["Double DQN", "Double", "0"],
    ["Risk-aware Double DQN", "Double", "5"],
    ["Risk-aware Double DQN", "Double", "20"],
  ], [333, 142, 151], { y: 221, rowHeight: 61 });
  paragraphs(slide, [
    ["Optimization", `Adam at ${meta.lr}, γ = 0.99, Huber loss and minibatches of 64. Replay capacity is 50,000 transitions.`],
    ["Exploration and target sync", "ε falls from 1.0 to 0.05 over 70% of training. Sync the target every 500 environment steps."],
    ["Checkpoint selection", `Select the highest shaped reward on ${valYear}. Evaluate the resulting greedy policy on ${testYear}.`],
  ], { x: 745, y: 220, w: 463, pitch: 132 });
  text(slide, "Runtime details", `Seeds ${meta.seeds.join(", ")}. PyTorch ${meta.torch} on ${String(meta.device).toUpperCase()}.`,
    box(M, 554, 650, 36), 14, { color: P.secondary });
  notes(slide, ["The trainer samples contiguous windows of up to 512 hours from the training period. It updates the online network every four environment steps after replay warm-up. Time-limit truncations bootstrap when the next training state exists."],
    ["experiment.py and results/metadata.json, training configuration."]);
}

// 11 — Metrics
{
  const slide = body("Experiments", "Five metrics describe return, risk and trading",
    "Return metrics use test portfolio gains after transaction costs");
  paragraphs(slide, [
    ["Cumulative return", "Final equity divided by initial equity, minus one."],
    ["Annualized Sharpe ratio", "Mean hourly return divided by its sample standard deviation, then scaled by √8,760. The risk-free rate is zero."],
    ["Maximum drawdown", "Largest decline from a running equity peak, including initial equity."],
  ], { w: 542, pitch: 137 });
  paragraphs(slide, [
    ["Annualized volatility", "Sample standard deviation of hourly net returns, scaled by √8,760."],
    ["Hourly turnover", "Mean absolute change in target exposure. A full switch contributes one."],
    ["Across training seeds", "Report the mean, sample standard deviation and two-sided 95% Student-t interval for each RL group."],
  ], { x: 670, w: 538, pitch: 137 });
  notes(slide, ["The intervals use independent seeds on a shared historical test period. Cash has zero volatility, so its Sharpe ratio is undefined. Deterministic baselines have one trajectory each."],
    ["experiment.py, metrics and summarization.", reportDataSource]);
}

// 12 — Learning
{
  const negative = learning.filter(row => num(row.val_return) < 0).length;
  const early = metrics.filter(row => Number.isFinite(num(row.best_step)) && num(row.best_step) < meta.steps).length;
  const slide = body("Results", "Validation returns stay below cash",
    `Mean cumulative net return across ${meta.seeds.length} seeds, evaluated every ${integer(meta.validation_interval)} steps on the full ${valYear} validation split`, experimentSource);
  const lines = candidates.map((index, i) => seriesLine(labels[index], meanValidation[i], colors[index], "0%", "circle"));
  chart(slide, "line", box(M, 208, 1136, 365), steps.map(s => integer(s)), lines,
    "results/learning.csv, val_return averaged across seeds at each environment step.", { categoryName: "Environment steps" });
  text(slide, "Chart explanation", `${negative} of ${learning.length} evaluations were negative. ${early} of ${candidates.length * meta.seeds.length} selected checkpoints came before the last step. The curves leave convergence unresolved.`,
    box(M, 596, 1136, 55), 14, { color: P.secondary });
  notes(slide, ["Cash returned 0% on this validation window. A training budget of 30,000 steps gave five validation checkpoints per run.",
    "The plotted return is comparable across λ values. Each run selected its own shaped validation reward optimum. Re-ranking the logged candidates by validation net return picks the same weights. Training reward can drift with the exploration rate and sampled windows."],
    ["results/learning.csv and results/figures/learning.png."]);
}

// 13 — Validation diagnosis
{
  const slide = body("Results", "Fees erased pre-fee gains on validation",
    `Frozen actions on ${valYear} validation. RL rows average the selected checkpoints across three seeds`, replaySource);
  nativeTable(slide, [
    ["Strategy", "Pre-fee return", "Fee drag (pp)", `Net at ${fee}`, "Position switches"],
    ...validationReplay.map((row, i) => [labels[i], pct(num(row.gross_return_mean), 2),
      percentagePoints(num(row.fee_drag_mean)), pct(num(row.net_return_mean), 2), dec(num(row.switches_mean), 1)]),
  ], [238, 207, 196, 210, 285], { y: 209, rowHeight: 42, size: 15 });
  text(slide, "Validation interpretation", "All four RL group means trailed buy and hold before fees and fell below cash at 10 bps.",
    box(M, 566, 1136, 56), 15, { color: P.secondary });
  notes(slide, ["The same action sequence prices all fee levels. Fee drag is gross compounded return minus net compounded return, in percentage points. Position switches include entry from cash.",
    "The exposure-scaled market contribution and the remaining timing component of gross log return are both positive at the group level. A positive timing component in this one development window does not establish persistent timing skill.",
    "The attribution covers the selected weights, which were chosen using this validation year. The remaining checkpoint evaluations are available as net scores only. The fee replay measures the direct accounting effect and cannot evaluate networks retrained for lower costs."], [replayDataSource]);
}

// 14 — Scorecard
{
  const slide = body("Results", "Held-out performance and seed uncertainty",
    "Table entries are mean ± 95% interval half-width for RL and single-run values for deterministic baselines", experimentSource);
  function interval(row, key, format) {
    const center = format(num(row[key + "_mean"]));
    const half = num(row[key + "_ci"]);
    return Number.isFinite(half) ? `${center} ± ${format(half)}` : center;
  }
  const columns = [
    ["return", n => pct(n, 1)], ["sharpe", n => dec(n, 2)], ["mdd", n => pct(n, 1)],
    ["volatility", n => pct(n, 1)], ["turnover", n => pct(n, 2)],
  ];
  nativeTable(slide, [
    ["Strategy", "Net return", "Ann. Sharpe", "Max drawdown", "Ann. volatility", "Turnover / hour"],
    ...rows.map((row, i) => [labels[i], ...columns.map(([key, f]) => interval(row, key, f))]),
  ], [206, 187, 167, 192, 185, 199], { y: 207, rowHeight: 48, size: 13.5 });
  text(slide, "Uncertainty note", "Intervals use three seeds on one test path. The t approximation can extend past feasible metric bounds. Cash Sharpe is undefined.",
    box(M, 608, 1136, 40), 13, { color: P.secondary });
  notes(slide, ["For three seeds, the 95% Student-t multiplier is about 4.303. The CSV retains the sample standard deviation and the original interval endpoints. Use the paired difference on slide 17 to assess the DDQN comparison."], [reportDataSource]);
}

// 15 — Equity
{
  const slide = body("Results", "Portfolio equity across the test year",
    "Equity starts at 1. Lines show month-end marks, with RL equity averaged across seeds", experimentSource);
  chart(slide, "line", box(M, 208, 1136, 407), monthLabels, trajectory("equity", 1),
    "results/curves.csv, last equity mark per calendar month averaged across seeds. Starting equity is 1.",
    { numberFormat: "0.00", categoryName: "Month" });
  text(slide, "Equity note", "Full hourly paths are available in the experiment figures and trajectory CSV.",
    box(M, 614, 1136, 34), 13, { color: P.secondary });
  notes(slide, ["These paths describe a group of independent backtests rather than an ensemble policy. Compared with final equity alone, a path shows when gains and losses accumulated."],
    ["results/curves.csv and results/figures/equity.png."]);
}

// 16 — Drawdown
{
  const slide = body("Results", "Drawdown from each strategy’s running peak",
    "Month-end marks use running peaks from the full hourly paths", experimentSource);
  chart(slide, "line", box(M, 208, 1136, 407), monthLabels, trajectory("drawdown", 0),
    "results/curves.csv, equity divided by the running hourly peak minus one. Month-end samples, averaged across seeds.",
    { categoryName: "Month" });
  text(slide, "Drawdown note", "The scorecard computes maximum drawdown from every hour in each run, then averages across seeds.",
    box(M, 615, 1136, 35), 13, { color: P.secondary });
  notes(slide, ["At month-end, two methods can have the same drawdown yet reach very different intra-month troughs. The hourly drawdown figure shows those troughs."],
    ["results/curves.csv and results/figures/drawdown.png."]);
}

// 17 — Risk penalty comparisons
{
  const slide = body("Results", "Exposure fell as λ increased in this test",
    `Mean BTC exposure and trading activity on the ${testYear} path at a ${fee} fee`, replaySource);
  nativeTable(slide, [
    ["Strategy", "Long BTC (% of hours)", "Hourly switch rate", "Position switches"],
    ...testReplay.slice(4).map((row, i) => [labels[i + 4], pct(num(row.exposure_mean), 2),
      pct(num(row.turnover_mean), 2), dec(num(row.switches_mean), 1)]),
  ], [278, 270, 280, 308], { y: 201, rowHeight: 42, size: 15 });
  const comparisons = [
    ["DDQN λ=5 − DDQN λ=0", "DDQN risk 5 minus DDQN"],
    ["DDQN λ=20 − DDQN λ=0", "DDQN risk 20 minus DDQN"],
    ["DDQN λ=0 − DQN λ=0", "DDQN minus DQN"],
  ];
  nativeTable(slide, [
    ["Paired contrast (pp)", "Net return Δ [95% CI]", "Maximum drawdown Δ [95% CI]"],
    ...comparisons.map(([label, key]) => [label, pairCell(pairedRow(key, "net_return")), pairCell(pairedRow(key, "mdd"))]),
  ], [348, 363, 425], { y: 395, rowHeight: 44, size: 15 });
  text(slide, "Paired interpretation", "All paired intervals span zero. A negative drawdown difference means a smaller peak-to-trough loss.",
    box(M, 593, 1136, 53), 14, { color: P.secondary });
  notes(slide, ["The larger penalty sought lower downside on each hourly reward. Its selected policies held BTC less often while changing positions slightly more often. Drawdown is measured separately over the full equity path.",
    "Take the difference for each matching seed first, then construct a Student-t interval using the three differences on the same historical market path. These data support an observed direction in this backtest, with considerable uncertainty."], [replayDataSource, pairedDataSource]);
}

// 18 — Fee sensitivity
{
  const slide = body("Results", "Fees change the ranking on the test path",
    `Cumulative net return on ${testYear} BTCUSDT with the same frozen actions at five one-way fee rates`, replaySource);
  const sensitivity = methodNames.map(method => feeLevels.map(level => num(feeRow("test", method, level).net_return_mean)));
  chart(slide, "bar", box(M, 202, 1136, 378), feeLabels, sensitivity.slice(1).map((values, i) => ({
    name: labels[i + 1], values, valuesFormatCode: "0%", fill: colors[i + 1],
  })), "supplement/fee_summary.csv, test split and net_return_mean. One-way fee scenarios with the same frozen actions.",
  { categoryName: "One-way fee", barOptions: { direction: "column", grouping: "clustered", gapWidth: 55 } });
  text(slide, "Fee impact", `Cash returns 0% throughout. DDQN λ=20 shifts from ${pct(sensitivity[6][1], 2)} at 0.025% to ${pct(sensitivity[6][2], 2)} at 0.05%.`,
    box(M, 594, 1136, 45), 15, { color: P.secondary });
  notes(slide, ["Cash has no switches, so its series would sit exactly on the horizontal zero line. Buy and hold pays for one entry. Methods with frequent switching are much more sensitive to the one-way rate.",
    "Reprice the original action path at each scenario. The replay gives an accounting sensitivity and does not estimate deployment performance after changing training fees or execution quality."], [replayDataSource]);
}

// 19 — Test fee decomposition
{
  const slide = body("Results", "Fees outweighed gross gains in all RL groups",
    `Compounded ${testYear} returns at ${fee} per switch, averaged across seeds for RL`, replaySource);
  nativeTable(slide, [
    ["Strategy", "Pre-fee return", "Fee drag (pp)", "Net return"],
    ...testReplay.map((row, i) => [labels[i], pct(num(row.gross_return_mean), 2),
      percentagePoints(num(row.fee_drag_mean)), pct(num(row.net_return_mean), 2)]),
  ], [337, 263, 268, 268], { y: 208, rowHeight: 42, size: 15 });
  const focus = testReplay[6];
  text(slide, "Log-return bridge", `DDQN λ=20 mean log return  ${signed(num(focus.gross_log_mean))} gross  ${signed(num(focus.fee_log_mean))} fees  =  ${signed(num(focus.net_log_mean))} net`,
    box(M, 568, 1136, 45), 15, { color: P.secondary });
  notes(slide, ["Fee drag in the table is gross minus net simple compounded return, in percentage points. It captures the change in terminal wealth with actions held fixed. Values are method means and may differ by one displayed unit because of rounding.",
    "Gross log return plus the log fee contribution equals net log return. The fee term is the number of switches times log of one minus the per-switch fee. The seed mean of log returns is a separate measure from the seed mean of compounded returns."], [replayDataSource]);
}

// 20 — Conclusion and references
{
  const slide = body("Conclusion", "Conclusion and follow-up experiments",
    "The observed results are conditional on one test year and three training seeds");
  paragraphs(slide, [
    ["Main empirical result", `${labels[best]} had the highest ${testYear} mean net return at ${pct(returns[best], 2)}. ${labels[bestRL]} led the trained groups at ${pct(returns[bestRL], 2)}.`],
    ["Training evidence", "Five checkpoints per run leave convergence unresolved. Extend the budget only under a predefined validation protocol."],
    ["Market and execution checks", "Use new chronological windows and test delayed fills or variable costs under a fixed protocol."],
  ], { w: 540, pitch: 136 });
  paragraphs(slide, [
    ["Deep Q-networks", "Mnih et al. (2015), Nature\nDOI 10.1038/nature14236"],
    ["Double Q-learning", "van Hasselt, Guez & Silver (2016), AAAI\narXiv 1509.06461"],
    ["Market data", "Binance Vision, CC BY-NC-SA 4.0\ngithub.com/binance/binance-public-data"],
  ], { x: 670, w: 538, pitch: 136 });
  notes(slide, ["The original weights were preserved, and the supplemental fee analysis used inference only. Use the repository for paired seed results and the exact cost decomposition. AI assistance was used for code review, experiment execution and preparation of the slides."],
    [dqnPaper, ddqnPaper, binanceURL, datasetTerms, datasetLicense, reportDataSource, pairedDataSource]);
}

await fs.mkdir(path.dirname(output), { recursive: true });
const xmlText = value => value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
async function addChartSourceNotes(pptx) {
  const packageZip = await JSZip.loadAsync(await fs.readFile(pptx));
  for (const [index, { source, categoryName }] of Object.entries(chartSources)) {
    const file = `ppt/slides/charts/embeddings/package${Number(index) === 1 ? "" : index}.xlsx`;
    const book = await JSZip.loadAsync(await packageZip.file(file).async("nodebuffer"));
    const worksheetFile = "xl/worksheets/sheet1.xml";
    let worksheet = await book.file(worksheetFile).async("string");
    const usedRows = [...worksheet.matchAll(/<x:row r="(\d+)"/g)].map(match => Number(match[1]));
    const noteRow = Math.max(...usedRows) + 2;
    const inlineCell = (ref, value) => `<x:c r="${ref}" s="0" t="inlineStr"><x:is><x:t>${xmlText(value)}</x:t></x:is></x:c>`;
    worksheet = worksheet.replace(/<x:row r="1">/, `$&${inlineCell("A1", categoryName)}`);
    worksheet = worksheet.replace("</x:sheetData>",
      `<x:row r="${noteRow}">${inlineCell(`A${noteRow}`, `Source — ${source}`)}</x:row></x:sheetData>`);
    book.file(worksheetFile, worksheet);
    const styleFile = "xl/styles.xml";
    const styles = (await book.file(styleFile).async("string"))
      .replace(/<x:font\s*\/>/, `<x:font><x:sz val="11"/><x:name val="${font}"/></x:font>`)
      .replace(/<x:xf(?=\s|>)/g, '<x:xf fontId="0" applyFont="1"');
    book.file(styleFile, styles);
    packageZip.file(file, await book.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  }
  await fs.writeFile(pptx, await packageZip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}
const scratch = path.join(workspace, ".scratch");
await fs.mkdir(scratch, { recursive: true });
const draftDir = await fs.mkdtemp(path.join(scratch, "report-build-"));
try {
  const staged = path.join(draftDir, "candidate.pptx");
  const validated = path.join(draftDir, "delivery", "validated.pptx");
  await fs.mkdir(path.dirname(validated));
  await (await PresentationFile.exportPptx(presentation)).save(staged);
  await addChartSourceNotes(staged);
  const checks = await finalizePresentation({
    workspaceDir: workspace, candidatePath: staged, finalPath: validated,
    explicitTotalSlideCount: 20, requiredNativeTableOwnerSlides: nativeTableSlides,
    requiredNativeChartOwnerSlides: [...nativeChartSlides],
    fontPolicy: { basis: "design", families: [font] },
    pythonExecutable: process.env.ARTIFACT_TOOL_PYTHON || path.join(runtime, "python/bin/python3"),
    integrityValidatorPath: path.join(skill, "container_tools/inspect_presentation_package_integrity.py"),
    layoutValidatorPath: path.join(skill, "container_tools/inspect_presentation_layout_geometry.py"),
    layoutArgs: [
      "--expected-slide-size-emu", "12192000,6858000",
      ...nativeTableSlides.flatMap(slide => ["--require-native-table-slide", String(slide)]),
    ],
    verifyArtifactToolImport: true,
    receiptPath: path.join(draftDir, "validation.json"),
  });
  await fs.copyFile(validated, output);
  await fs.rm(draftDir, { recursive: true, force: true });
  console.log(`Report saved to ${output}`);
  console.log(`Validated ${checks.presentationLayout.slide_count} slides and ${checks.nativeChartValidation.detectedChartCount} editable charts.`);
  console.log(`SHA-256 ${checks.finalSha256}`);
} catch (error) {
  console.error(`Report build files are available in ${draftDir}`);
  throw error;
}
