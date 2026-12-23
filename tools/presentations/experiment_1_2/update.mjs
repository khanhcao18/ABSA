import { makeNativeBulletParagraphs, makeSpeakerNotesParagraphs } from "/Users/khanhcao/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.10127/skills/presentations/container_tools/artifact_tool_utils.mjs";

const font = "Lato";
const blue = "#426B7C";
const ochre = "#B48445";
const dark = "#262626";
const overallSource = "experiments/evaluations/augmented_baselines_phobert_bamibert_test_20261222/scores.csv and benchmark.json";
const groupSource = "experiments/evaluations/aspect_complexity_7models_test_20261222/group_metrics.json and grouping.json";

function addText(slide, name, text, position, size = "17pt", bold = false, color = dark) {
  const s = slide.shapes.add({ geometry: "textbox", name, position,
    fill: "none", line: { fill: "none", width: 0 }, text });
  s.text.style = { typeface: font, fontSize: size, color, bold, insets: 0,
    alignment: "left", verticalAlignment: "top", autoFit: "none", wrap: "square" };
  return s;
}

function replaceBody(presentation, id, text, position, size = "17pt") {
  const s = presentation.resolve(id);
  s.text = [{ runs: [text], marginLeft: 0, indent: 0, spaceAfter: 0 }];
  if (position) s.position = position;
  s.text.style = { typeface: font, fontSize: size, bold: false, color: dark,
    insets: 0, verticalAlignment: "top", alignment: "left", autoFit: "none" };
  return s;
}

function notes(slide, cues, sources) {
  slide.speakerNotes.text = makeSpeakerNotesParagraphs({ cues, sources });
}

function footer(slide, text) {
  return addText(slide, "Source", text,
    { left: 45, top: 640, width: 1185, height: 18 }, "9.5pt", false, "#666666");
}

export default async function update({ presentation, input }) {
  if (presentation.slides.items.length !== 47) throw new Error("Expected original 47-slide deck");
  const rows = input.overall;
  const grouped = input.groupMetrics;
  const names = rows.map(r => r.model);
  const cats = ["SVM", "LSTM\nRaw", "LSTM +\nAttention", "Joint\nShare", "Joint\nw/o Share", "PhoBERT", "BamiBERT"];

  // Correct the metric definitions immediately preceding the experiments.
  const method = presentation.slides.getItem(37);
  presentation.delete("sh/n65o36to");
  addText(method, "Panel heading", "Metrics", { left: 45, top: 110, width: 550, height: 38 }, "23pt", true);
  addText(method, "Metric definitions", [
    { runs: [{ run: "ACD Micro F1", style: { bold: true } }], spaceAfter: 700 },
    { runs: ["Detect aspect presence across all review–aspect pairs."], spaceAfter: 1800 },
    { runs: [{ run: "SC Gold Macro F1", style: { bold: true } }], spaceAfter: 700 },
    { runs: ["Classify sentiment on gold-present aspects, averaging Positive, Negative and Neutral F1 equally."], spaceAfter: 1800 },
    { runs: [{ run: "Pair Micro F1", style: { bold: true } }], spaceAfter: 700 },
    { runs: ["A prediction is correct only when both the aspect and its sentiment match."] },
  ], { left: 45, top: 165, width: 550, height: 435 }, "17pt");
  addText(method, "Panel heading", "Shared evaluation protocol", { left: 670, top: 110, width: 565, height: 38 }, "23pt", true);
  const protocolList = addText(method, "Evaluation protocol", makeNativeBulletParagraphs([
    "The same 2,217 Test reviews and 6,695 gold aspect–sentiment pairs for all seven models.",
    "Train: 16,813 reviews, including 10,000 synthetic reviews. Dev: 973 reviews.",
    "Select checkpoints and one global threshold per model on Dev. Keep them fixed for Test and every complexity group.",
    "Experiment 2 groups reviews by gold labels. It excludes 37 reviews with no gold aspect from groups A/B/C.",
  ], { marginLeftPoints: 20, hangingPoints: 11, spaceAfterPoints: 16 }),
  { left: 670, top: 165, width: 565, height: 445 }, "17pt");
  footer(method, "Source: verified UIT-ViSFD Test evaluation and gold-label complexity grouping");
  notes(method, [
    "SC Gold F1 conditions on gold aspect locations. Use Pair F1 for performance that requires both detecting the aspect and classifying its sentiment.",
    "Training data include synthetic examples. The Test set contains the common frozen real reviews, with no model-specific filtering.",
  ], [overallSource, groupSource,
    "Thresholds are selected on Dev by the fixed global pair-F1 quantile recipe. No threshold optimization on Test or its subgroups. PhoBERT uses user-accepted epoch 7, BamiBERT uses completed-run Dev-best epoch 16."]);

  // Experiment 1: replace the raster plot with the current editable evidence.
  const exp1 = presentation.slides.getItem(38);
  presentation.delete("im/9wvu50fq");
  addText(exp1, "Subtitle", "ACD Micro F1 and SC Gold Macro F1 on UIT-ViSFD",
    { left: 45, top: 96, width: 865, height: 30 }, "17pt", true);
  addText(exp1, "Evaluation base", "Common Test: 2,217 reviews. Fine-tuned PhoBERT and BamiBERT",
    { left: 45, top: 130, width: 865, height: 24 }, "12pt", false, "#666666");
  const overall = exp1.charts.add("bar", {
    position: { left: 36, top: 162, width: 880, height: 370 },
    categories: cats,
    series: [
      { name: "ACD Micro F1", values: rows.map(r => r.acd_micro_f1 * 100), fill: blue, valuesFormatCode: "0.00" },
      { name: "SC Gold Macro F1", values: rows.map(r => r.sc_gold_macro_f1 * 100), fill: ochre, valuesFormatCode: "0.00" },
    ],
    hasLegend: true,
    legend: { position: "top", overlay: false, textStyle: { typeface: font, fontSize: "11.5pt", fill: dark } },
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 55, overlap: 0 },
    xAxis: { textStyle: { typeface: font, fontSize: "11pt", fill: dark }, majorGridlines: null },
    yAxis: { min: 0, max: 100, majorUnit: 20, title: { text: "F1 (%)", textStyle: { typeface: font, fontSize: "11pt" } },
      textStyle: { typeface: font, fontSize: "10.5pt", fill: dark },
      majorGridlines: { fill: "#DDDDDD", width: 0.7 } },
    dataLabels: { showValue: true, showSeriesName: false, showCategoryName: false,
      showLegendKey: false, showPercent: false, showBubbleSize: false,
      position: "outEnd", numberFormatCode: "0.00", numberFormatSourceLinked: false,
      textStyle: { typeface: font, fontSize: "10pt", fill: dark } },
    chartFill: "#FFFFFF", chartLine: { fill: "none", width: 0 }, plotAreaFill: "#FFFFFF",
  });
  const takeaways = presentation.resolve("sh/7adknu9w");
  takeaways.text = makeNativeBulletParagraphs([
    "Both Transformers reach 91.46% ACD Micro F1.",
    "PhoBERT leads SC Gold Macro F1 at 86.08%, followed by BamiBERT at 85.72%.",
    "BamiBERT has the highest Pair Micro F1 at 84.50%. PhoBERT reaches 84.35%.",
  ], { marginLeftPoints: 17, hangingPoints: 10, spaceAfterPoints: 16 });
  takeaways.position = { left: 950, top: 150, width: 290, height: 365 };
  takeaways.text.style = { typeface: font, fontSize: "16.5pt", bold: false, color: dark, insets: 0, autoFit: "none" };
  replaceBody(presentation, "sh/h0f2tory", "Fine-tuned Transformers lead both tasks. Joint Share is the strongest non-Transformer baseline.",
    { left: 55, top: 565, width: 1170, height: 56 }, "17pt");
  footer(exp1, "Source: common Test predictions. Checkpoints and thresholds fixed on Dev. PhoBERT: epoch 7. BamiBERT: epoch 16");
  notes(exp1, [
    "ACD results round to the same 91.46% for both Transformers. Their unrounded gap is only about 0.003 percentage point, so avoid claiming a meaningful aspect-detection difference.",
    "The BamiBERT Pair F1 advantage is 0.15 percentage point. No significance test establishes superiority from this single run.",
  ], [overallSource,
    "Exact F1 fractions, checkpoint epochs, Dev thresholds and saved per-review predictions are in the source evaluation directory. Scores shown as percentages rounded to two decimal places."]);

  // Experiment 2 distribution: preserve the three groups and explain the 37-row difference.
  const distribution = presentation.slides.getItem(39);
  presentation.delete("im/wbqhw7a5");
  addText(distribution, "Subtitle", "Gold aspect-complexity distribution",
    { left: 90, top: 110, width: 760, height: 32 }, "18pt", true);
  distribution.charts.add("bar", {
    position: { left: 50, top: 150, width: 830, height: 450 },
    categories: ["A: Single aspect", "B: Multiple aspects\nSame sentiment", "C: Multiple aspects\nDifferent sentiments"],
    series: [{ name: "Reviews", values: [290, 907, 983], valuesFormatCode: "0",
      points: [{ idx: 0, fill: "#2C5975" }, { idx: 1, fill: "#468F8C" }, { idx: 2, fill: "#BD9035" }] }],
    hasLegend: false,
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 60, varyColors: true },
    xAxis: { textStyle: { typeface: font, fontSize: "12pt", fill: dark }, majorGridlines: null },
    yAxis: { min: 0, max: 1100, majorUnit: 200, title: { text: "Number of reviews", textStyle: { typeface: font, fontSize: "12pt" } },
      textStyle: { typeface: font, fontSize: "11pt", fill: dark }, majorGridlines: { fill: "#E2E2E2", width: 0.6 } },
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0", numberFormatSourceLinked: false,
      textStyle: { typeface: font, fontSize: "13pt", fill: dark } },
    chartFill: "#FFFFFF", chartLine: { fill: "none", width: 0 },
  });
  const grouping = presentation.resolve("sh/upobu103");
  grouping.text = [
    { runs: [{ run: "Gold-label grouping", style: { bold: true } }], spaceAfter: 1000 },
    { runs: ["A: Single aspect (290)"], spaceAfter: 1200 },
    { runs: ["B: Multiple aspects, same sentiment (907)"], spaceAfter: 1200 },
    { runs: ["C: Multiple aspects, different sentiments (983)"], spaceAfter: 1800 },
    { runs: ["2,180 reviews have at least one gold aspect. The remaining 37 have no gold aspect and stay in Experiment 1 only."] },
  ];
  grouping.position = { left: 903, top: 140, width: 335, height: 460 };
  grouping.text.style = { typeface: font, fontSize: "17pt", bold: false, color: dark, insets: 0, autoFit: "none" };
  footer(distribution, "Source: gold labels of the same 2,217 Test reviews. A/B/C are disjoint and total 2,180 reviews");
  notes(distribution, [
    "Group A has exactly one gold aspect. Groups B and C have at least two. Group B uses one shared gold sentiment, and Group C has at least two different gold sentiments.",
    "The 37 remaining Test reviews have zero gold aspects. They still affect overall aspect/pair precision through false positives, while SC Gold has no positions to score for them.",
  ], [groupSource, "Counts: A = 290, B = 907, C = 983. Sum = 2,180. Adding 37 zero-aspect reviews gives the full 2,217-review Test set."]);

  // Experiment 2 scores reuse the overall Dev thresholds, with no subgroup tuning.
  const complexity = presentation.slides.getItem(40);
  presentation.delete("im/1cf2pcn2");
  const colors = ["#AFB7BF", "#438EE4", "#B5A3D4", "#56B77A", "#3FC4C4", "#F4844B", "#EDCA57"];
  const markers = ["x", "circle", "triangle", "square", "diamond", "triangle", "plus"];
  complexity.charts.add("line", {
    position: { left: 102.1, top: 90.24, width: 1074.51, height: 499.2 },
    categories: ["A: Single aspect\n(n = 290)", "B: Multiple aspects\nSame sentiment (n = 907)", "C: Multiple aspects\nDifferent sentiments (n = 983)"],
    series: names.map((name, index) => ({ name,
      values: ["A", "B", "C"].map(group => grouped.find(r => r.model === name && r.group === group).pair_micro_f1),
      valuesFormatCode: "0.00%", smooth: false, line: { fill: colors[index], width: 2.2, style: index === 0 ? "dashed" : "solid" },
      marker: { symbol: markers[index], size: 7, fill: colors[index] },
    })),
    hasLegend: true,
    lineOptions: { smooth: false },
    legend: { position: "bottom", overlay: false, textStyle: { typeface: font, fontSize: "11pt", fill: "#DDDDDD" } },
    xAxis: { textStyle: { typeface: font, fontSize: "11.5pt", fill: "#DDDDDD" }, majorGridlines: null,
      line: { fill: "#555555", width: 0.5 } },
    yAxis: { min: 0.5, max: 1, majorUnit: 0.1, numberFormatCode: "0%",
      title: { text: "Pair Micro F1", textStyle: { typeface: font, fontSize: "12pt", fill: "#DDDDDD" } },
      textStyle: { typeface: font, fontSize: "11pt", fill: "#DDDDDD" },
      majorGridlines: { fill: "#454545", width: 0.7, style: "dashed" }, line: { fill: "none", width: 0 } },
    chartFill: "#1E1E1E", chartLine: { fill: "none", width: 0 }, plotAreaFill: "#1E1E1E",
    dataLabels: { showValue: false },
  });
  replaceBody(presentation, "sh/dgvel0z2", "Every model scores higher in Group B than Group C. Both Transformers reach 82.80% Pair F1 in Group C.",
    { left: 44.16, top: 600, width: 1185.61, height: 35 }, "16pt");
  footer(complexity, "Source: fixed Test predictions and Dev thresholds. Group differences are descriptive and do not isolate a causal effect of complexity");
  notes(complexity, [
    "All seven models peak in Group B. BamiBERT scores 88.67% Pair Micro F1 there, versus 88.12% for PhoBERT.",
    "Both Transformers round to 82.80% Pair F1 in Group C. The unrounded values differ slightly, so do not claim BamiBERT is the Group C leader.",
    "The groups have different aspect and sentiment distributions. This comparison does not isolate complexity as a causal driver.",
  ], [groupSource,
    ...names.map(name => `${name} Pair Micro F1 (%), A/B/C: ${["A", "B", "C"].map(group => (grouped.find(r => r.model === name && r.group === group).pair_micro_f1 * 100).toFixed(2)).join(" / ")}`),
    "Each model reuses its overall frozen Dev threshold. No per-group threshold search or additional model inference was performed."]);
  return { changedSlides: [38, 39, 40, 41], nativeChartsAdded: 3, totalSlides: presentation.slides.items.length,
    overallChartId: overall.toSnapshot().aid };
}
