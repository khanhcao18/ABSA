import { makeSpeakerNotesParagraphs } from "/Users/khanhcao/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.10127/skills/presentations/container_tools/artifact_tool_utils.mjs";

export default async function refresh({ presentation, input }) {
  const { grouping, metrics, status, validation, sourceDirectory, protocol } = input;
  if (status.status !== "complete" || status.models !== 7 ||
      !validation.fresh_inference_all_models || validation.previous_predictions_used_for_figure !== false ||
      !validation.counts_from_csv || metrics.length !== 21) {
    throw new Error("Fresh seven-model inference and CSV group recount must finish before updating slides");
  }
  const groups = ["A", "B", "C"];
  const counts = groups.map(g => grouping.groups[g].samples);
  if (counts.reduce((a,b) => a+b,0) + grouping.zero_aspect_reviews !== grouping.total_test_reviews) {
    throw new Error("Group counts do not reconcile to the frozen Test population");
  }
  const names = ["SVM", "LSTM Raw", "LSTM + Attention", "Joint Share", "Joint w/o Share", "PhoBERT", "BamiBERT"];
  const data = names.map(name => groups.map(group => {
    const matches = metrics.filter(r => r.model === name && r.group === group);
    if (matches.length !== 1 || matches[0].samples !== grouping.groups[group].samples ||
        !Number.isFinite(matches[0].pair_micro_f1)) throw new Error("Invalid fresh group score");
    return matches[0].pair_micro_f1;
  }));

  // Slide 40 uses an independent gold-label count from the Test CSV.
  const distribution = presentation.resolve("ch/1gv6ps36");
  distribution.series.getItemAt(0).values = counts;
  const countText = presentation.resolve("sh/upobu103");
  countText.text = [
    { runs: [{ run: "Gold-label grouping", style: { bold: true } }], spaceAfter: 1000 },
    { runs: [`A: Single aspect (${counts[0]})`], spaceAfter: 1200 },
    { runs: [`B: Multiple aspects, same sentiment (${counts[1]})`], spaceAfter: 1200 },
    { runs: [`C: Multiple aspects, different sentiments (${counts[2]})`], spaceAfter: 1800 },
    { runs: [`${grouping.grouped_reviews.toLocaleString("en-US")} reviews contain a target aspect. The other ${grouping.zero_aspect_reviews} have only OTHERS labels, outside the 10 target aspects.`] },
  ];
  countText.text.style = { typeface: "Lato", fontSize: "17pt", bold: false, color: "#262626", insets: 0, autoFit: "none" };
  presentation.resolve("sh/kfitsnyx").text = "Source: direct recount of gold labels in the 2,217-review frozen Test CSV";
  presentation.slides.getItem(39).speakerNotes.text = makeSpeakerNotesParagraphs({
    cues: [
      "Counts were independently recomputed directly from CSV gold labels before rerunning the models. Predicted aspects do not determine group membership.",
      "A has exactly one gold aspect. B has at least two gold aspects with one shared sentiment. C has at least two gold aspects with different sentiments.",
      `${counts.join(" + ")} = ${grouping.grouped_reviews} grouped reviews. Add ${grouping.zero_aspect_reviews} zero-aspect reviews to recover all ${grouping.total_test_reviews} Test reviews.`,
      "An independent raw-label parser confirms that all 37 excluded reviews are labeled {OTHERS}; only. OTHERS is outside the ten target aspects evaluated by all seven models.",
    ], sources: [grouping.source_test_csv, `Test CSV SHA256: ${grouping.source_test_sha256}`,
      `${sourceDirectory}/grouping.json and group_assignments.csv, one row per Test review`],
  });

  // Slide 41 uses only the newly generated checkpoint predictions.
  const chart = presentation.resolve("ch/ut4365cv");
  names.forEach((name, i) => {
    const series = chart.series.getItemAt(i);
    if (series.name !== name) throw new Error("Unexpected chart series order");
    series.values = data[i];
  });
  if (!data.every(values => values[1] > values[2])) throw new Error("Group B/C takeaway is no longer supported");
  const phoC = (data[5][2] * 100).toFixed(2), bamiC = (data[6][2] * 100).toFixed(2);
  const end = phoC === bamiC ? `Both Transformers reach ${phoC}% Pair F1 in Group C.` :
    `Group C Pair F1: PhoBERT ${phoC}%, BamiBERT ${bamiC}%.`;
  presentation.resolve("sh/dgvel0z2").text = `Every model scores higher in Group B than Group C. ${end}`;
  presentation.resolve("sh/jmd8bqx8").text = "Source: fresh inference from all 7 saved models, with fixed Dev thresholds. Test groups follow gold labels";
  presentation.slides.getItem(40).speakerNotes.text = makeSpeakerNotesParagraphs({
    cues: [
      "All seven models were loaded again and executed on every one of the same 2,217 Test reviews. Group scores use only these newly generated predictions.",
      "The saved model parameters and global Dev thresholds remain fixed. The models were not retrained and no subgroup threshold was tuned.",
      "The groups have different aspect and sentiment distributions. Their score differences do not isolate a causal effect of complexity.",
    ], sources: [
      `${sourceDirectory}/scores.csv and group_metrics.json`,
      ...names.map((name,i) => `${name} Pair Micro F1 (%), A/B/C: ${data[i].map(v => (v*100).toFixed(2)).join(" / ")}`),
      `${sourceDirectory}/validation.json confirms fresh inference for every model and independent metric recomputation`,
      `Inference completed at ${protocol.completed_utc}. Checkpoint identities and Test population are recorded in protocol.json and models/.`,
    ],
  });
  return { updatedSlides: [40,41], counts, zeroAspectReviews: grouping.zero_aspect_reviews,
    freshInferenceModels: status.models, plottedSeries: names.map((name,i)=>({name,values:data[i]})) };
}
