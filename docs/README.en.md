# Reproducing the visibility and timing comparisons

**Companion to *When to Cache Fragments and Use More GPUs for Interactive Geological Clipping*.** The English paper and the Chinese chapter use the same reference numbers. English tables group related comparisons. This guide identifies the inputs for each table, derives the bounds in Section 3.6 and specifies which choices were fixed before measurement.

## 1 Evidence by research question

Numbers in the middle column refer to the Chinese journal manuscript. Add four to the journal table number for the thesis, so Table 1 becomes Table 3-5. The supplemental identifiers G2, G3 and K4 are unchanged. For Tables 1–10 the CSV names refer to `results/tables/diagnostics`. Section 4 covers Tables 11–14.

| English location | Chinese tables | Starting point for an audit |
|---|---|---|
| Section 5.1, Figure 2 | D, 1 | `visibility` and `stale_example` describe the deliberate omission test |
| Table 1 | 3, G2 | The partition count file and `split_parts` count each input frame once |
| Table 2, Figure 5 | 2 | `height_counts` and `height_phases` separate view starts from subsequent edits |
| Table 3 | 4 | `cache_trials` keeps resolution and region separate |
| Tables 4–5, Figure 6 | 5–7 | `m4_rounds`, `primary` and `contributions` retain the paired controls |
| Table 6 | 8–9 | `key_vs_id` keeps the two 15-round batches separate |
| Table 7, Figure 7 | 11–13, K4 | `E2_264`, `E2_pairs`, `E2_scaling` and `E2_best` compare GPU counts |
| Table 8 | 14 | `E2_408` and `E2_budgets` retain the individual starting angles |
| Tables 9–10, Figure 8 | 17–18 | `six_rounds`, `six_scores` and `six_ranks` score the original four-GPU forecast |

**Original controls and development trials.** The m4 experiment uses six rounds per method and script. The development sweep crosses 17 inputs, eight methods and three GPU counts, each repeated 24 times over 180 frames. This gives 1,762,560 timing records and 3,060 distinct input frames for counting work. In six magnification and dwell conditions the two starting angles are combined within a round. Together with five scripts, this leaves 11 groups of 24 configurations each. The resource examples retain all 17 inputs. The separate six-method test uses 32 conditions in two camera groups with shared settings and six repeats per method. Its original forecasts choose a method at four GPUs.

**Time and memory.** In milliseconds, `total` sums synchronized frame times within a replay and `wall` times continuous playback. Rank by the median over repeats. For `p95`, `p99` and `peak` first take a linearly interpolated percentile or maximum within each repeat. A strict frame cap in Table 8 instead uses `worst_frame`, the maximum across all 4,320 measured frames of that input and configuration. The single-device cap uses `process_max`, the highest observed device usage in three separate process starts. GB and MB are decimal. A feasible measured configuration carries no worst-case guarantee for another replay.

## 2 What the partition counters establish

**Visits.** In a depth-ordered list without the bound, each positive query reads exactly one eligible item. All other reads are rejections. For nested splits, an item read before the first eligible item remains reachable in its child list. In `split_parts`, restrict to `part=all` and add the rows for one to two and two to four GPUs. The extra winners, extra rejections and extra skips sum with signs $+,+,-$ to $3{,}829{,}829+146{,}692-16{,}613=3{,}959{,}908$ extra reads. The count of visits on the busiest GPU can fall even when this sum rises.

**Updates.** Restrict to `part=edit` and two to four GPUs. Subtract the changed positions in geometry reassigned from the original compositor from the increase in remote positions. The remainder is $46{,}456{,}950-46{,}428{,}739=28{,}211$. These counts exclude view starts. The byte bounds below include all frames. Pixel counts alone do not account for run descriptors.

**Extremes of the run count.** Each group of 32 consecutive positions is encoded independently. For $p$ changed positions in $K$ groups, the least possible number of runs is $l(p)=\lceil p/32\rceil$. Fill complete groups and then one partial group. For the upper limit $u(p)=\min(p,16K,33K-p)$, place up to $16K$ isolated changes in alternating positions. Between $16K$ and $17K$, extend one edge run per group without losing any runs. Thereafter put every unchanged position between changes. Each group with $z$ unchanged positions then has $1+z$ runs. This constructs extremal masks. A particular geological input may realize fewer arrangements.

**Using the measured total.** In one frame with device 0 composing, the log supplies each $p_g$ and the sum $R$ of remote run counts. Write $l_g=l(p_g)$ and $u_g=u(p_g)$. For a remote partition $g$, tighten its bounds using all other remote partitions,

$$
l'_g=\max\left(l_g,R-\sum_{h>0,h\ne g}u_h\right),\qquad
u'_g=\min\left(u_g,R-\sum_{h>0,h\ne g}l_h\right).
$$

If ownership, histories and the codec stay fixed, selecting device $g$ saves $4(p_g-p_0)+8(r_g-r_0)$ bytes. Substitute $l'_g-u_0$ and $u'_g-l_0$ for the run difference to bound the saving. Sum over frames for each candidate and include zero for retaining device 0. Take the maximum of the lower bounds and the maximum of the upper bounds separately. In `root_bounds`, select `part=all` and four GPUs. Optimizing once per input and adding gives a range of 0–114,014,412 bytes out of 1,980,763,136. Requiring one compositor across all inputs means summing by device before maximizing. The upper bound falls from 5.76% to 2.12%. Neither calculation times migration.

## 3 Checks without running a renderer

Run these checks from the project root. The first uses only the Python standard library. It checks paired effects, split counts, all 272 budget combinations, the data embedded in the offline budget view and the five scores for the recorded decisions. Keep the supplied HTML view beside the script. The following two checks use Python 3.12, pandas 3.1.2 and NumPy 2.3.5 to compare the Markdown with regenerated tables. With Matplotlib 3.11.2, the last command draws Figures 2–8 into a fresh directory. Figure 1 uses archived reference buffers and is provided with the paper.

```bash
r="analysis/diagnostics"
python3 -B "$r/audit_compact.py"
python3 -B "$r/paper_tables.py"
python3 -B "$r/english_tables.py"
out=$(mktemp -d)
python3 -B "$r/draw.py" --language en --skip-frames --output "$out"
```

To rebuild the compact data, use the archived runs in this repository. Run `python3 -B "$r/reduce_evidence.py" --deep` and `python3 -B "$r/split_checks.py"` from the same project root. Both compare regenerated CSVs byte for byte. The first checks the historical records, the original forecasts, E2 timing blocks and separate device measurements. The second checks nested splits, run-count constraints and a dwell-time interpolation. For historical table blocks the project also supplies `analysis/baselines/major_tables.py`. These checks use the CPU.

All rankings over the 24 development configurations, illustrative caps and alternative scores are retrospective. The alternate scores reuse exactly the forecast chosen for total time. The 27 total-time matches and 10 maximum-frame matches therefore answer different questions about the same 32 decisions. Section 4 addresses selection across GPU counts in a different experiment. Neither validation tests online switching.

## 4 Frozen selection and resource screening

**Inputs.** E1 uses 90 inputs, four complete-list variants and eight paired rounds. E3 extends the 32 old trajectories to eight methods on four GPUs. Only E5 evaluates the E2-derived selector on new trajectories. It crosses three model or window identities, two camera pairs, two magnifications and six dwell lengths. Every one of these 72 conditions has 24 configurations and 24 rounds of 180 frames. Resource measurements use three separate processes per condition and configuration. E5 therefore supplies 41,472 timed replays and 5,184 separate memory probes. Timing and allocation probes must remain separate.

**Evidence for Tables 11–14.** The files below are in `results/tables/validation`. The prefix `locked_` identifies five byte-preserved CSV files from the original prediction directory. The choice file contains both the strict and tolerance rules for each of 12 inputs, 28 budgets and six candidate sets. The rules returned identical choices, including abstentions, in all 2,016 comparisons. This experiment provides no evidence of an advantage from tie tolerance.

| English location | Chinese tables | Files and interpretation |
|---|---|---|
| Section 5.2 | Q5–Q7 | `E1_controls`, `E1_masks`, `E5_bound`. The E1 visit count omits the first frame. E5 counts include all frames |
| Section 5.5 | O5 | `E3_extension`. Rescore fixed historical choices inside two candidate sets on the same E3 timing data |
| Table 11 | 19, O6 | `E5_scores`. Filter `scope=all`, `metric=total` and `rule=strict`. Otherwise the comparator or objective may change |
| Table 12 | 20 | `E5_regions` and `E5_cameras`. Filter `metric=total`. Each camera pair reuses all twelve choices |
| Table 13 | 21 | `E5_primary`. A single prespecified choice with separate minima for the five metrics |
| Table 14 | 22, O7 | `E5_budget`, `E5_budget_cases`, `E5_exceed_2ms`. Invalid selections contribute to coverage counts but have no loss value |
| Section 6 | O8 | `E5_information` and `E5_matched` use outcomes retrospectively. They are descriptive comparisons |

**Selection and ranking.** Method order was V, `final`, `finalC`, `list`, `listH`, `sorted`, `sortedH` and `top4HC`. The six-method choice excludes V and `listH`. A preselection budget can limit either view starts or every frame to 1, 2 or 5 ms, with a separate single-device cap of 2, 2.5 or 3 decimal GB. Either limit may be absent. Zero denotes no cap in that field. Per-device usage includes context and model. A screen uses the maximum observed usage over the calibration endpoints. Evaluation uses the highest observed device sample from three new launches and the slowest relevant frame over the 24 rounds. The maximum-frame metric in Table 13 instead summarizes the within-round maxima by their median.

**Checks with compact data only.** At the project root run the following two commands. The first uses the Python standard library. The second uses pandas to regenerate the eleven new Chinese tables and the four corresponding English tables and compare the paper and chapter editions.

```bash
f="analysis/validation"
python3 -B "$f/audit_tables.py"
python3 -B "$f/results_tables.py"
```

**Full-record checks.** With the complete project and the measurements in `results/validation`, run `python3 -B "$f/verify_run.py" --deep` and `python3 -B "$f/analyze.py"`. The first verifies nested manifests, recomputes the original E2-only forecasts in a temporary directory, and rebuilds all raw timing and resource summaries. The second compares derived tables without changing the manuscript. Both commands run on CPU. The local timestamp records the research workflow. It was not independently registered.

**Retrospective memory diagnostic.** In `E5_memory_shift`, replace just the calibration model bytes in the development maximum by the target model bytes, leaving all other costs unchanged. At 2 GB this screen retains 840 of 1,068 feasible input–configuration pairs across the Swiss windows. It leaves at least one valid configuration in all 48 conditions, but removes the fastest feasible one in ten. All 228 missed pairs use full lists. At 2.5 GB, 12 REGIS II pairs in six conditions pass this screen despite exceeding the measured cap. These counts describe the entire candidate set. Table 14 scores the single returned choice using the original screen. `E5_memory_screen` records the difference by input.
