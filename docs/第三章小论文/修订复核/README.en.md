# Reproducing the visibility and timing comparisons

**Companion to *When to Cache Fragments and Use More GPUs for Interactive Geological Clipping*.** The English paper and the Chinese chapter use the same reference numbers. English tables group related comparisons. This guide identifies the inputs for each table, derives the bounds in Section 3.6 and specifies which choices were fixed before measurement.

## 1 Evidence by research question

Numbers in the middle column refer to the Chinese journal manuscript. Add four to the journal table number for the thesis, so Table 1 becomes Table 3-5. The supplemental identifiers G2, G3 and K4 are unchanged. CSV names omit the extension and are relative to the data folder beside this guide.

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

**Three different populations.** The m4 experiment uses six rounds per method and script. The development sweep crosses 17 inputs, eight methods and three GPU counts, each repeated 24 times over 180 frames. This gives 1,762,560 timing records and 3,060 distinct input frames for counting work. In six magnification and dwell conditions the two starting angles are combined within a round. Together with five scripts, this leaves 11 groups of 24 configurations each. The resource examples retain all 17 inputs. The separate six-method test uses 32 conditions in two camera groups with shared settings and six repeats per method. Its original forecasts choose a method at four GPUs.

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

Run these checks from the directory containing `docs`. The first uses only the Python standard library. It checks paired effects, split counts, all 272 budget combinations, the data embedded in the offline budget view and the five scores for the recorded decisions. Keep the supplied HTML view beside the script. The following two checks use Python 3.12, pandas 3.1.2 and NumPy 2.3.5 to compare the Markdown with regenerated tables. With Matplotlib 3.11.2, the last command draws Figures 2–8 into a fresh directory. Figure 1 uses archived reference buffers and is provided with the paper.

```bash
r="docs/第三章小论文/修订复核"
python3 -B "$r/audit_compact.py"
python3 -B "$r/paper_tables.py"
python3 -B "$r/english_tables.py"
out=$(mktemp -d)
python3 -B "$r/draw.py" --language en --skip-frames --output "$out"
```

Rebuilding the compact data requires the full project and sealed records. Run `python3 -B "$r/reduce_evidence.py" --deep` and `python3 -B "$r/split_checks.py"` from the same project root. Both compare regenerated CSVs byte for byte. The first checks the historical records, the original forecasts, E2 timing blocks and separate device measurements. The second checks nested splits, run-count constraints and a dwell-time interpolation. For historical table blocks the project also supplies `src/reset/major_tables.py`. These checks use the CPU.

All rankings over the 24 development configurations, illustrative caps and alternative scores are retrospective. The alternate scores reuse exactly the forecast chosen for total time. The 27 total-time matches and 10 maximum-frame matches therefore answer different questions about the same 32 decisions. No claim follows about an online selector or a new GPU count.
