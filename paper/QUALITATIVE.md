# Qualitative examples (verified against exports)

Paired checkpoint outputs on the same items, each verdict confirmed in
BOTH the cell's `export.json` and its full 1319-sample Inspect log
(cells also carry a 20-sample smoke log; quotes below are from the
full log that matches the export 1319/1319). All finetuned cells are
Qwen 3.5 2B, replicate 4, GSM8K test. Outputs trimmed to the decisive
lines, marked `[...]`; full text at the cited paths.

## Q1. Native win, Minangkabau: the anchor drops "per morning"

Item `gsm8k-test-00018`. Native-tuned: correct (7). English-tuned,
same item: wrong (1).

Input (Minangkabau): "Claire mambuek omelet 3 talua satiok pagi
untuak sarapan. Barapo lusin talua nan ka dimakannyo dalam
4 minggu?" (3 eggs every morning; how many dozen in 4 weeks?)

Native-tuned reasons: 4 weeks = 28 days; 3 x 28 = 84; 84 / 12 = 7.
ANSWER: 7.

English-tuned reasons: "Claire makan 3 telur setiap pagi. Jumlah
telur per minggu = 3 telur/minggu" (3 eggs per morning becomes
3 eggs per WEEK), then 3 x 4 = 12, 12 / 12 = 1. ANSWER: 1.

Why interesting: the smallest possible comprehension gap. Both
checkpoints reason fluently in Indonesian; the English-tuned one
misreads the Minangkabau frequency phrase and the arithmetic that
follows is impeccable but answers the wrong question. Native tuning
buys input understanding, not reasoning power.

Paths: `logs/s01c_language_medium/gsm8k/min/native/primary-r4/` and
`.../min/english_anchor/primary-r4/` (`export.json` + full `.eval`).

## Q2. Native win, Minangkabau: the anchor sets up the restart wrong

Item `gsm8k-test-00007`. Native-tuned: correct (160). English-tuned:
wrong (80).

Input: 200 GB file at 2 GB/min; Windows forces a 20-minute restart
40% through; Carla restarts from zero. Total time?

Native-tuned: full download 100 min; wasted 40; then 60 + fresh
100 = 160. ANSWER: 160. (Its bookkeeping is itself shaky — the 20
restart minutes never appear by name — but it lands on 160.)

English-tuned: full download 100 min, then "we subtract the restart
time from the normal time: 100 - 20 = 80", and answers 80.

Why interesting: traces are noisy on both sides; the native one
lands right, the anchor collapses to a single subtraction. Item-level
noise is real — which is why the paper's claims rest on 1319-item
paired contrasts with replicate intervals, not on traces.

Paths: same cell dirs as Q1.

## Q3. Pivot win, Sundanese: the native checkpoint degenerates

Item `gsm8k-test-00011`. Indonesian-pivot-tuned: correct (694).
Native-tuned: wrong (1073).

Input (Sundanese): bakery bill, 3 dozen at $68 + 2 at $80 + 6 at $55.

Pivot-tuned (in Sundanese): itemizes 204 + 160 + 330 = 694.
ANSWER: 694.

Native-tuned (in Sundanese), verbatim: "Dina masalah ieu, anjeun
diajar ngalawan masalah matematika leungitna. Anjeun ditanya
sabaraha total waragadna." repeated three times, then ANSWER: 1073,
a number that appears nowhere in the trace.

Why interesting: the +2.63 pivot-win headline has a face. Native
Sundanese tuning left at least one replicate producing degenerate
template repetition with a hallucinated answer on an easy item, while
pivot tuning reasons cleanly in fluent Sundanese. The pivot advantage
on Sundanese is robustness, not just accuracy.

Paths: `logs/s01c_language_medium/gsm8k/su/indonesian_anchor/primary-r4/`
and `.../su/native/primary-r4/`.

## Q4. Native win, Banjarese: "mitir" read as "menit" (CENTERPIECE)

Item `gsm8k-test-00003`. Native-tuned: correct (540).
English-tuned: wrong (10800).

Input (Banjarese): "James mamutusakan handak balari 3 sprint
3 kali sapakan. Inya balari 60 mitir tiap sprint." (60 MITIR =
meters per sprint.)

Native-tuned: 3 x 60 = 180 meters per session; x 3 sessions = 540.
ANSWER: 540.

English-tuned: "Teks menyatakan bahwa ia 'baliari 60 mitir tiap
sprint'. Jadi, durasi setiap sprint adalah 60 MENIT." It reads the
Banjarese word for meters as the Indonesian word for minutes, then
compounds the error (3 x 60 = 180 "minutes", times 60 again):
ANSWER: 10800.

Why interesting: Banjarese is close to Indonesian, and closeness is
the trap: the anchor checkpoint maps an unfamiliar word onto its
nearest Indonesian neighbor and never recovers. This is the
mechanism behind the Minangkabau/Banjarese native-win headlines:
near-cognate comprehension, gained only from target-language data.

Paths: `logs/s01c_language_medium/gsm8k/bjn/native/primary-r4/` and
`.../bjn/english_anchor/primary-r4/`.

## Q5. Native win, Banjarese: "baparuk 30%" becomes "90% more"

Item `gsm8k-test-00010`. Native-tuned: correct (366).
English-tuned: wrong (582).

Input: 60 downloads month 1, triple in month 2, "baparuk 30%" in
month 3 (decreased BY 30%).

Native-tuned: month 3 = 70% of 180 = 126; total 366. It glosses the
word explicitly: 'karena "30% baparuk" berarti sisanya 70%'.

English-tuned: month 3 is "90% LEBIH BANYAK" (90% MORE) than month 2:
180 x 1.90 = 342; total 582. A decrease becomes an increase and the
30 becomes a 90 from nowhere.

Why interesting: the same near-cognate failure as Q4, but directional:
the anchor flips the sign of the operation. Native tuning teaches the
actual Banjarese lexicon ("baparuk" = decrease), which no amount of
English reasoning transfers.

Paths: same cell dirs as Q4.

## Q6. Native win, Banjarese: the phantom "pikol" conversion

Item `gsm8k-test-00023`. Native-tuned: correct (8). English-tuned:
wrong (80).

Input: candle melts 2 cm/hour, 1pm to 5pm. How many cm?

Both checkpoints compute 4 hours x 2 = 8 cm correctly. Then the
English-tuned one adds: "Pertanyaan meminta hasil dalam satuan
PIKOL (picometer). Kita tahu bahwa: 1 sentimeter = 10 pikol. 8 cm
x 10 = 80 pikol." ANSWER: 80. The question asks for centimeters;
"pikol" appears nowhere in it.

Why interesting: a pure hallucination grafted onto correct
arithmetic. The anchor checkpoint misreads the Banjarese question
word ("Pira sentimitir" = how many cm), invents a target unit, and
invents its conversion rate. Native tuning holds the question
steady.

Paths: same cell dirs as Q4.

## Q7. Output language converges to Indonesian on both sides

Nearly every Minangkabau, Banjarese and Balinese output above is
labeled `ind_Latn` (Indonesian) in its export, on BOTH the native-
and English-tuned checkpoints (Balinese r4: 1256/1319 native,
1296/1319 anchor). Native tuning does not make outputs Minangkabau,
Banjarese or Balinese; both checkpoints reason in Indonesian. The
measured native advantage is comprehension and setup
(Q1/Q2/Q4/Q5/Q6/Q10/Q11), not output language.

Caveat (measurement, not finding): GlotLID top-1 labels are noisy
on close relatives. The fluent Sundanese pivot output in Q3 is
labeled `zsm_Latn` (Malay); 59 of 1319 Minangkabau-native outputs
carry neither `ind_Latn` nor `min_Latn` (e.g. `zsm_Latn`, `kup_Latn`,
`hat_Latn`, `zxx_Zmth` on math-heavy text). Any language-ID claim
needs the confusion matrix, not top-1 counts.

Paths: `lid_label` fields in the cited cells' `export.json` files.

## Q8. What the contamination check manipulates (pro1 pair)

Item `gsm8k-test-00003` (the same item as Q4):

- Original: "James decides to run 3 sprints 3 times a week. He runs
  60 meters each sprint." Target 540.
- Re-instantiated (manifest mapping {'3': '5', '60': '26'}): "James
  decides to run 5 sprints 5 times a week. He runs 26 meters each
  sprint." Target 650.

Same reasoning blueprint, fresh digits. The DiD asks whether the
original-to-fresh drop is bigger in English than in each language;
near-zero rows mean shared digit fragility, not memorization (T6/F8).

Paths: `data/derived/gsm8k-en-pro1.jsonl` + `gsm8k-en-pro1-manifest.jsonl`
(239 solved rows, e.g. this one), vs the Hub originals.

## Q9. Caps: none found where looked

Zero `cap_hit_approx` hits across 11 scanned native cells
(all S01c r4 + S01b r1 native exports). The 2048-token cap never
binds at temperature 0 on these traces, so truncation cannot explain
any headline gap.

## Q10. Native win, Balinese: the anchor thinks it is Javanese

Item `gsm8k-test-00067`. Native-tuned: correct (595).
English-tuned: wrong (280).

Input (Balinese): treasure chest with 175 `inten` (diamonds),
`mirahne` 35 fewer than `inten`, `zamrudne` twice `mirahne`;
"pira akeh wratnine" (how many jewels, per the English source —
`wratni` itself looks like an MT coinage for `ratna`) in total?

Native-tuned: 175 + 140 + 280 = 595. ANSWER: 595. (Its glosses
are loose — `inten`/`mirahne` become `emas` variants, `zamrud`
`berlian` — but the setup is exactly right.)

English-tuned opens: "kita perlu mengurai kata-kata dalam bahasa
Javanese" (we must parse the words in JAVANESE — wrong language),
mistranslates the nouns (`wratni` as gold, `mirahne` as silver),
then invents vocabulary: 'Kata "awek" (yang tersembunyi di akhir
kalimat)' — a word hidden at the end of the sentence that does not
exist. It spirals through reinterpretations, blames "kesalahan
penulisan soal" (a miswritten question), and answers only the
emerald count. ANSWER: 280.

Why interesting: the failure stack is fully visible — wrong
language ID, wrong lexicon, hallucinated word, then arithmetic on
the ruins. This is Q4's near-cognate mechanism with the language
confusion made explicit, and it is quotable in one line.

Paths: `logs/s01c_language_medium/gsm8k/ban/native/primary-r4/` and
`.../ban/english_anchor/primary-r4/` (`export.json` + full `.eval`).

## Q11. Native win, Balinese: "30 more" becomes "30 times"

Item `gsm8k-test-00033`. Native-tuned: correct (70).
English-tuned: wrong (no answer).

Input: 110 coins; "30 lebian koin emas tinimbang koin perak"
(30 MORE gold than silver). How many gold?

Native-tuned: E + P = 110, E = P + 30, so E = 70. ANSWER: 70.

English-tuned: "Ini jelas berarti $E = 30P$" (this CLEARLY
means 30 times) — `lebian` (more) read as a multiplier. P = 110/31
is not an integer, so instead of doubting its reading it spends
906 words rewriting the question ("kesalahan penulisan angka",
trying totals 111, 120, 114, ... 180 and ratios 3x, 2x), then ends
mid-sentence at the generation limit (`stop_reason: max_tokens`)
with no ANSWER line at all.

Why interesting: confidence without comprehension. The misread is
never revisited; the entire trace budget goes to repairing the
question around it. The pivot checkpoint makes the same 30-times
error (106), so this Balinese word defeats both transfer routes.

Paths: same cell dirs as Q10, plus
`.../ban/indonesian_anchor/primary-r4/` for the pivot twin (106).

## Use notes for the drafter

- Q4 is the lead example (one-word mechanism, huge error).
  Q10 is the backup lead (wrong-language ID, quotable opener).
  Q3 is the pivot-win face. Q1 is the short native-win.
- Q7 is a result in itself (output-language convergence) plus a
  methods caveat (LID noise); keep both halves together.
- All eight paired outputs were re-verified log-verdict ==
  export-verdict (Q1-Q6 on 2026-12-18, Q10-Q11 on 2026-12-21)
  against the full 1319-sample logs (each cell also carries a
  20-sample smoke log; quotes are from the full log that matches
  its export 1319/1319).
- Ban matrix supersedes the pilot (2026-12-20): ban now ranks with the
  k=8 languages (native wins both contrasts, Holm-11 full member; SFT
  beats both preference methods). Q10-Q11 are the ban examples; the
  pilot record stays at `results/ban_pilot/ban_pilot.md`.
