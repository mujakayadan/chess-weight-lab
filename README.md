# Chess Weight Lab

Can a language model learn a chess skill through repeated weight edits? We test this on Qwen3-1.7B and publish the positions and model decisions for each experiment.

## Experiment 10 · Can a trained loop solve deeper mates?

[Paper (PDF)](paper/recurrence/main.pdf) · [LaTeX](paper/recurrence/main.tex) · [Study plan](https://github.com/mujakayadan/chess-weight-lab/issues/31) · [Data and decisions](recurrence/) · [396 proofs (PGN)](recurrence/proofs.pgn?raw=true)

**All three seeds solved more fresh puzzles at eight steps than at two.** Each kept every shallow puzzle it solved at two steps and all 86 solved by the original scorer. We trained a shared gated block on top of frozen Qwen3-1.7B and the Experiment 8 facts scorer. Only mates in one and two entered training or validation. The block updates each move's score using a weighted summary of the legal candidates. It sees immediate move consequences and runs without tree search.

| Seed | 1 step | 2 steps | 4 steps | 8 steps | Shallow solved at 2 → 8 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31 | 30 | 29 | 33 | 33 | 92 → 93 |
| 61 | 29 | 32 | 36 | 37 | 91 → 92 |
| 97 | 29 | 32 | 37 | 39 | 93 → 94 |

The first four counts use the same 256 fresh roots. The shallow test has 96 puzzles. A solution requires mate against every defense. From two to eight steps, 21 fresh puzzle and seed combinations improved and five regressed. The mean rose from 12.1% to 14.2%. No policy solved a fresh mate in five. The new roots exclude earlier roots and their winning trees exclude training and validation under board symmetries. They share continuations with earlier test trees.

**Does that show planning?** A one-step training control solved 113 of 768 attempts at one step, ahead of the shared block's 109 at eight. A recurrent control using only chess features solved 146 at eight. Giving the two-step score corrections the eight-step magnitude produced 105 successes, 104 shared with the full loop. This exploratory check still needs the eight-step computation. The improvement could largely reflect the weight given to a learned move preference.

Try round 109 in the PGN. All seeds start with Qd6. After Kb5, two steps give Qd7+ and miss the deadline. Eight steps choose Kb3 and force mate.

### Reproduce Experiment 10

The CPU replay regenerates the splits, checks the baseline, scores every recorded move against all defenses and verifies the saved summary and PGN. No weights are needed.

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab.recurrence_report
uv run --frozen pytest tests/test_recurrence.py
```

For a GPU run use the original Experiment 8 facts probe and a new output directory. Training selects checkpoints on the 64 shallow validation keys. Evaluation verifies the hashes and validation answers before opening the deeper puzzles. The reference run used one RTX 5070.

```sh
uv run --frozen --extra gpu python -m chess_weight_lab.recurrence train results/recurrence results/mates/probe-facts.npy
uv run --frozen --extra gpu python -m chess_weight_lab.recurrence evaluate results/recurrence results/mates/probe-facts.npy
uv run --frozen python -m chess_weight_lab.recurrence_report results/recurrence --write
```

Decision rows follow Experiment 9's node order followed by sorted additional nodes. Move indices use hash order. PGN round numbers index [roots.json](recurrence/roots.json) from one. The Seed and Steps headers identify each successful shared-block run. Summary gains and losses compare each budget with step two, and `lost_anchor` compares with the frozen facts scorer. Compile `paper/recurrence/figures/steps.tex` with pdfLaTeX, then `paper/recurrence/main.tex` with pdfLaTeX and Biber.

## Experiment 09 · Can frozen weights solve deeper mates?

[Paper (PDF)](paper/thinking/main.pdf) · [LaTeX](paper/thinking/main.tex) · [Study plan](https://github.com/mujakayadan/chess-weight-lab/issues/28) · [Puzzles and traces](thinking/) · [414 search proofs (PGN)](thinking/proofs.pgn?raw=true)

**Repeating the last three Qwen blocks lost all 13 mate-in-three solutions.** Neither frozen Experiment 8 readout completed a mate in four or five at any budget. The table shows the readout given immediate move consequences. We held both the backbone and the scoring weights fixed. This tests a specific internal loop without training it for recurrence.

| Decoder passes through blocks 25–27 | Mate in one / 48 | Mate in two / 48 | Mate in three / 128 | Mate in four or five / 158 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 48 | 38 | 13 | 0 |
| 2 | 23 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 |
| 8 | 7 | 0 | 0 | 0 |

**External search helped.** We gave a recursive solver the deadline and required a proof against every defense. Expanding 32, 64, 128 and 256 White positions solved 3, 4, 7 and 16 of the 158 new puzzles with Qwen ordering the moves. A rule favoring fewer legal replies solved 35, 51, 60 and 70. Hash order solved zero. The budgets match position counts. Elapsed time varies. The new solution trees exclude all training and validation positions under board symmetries. They share continuations with the earlier test set.

### Reproduce Experiment 09

The CPU audit regenerates the puzzle set, checks the one-pass decisions and replays all search budgets. The first 128 PGN round numbers follow the Experiment 8 mates in three. Rounds 129–286 follow [roots.json](thinking/roots.json). Each successful ordering has a separate game. Try round 199 for a mate in five found only by the Qwen-ordered search.

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab.mate_table
uv run --frozen python -m chess_weight_lab.think_report
uv run --frozen pytest tests/test_thinking.py
```

For GPU inference supply the original Experiment 8 files `probe-facts.npy` and `probe-squares.npy` in `results/mates`. The run requires their exact hashes and verifies the one-pass output. Weights stay outside Git. The CPU replay needs neither file.

```sh
uv run --frozen --extra gpu python -m chess_weight_lab.think results/mates results/thinking
uv run --frozen python -m chess_weight_lab.think_report results/thinking --write
```

Answer indices follow hash-ordered moves. Decision nodes use the sorted Experiment 8 tree followed by sorted new nodes. The scores in `ranking.json` follow the sorted one-ply feature tuples in `think_data.vocabulary()`. In `visits.json`, null indicates no proof within 256 expansions. Compile `paper/thinking/figures/scaling.tex` with pdfLaTeX, then `paper/thinking/main.tex` with pdfLaTeX and Biber.

## Experiment 08 · Can short mates teach mate in three?

[Paper (PDF)](paper/mates/main.pdf) · [LaTeX](paper/mates/main.tex) · [Puzzles and decisions](mates/) · [All 128 solutions (PGN)](mates/solutions.pgn?raw=true) · [13 Qwen solutions (PGN)](mates/proofs.pgn?raw=true)

**No attention-edited model completed a mate in three.** These policies also missed every mate in two. We trained from the pinned Qwen3-1.7B base on 128 mates in one and 160 mates in two. The 64 validation puzzles were also limited to those depths. No winning continuation crossed the training, validation or test partitions, including under rotations and reflections. Pretraining exposure is unknown.

Every test starts with White to move in king and rook or queen against king. The first move must be the unique fastest key. Full credit also requires checkmate within the deadline against every legal Black defense. The model chooses again at each White turn.

| Policy | Mate in one completed | Mate in two completed | Mate in three first move | Mate in three completed |
| --- | ---: | ---: | ---: | ---: |
| Original Qwen | 14.58% | 0% | 3.12% | 0% |
| Joint attention edits | 9.03% | 0% | 3.12% | 0% |
| Sequential feedback | 6.94% | 0% | 3.39% | 0% |
| Feedback with replay | 9.03% | 0% | 3.39% | 0% |
| Frozen Qwen, fitted readout on squares | 52.08% | 6.25% | 15.62% | 0% |
| Frozen Qwen, fitted readout on move consequences | 100% | 79.17% | 17.97% | 10.16% |
| Linear model on move consequences | 100% | 100% | 43.75% | 32.81% |

The test has 48 puzzles at each shallow depth and 128 at depth three. Attention results average three seeds. Uniform legal moves find the first move of a mate in three 4.27% of the time in expectation. Choosing a random king move scores 8.44%.

**What helped?** In a separate exploratory test we ranked moves individually. Supplying check status, reply count, capture availability and geometry after each candidate let a learned scoring layer on frozen Qwen states complete 13 of 128 puzzles. All 13 were rook endings. A linear model using those facts directly solved 42. These results show how far a one-move heuristic can go. They provide little evidence of three-move planning.

Puzzle 104 in the PGNs is the one Qwen solution whose winning first move had an unseen pattern of consequences. The model plays Kf3, then Rd5 against Kh4 or Rd1 against Kh2. Both branches finish on the third move.

### Reproduce Experiment 08

The CPU audit regenerates the exact mate tables, checks the splits, replays the saved decisions and fits the linear control. The independent table check compares the recurrences with legal moves in 96,152 symmetry classes distinguished by material and turn.

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab.mate_table
uv run --frozen python -m chess_weight_lab.mate_report
uv run --frozen pytest
```

The GPU run uses a new output directory. Training opens only `mates/lessons.json`. Evaluation reloads the selected adapters, verifies their validation answers and scores the test trees. The probe fits two scoring layers on shallow data before evaluating the deeper puzzles. The reference run used one RTX 5070.

```sh
uv run --frozen --extra gpu python -m chess_weight_lab.mate_train train results/mates
uv run --frozen --extra gpu python -m chess_weight_lab.mate_train evaluate results/mates
uv run --frozen --extra gpu python -m chess_weight_lab.mate_probe results/mates
uv run --frozen python -m chess_weight_lab.mate_report --directory results/mates --proofs
```

Run `uv run --frozen python -m chess_weight_lab.mate_data` to regenerate the puzzle files and `solutions.pgn`. The `--proofs` flag writes successful readout lines to `proofs.pgn` in the report directory. Answer indices refer to the hash-ordered legal moves at each sorted decision node. The training trace records correctness in depth order. Compile `paper/mates/figures/defenses.tex` with pdfLaTeX, then `paper/mates/main.tex` with pdfLaTeX and Biber.

## Experiment 07 · Can a model infer queen movement?

[Paper (PDF)](paper/composition/main.pdf) · [LaTeX](paper/composition/main.tex) · [Paths and model answers](composition/)

**Qwen solved 1 of 180 queen sets from square names. Supplying distances and obstruction raised that to 115.** We trained fresh attention edits on rook and bishop questions only. No queens appeared in fitting or validation. The base model may have encountered queen rules during pretraining.

Each of 60 sets asks five questions. Accept a clear straight move and a clear diagonal. Reject the two blocked versions and a move off both lines. Every answer must be correct. We repeat the test with three training seeds. The questions isolate movement on an otherwise empty board with one friendly blocker.

| Policy | Complete sets from squares | Complete sets from distances |
| --- | ---: | ---: |
| Original Qwen | 0.00% | 0.00% |
| Rook only | 1.11% | 0.00% |
| Bishop only | 1.11% | 8.89% |
| Add the independent weight updates | 0.00% | 14.44% |
| Shuffled training labels | 0.00% | 29.44% |
| Train on both pieces | 0.56% | 63.89% |
| Combine the joint model's rook and bishop answers in code | 0.00% | 72.78% |

The joint model solved 56, 55 and 4 queen sets by seed with distances supplied. Just 25 of 180 sets were correct for all three pieces. A made-up piece called *dax* scored zero complete sets under the same conditions, even with an explicit rook-or-bishop instruction.

**Can the model handle an unseen move length?** The square pairs are disjoint, but 295 of 300 test paths repeat a training distance and obstruction pattern. We held out each length from two through seven in turn. With training volume matched, the model accepted 52 of 54 valid moves, rejected all 54 blocked moves and incorrectly accepted 63 of 126 off-axis moves. Overall accuracy was 72.22%. Always rejecting a move scores 76.92% on this imbalanced test. Balanced accuracy was 80.65% versus 50.00%.

### Reproduce Experiment 07

The CPU audit regenerates paths, checks the queen rule against the union of rook and bishop attacks, recomputes selection from validation answers and scores the published traces. It includes a separate test of all 420 directed one-square moves.

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab.composition_report
uv run --frozen pytest
```

GPU reproduction starts from the pinned Qwen3-1.7B revision. Use a new output directory. The first command fits 24 adapters. The next two fit 18 each, first with unique distance descriptions and then with the primary study's training volume. Hardware and training variation can affect results.

```sh
uv run --frozen --extra gpu python -m chess_weight_lab.compose results/composition
uv run --frozen --extra gpu python -m chess_weight_lab.lengths results/composition
uv run --frozen --extra gpu python -m chess_weight_lab.lengths results/composition --matched
uv run --frozen python -m chess_weight_lab.composition_report --directory results/composition
```

Each answer bit in `composition/` records yes (1) or no (0). The adapters stay local. To regenerate `composition/paths.json` with seed 701, run `uv run --frozen python -m chess_weight_lab.composition_data`. Compile `paper/composition/figures/paths.tex` with pdfLaTeX, then `paper/composition/main.tex` with pdfLaTeX and Biber.

## Experiment 06 · Can a rook lesson transfer to other pieces?

[Paper (PDF)](paper/skills/main.pdf) · [LaTeX](paper/skills/main.tex) · [Boards and decisions](skills/) · [24 games (PGN)](skills/match.pgn?raw=true)

**All 30 proposed edits preserved every protected answer. Yet 23 scored worse on fresh rook pairs.** We started with the compact imitation edit from Experiment 05 and taught Qwen to avoid bishop and knight recaptures, then to find checks. Only the smallest defense edit on seed 31 passed validation. All three checkpoints retained the 3,958 protected answers. None accepted a checking edit.

| Policy | Rook defense | Pawn blocker | Bishop defense | Knight defense | Give check | Queen defense | Queen check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Qwen | 1.56% | 3.12% | 5.47% | 3.91% | 1.56% | 3.12% | 6.25% |
| Experiment 05 parent | 76.04% | 34.38% | 8.07% | 8.07% | 5.47% | 36.72% | 1.30% |
| Shared edit | 75.78% | 34.38% | 8.33% | 8.33% | 5.21% | 36.20% | 1.56% |
| Without protection | 5.47% | 5.99% | 9.38% | 11.46% | 13.80% | 7.29% | 11.46% |
| Separate edits | 76.04% | 34.38% | 18.49% | 19.79% | 20.83% | 7.03% | 14.84% |

Each column contains 128 unseen pairs evaluated across three seeds. One piece changes square and the correct move reverses. Both answers must be right. Independent fair guesses solve 25% of pairs on average. We held out queens as defenders and checking pieces. Fresh move pairs reduce direct reuse within the study. They cannot exclude related examples in pretraining or establish pure reasoning.

The unprotected updates lost 1,950 saved answers. In an exploratory test, a hand-written selector kept the parent for rook defense and used separate edits for other defenses and checks. These experts solved every training pair. On unseen queen pairs with two straight recaptures, the parent solved 62 of 126 trials and the defense expert solved four.

**The edited model scored 13/24 against original Qwen** with two wins, 22 draws and no losses. Both wins came from opening eight, games 15 and 16. Seed 61 played those games without accepting either new edit. The match compares cumulative edits with the original and gives no evidence that this experiment improved playing strength. The edited player found mate in one on 2 of 42 opportunities, the original on 0 of 93.

Each side played both colors from 12 seeded starts with identical legal move lists at identical positions. We used no search, clock or move cap. We claim draws at the current position on threefold repetition or the fifty-move threshold. The 95% interval for the edited score was 50.00–62.50%, resampling opening pairs.

### Reproduce Experiment 06

The CPU report checks the boards, replays edit selection from the saved decisions and verifies every game from its opening to its result. It needs no model download.

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab.skill_report
uv run --frozen pytest
```

For GPU training and play, first run Experiments 02 through 05 with matching checkpoints. Start with a new `results/skills` directory. The study uses one RTX 5070. Batched inference and hardware differences can affect the choices.

```sh
uv run --frozen --extra gpu python -m chess_weight_lab.skills results/obstruction results/compact results/skills --history results/self-edit --repairs results/persistent
uv run --frozen --extra gpu python -m chess_weight_lab.experts results/obstruction results/compact results/skills --history results/self-edit --repairs results/persistent
uv run --frozen --extra gpu python -m chess_weight_lab.arena results/obstruction results/skills --history results/self-edit
uv run --frozen python -m chess_weight_lab.skill_report --directory results/skills --students results/compact
```

Each `skills/seed-*.json` stores the model revision, checkpoint digests, proposals, validation decisions and test results. The `experts-*.json` files record the separate edits. Each bit records correctness on one board. To regenerate the 1,728 pairs with seed 6019, run `uv run --frozen python -m chess_weight_lab.skill_data`. Compile `paper/skills/figures/check.tex` with pdfLaTeX, then `paper/skills/main.tex` with pdfLaTeX and Biber.

## Experiment 05 · Can a chess memory shrink to one rule?

[Paper (PDF)](paper/consolidation/main.pdf) · [LaTeX](paper/consolidation/main.tex) · [Boards, fits and cold replay](consolidation/)

**A 32 KiB edit reproduced every saved decision. The rule-trained edit corrected all 1,418 remaining mistakes on those boards.** Both kept all 3,958 protected answers across three seeds. The final projection update shrank from 64–86 terms to one, a 76× reduction in pooled factor storage. The language model, attention edits and audit archive remain separate. Keeping only the leading singular term lost 247 protected answers and failed admission on every seed.

A small program searched 834 combinations of geometric features. All three runs selected the same test for a possible rook recapture. The target must share a rank or file with the rook, and the squares between them must be clear. We used that rule to label practice examples. Qwen receives just the board and two candidate moves at evaluation.

| Policy | Added pawn | Original and added | Knight blocker | Moving rook | Bishop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before Experiment 04 repairs | 22.66% | 17.97% | 11.98% | 84.90% | 4.95% |
| Full Experiment 04 memory | 27.86% | 20.05% | 12.50% | 80.47% | 7.29% |
| Copy the model's choices | 27.60% | 20.31% | 14.32% | 76.56% | 9.11% |
| Fit the rule on seen boards | 36.98% | 23.18% | 19.53% | 57.29% | 8.85% |
| Add 384 practice pairs | 28.65% | 16.67% | 16.93% | 41.93% | 11.20% |
| Shuffle the extra labels | 15.62% | 8.07% | 14.32% | 34.64% | 10.42% |
| Run the symbolic rule directly | 100% | 100% | 100% | 100% | 0% |

Each column scores 128 unseen pairs across three seeds. Both boards must be correct. The second column of scores requires all four choices before and after adding a harmless pawn. On this stricter test, the rule-trained model gained 3.12 percentage points over full memory (95% paired interval −2.86 to +9.11). Moving-rook accuracy fell 23.18 points (−28.39 to −17.97).

**The model still struggles to apply the rule consistently.** The symbolic program solved every tested rook position and abstained on every bishop position. Its search space already encodes alignment and obstruction. Even after shuffling model answers, the same rule won 1,407 of 3,000 searches. Extracting that rule alone gives little evidence of how Qwen reasons.

### Reproduce Experiment 05

The CPU audit checks admission and reload records, fits the symbolic rule, runs the permutation control and recomputes transfer scores. It uses the published data and Python 3.14.

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab.rule_report
uv run --frozen pytest
```

For GPU reproduction, run Experiments 02 through 04 below. Supply matching parent adapters, repair checkpoints and trace directories. Use a new output directory for the fit. The second process reloads every admitted edit, verifies all 1,792 decisions per seed, then evaluates fresh boards. Hardware and training variation can affect the results.

```sh
uv run --frozen --extra gpu python -m chess_weight_lab.consolidate results/obstruction results/persistent results/compact --history results/self-edit
uv run --frozen --extra gpu python -m chess_weight_lab.transfer results/obstruction results/persistent results/compact --history results/self-edit
uv run --frozen python -m chess_weight_lab.rule_report --directory results/compact --repairs results/persistent --history results/self-edit
```

Each `consolidation/seed-*.json` records one bit per board for correctness, the teacher's memory, the attempts, the replay and the test answers. The compact factor files stay local. The 32 KiB count excludes the NPZ header. To regenerate the boards with seed 5102, run `uv run --frozen python -m chess_weight_lab.rule_data`. Compile `paper/consolidation/figures/decoy.tex` using pdfLaTeX, then `paper/consolidation/main.tex` using pdfLaTeX and Biber.

## Experiment 04 · Do chess repairs survive the next edit?

[Paper (PDF)](paper/repair/main.pdf) · [LaTeX](paper/repair/main.tex) · [Boards, decisions and restart results](repair/)

**All 114 immediate repairs survived.** Across three starting checkpoints and 12 rounds each, Qwen generated 120 positions where adding a harmless pawn turned a correct answer into a mistake. The editor accepted 34 updates. One round had no mistakes. Another proposal fixed six mistakes but broke a protected answer, so the entire proposal was rejected. One of those six recovered later.

| Editor | Fixed immediately | Correct at end | Initial answers lost | Unseen altered pairs | Moving rook pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting checkpoint | — | — | — | 25.00% | 78.12% |
| 32 attention coefficients | 0/113 | 0/113 | 0 | 25.00% | 78.12% |
| Current batch only | 97/97 | 77/97 | 549 | 24.74% | 46.09% |
| Full memory, strength 1 | 116/122 | 118/122 | 0 | **31.51%** | 77.08% |
| Full memory, Qwen chooses strength | 114/120 | 115/120 | 0 | 27.34% | 74.48% |

Qwen chooses the extra pawn square and selects an edit strength from measured options. A chess library checks immediate recaptures. A numerical solver writes a low-rank update to the final feed-forward projection (6,144 inputs, 2,048 outputs). Each edit must fix **every** new counterexample and preserve **every** correct answer in its protection set. Full memory starts with 2,172 correct answers across seeds and grows after each round. A fresh process reproduced all 5,376 final decisions. The weights answer the chess prompts without consulting a table of solutions.

The editors see the same pawn placements within a seed but make different mistakes. Each test column requires both boards correct on 128 pairs per seed. To keep capture geometries separate from earlier studies, the new blocker positions use two attackers of the same type. Each starting checkpoint generates its own test pawn placements after training.

**Transfer remains uncertain.** With Qwen choosing strength, the change on unseen altered pairs was +2.34 percentage points (95% paired interval −2.60 to +7.29). Fixed strength gained 6.51 points (+2.08 to +10.94). The model still lost previously solved moving-rook pairs outside memory. These exploratory results measure a single capture decision. They do not establish an Elo gain.

### Reproduce Experiment 04

The CPU report reconstructs the admission decision after each edit. The tests also check placement legality and the saved restart results. Run from the repository root with uv and Python 3.14.

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab.repair_report
uv run --frozen pytest
```

For GPU runs, follow Experiments 02 and 03 below to create matching adapters and decision traces. The runner checks each `continue-*.npz` file against the SHA-256 digest recorded in its Experiment 03 trace. Use `--history results/self-edit` for your own traces. Omitting it selects the published traces in `recursion/`, which require the exact reference adapters. We keep model weights local.

Use a new output directory for the experiment. The first command writes the low-rank factors, attention state, memory mask and decision history after each round. The second starts an independent process, reconstructs all seen positions, verifies every answer, and replays the committed updates on held-out boards in order. It writes `recall.json`. Substitute your original checkpoint directory for `results/obstruction`.

```sh
uv run --frozen --extra gpu python -m chess_weight_lab.repair results/obstruction results/persistent --history results/self-edit
uv run --frozen --extra gpu python -m chess_weight_lab.recall results/obstruction results/persistent --history results/self-edit
uv run --frozen python -m chess_weight_lab.repair_report --directory results/persistent
```

In `repair/seed-*.json`, each bit records correctness on one board. The 1,024 initial bits follow the validation boards, then the original and modified source boards of Experiment 03. Each round appends 32 new boards and 32 modifications. A rejected proposal keeps the pre-edit answers. The CPU report gives differences in percentage points for each editor against the starting model (`arm_minus_parent_pp`) and full memory against each editor (`memory_minus_arm_pp`). Each difference includes a 95% interval from 10,000 paired resamples of positions, conditional on three seeds.

To regenerate the tracked board file with seed 4190, run `uv run --frozen python -m chess_weight_lab.repair_data`. Compile `paper/repair/figures/knights.tex` with pdfLaTeX, then `paper/repair/main.tex` with pdfLaTeX and Biber.

## Experiment 03 · Can the model fix its own mistakes?

[Three-page paper (PDF)](paper/recursion/main.pdf) · [LaTeX](paper/recursion/main.tex) · [Boards, programs and replay](recursion/)

**Qwen found its own counterexamples. Its edits failed to improve accuracy on unseen boards.** Starting from the three continued checkpoints of Experiment 02, Qwen generated a pawn square for each board and tried to break its own correct prediction. The loop found 177 failures in 1,152 attempts. Nine of 36 proposals passed validation. The final models fixed seven failures and introduced six new errors on altered boards where both predictions had been correct.

| Policy | Fresh decoys | Moving rook | Moving blocker |
| --- | ---: | ---: | ---: |
| Starting checkpoint | 7.29% | 83.07% | 52.08% |
| Self-edit | 5.47% | 83.07% | 51.30% |
| Random pawn placement | 6.51% | 82.55% | 51.04% |
| Random weight changes | 7.29% | 82.55% | 52.60% |
| Best measured step per term | 7.03% | 81.77% | 52.60% |
| Reset before each proposal | 6.77% | 82.03% | 53.39% |

Each score requires both captures correct on a pair of boards. Each column averages 128 pairs across three seeds. The unchanged rook percentage hides six lost pairs and six gains. On blockers the self-edited models lost ten and gained seven.

### Who does what?

- A chess rule checker restricts the added pawn to empty squares on a rook line that preserve the correct answer. Qwen generates the file and rank. The solver gets both candidate orders independently. Neither Stockfish nor backpropagation runs in this loop.
- The same model writes four signed steps per round using measured losses on its verified errors. Each step rescales one randomly selected rank-one term in an existing query or value update. The harness installs the result in blocks 25 and 26. Coefficients stay between 0.4 and 1.6 times their parent values.
- Every previously correct validation answer on both old skills must stay correct. An edit must also solve more decoy pairs or tie the count with lower loss. Eight of nine accepted edits qualified on loss alone. Test predictions are collected after selection.

A separate replay keeps the three starting models fixed. Of the same 894 correct source answers, Qwen's placements broke 179 and uniform legal placements broke 152. The difference per attempt was +2.34 percentage points (95% paired interval +0.43 to +4.25). This comparison isolates generation from subsequent changes to the solver. Intervals resample pairs and condition on these three seeds.

### Reproduce Experiment 03

From the repository root, the CPU report checks the recorded decisions and recovers the final coefficient arrays. The tests check placement validity. In each trace, `original` and `mutant` bits index the chosen move in sorted order. A `hit` bit is one for a correct answer. Each `self_minus_arm_pp` value gives a difference and paired 95% interval in percentage points.

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab.recursion_report
uv run --frozen pytest
```

For a new GPU run, first generate `results/obstruction` with the Experiment 02 training commands below. Supply an unused output directory. Replay checks the parents against their recorded scores, reinstalls the final writes, tests the generated boards again and writes `repairs.json`. The reference run used one RTX 5070. Results can vary with hardware.

```sh
uv run --frozen --extra gpu python -m chess_weight_lab.recursive results/obstruction results/self-edit
uv run --frozen --extra gpu python -m chess_weight_lab.replay results/obstruction results/self-edit
uv run --frozen python -m chess_weight_lab.recursion_report --directory results/self-edit
```

The 704 pairs in `recursion/scenes.json` use distinct capture geometries, counting color-reversed vertical mirrors together. They exclude Experiment 02 geometries. To rebuild that tracked file with seed 7817, run `uv run --frozen python -m chess_weight_lab.scenes`. Compile `paper/recursion/figures/mutation.tex` with pdfLaTeX before compiling `paper/recursion/main.tex` with pdfLaTeX and Biber.

## Experiment 02 · Can the model spot a recapture?

[Read the paper (PDF)](paper/counterfactual/main.pdf) · [LaTeX](paper/counterfactual/main.tex) · [Positions and scores](counterfactual/)

**Repeated training taught a narrow skill.** Each pair presents the same two legal captures on two different boards. The safe move switches. The model sees each board separately and has to get both right. Each entry averages three seeds, except the frozen baseline.

| Stage one | Rook pairs (192) | Unseen bishop pairs (128) |
| --- | ---: | ---: |
| Frozen | 3.1% | 3.1% |
| One round | 68.8% | 8.1% |
| Shuffled training labels | 38.4% | 8.3% |
| Uniform training | 87.7% | 9.9% |
| Extra weight on mistakes | 87.2% | 7.8% |

We trained rank-eight updates to the query and value matrices in attention blocks 25 and 26 (zero-based). The output head stayed frozen. When either answer was wrong, the pair received three times the relative weight next round. This gave a difference of −0.52 percentage points against uniform training (paired 95% interval −2.95 to +1.91). Both methods used eight rounds and selected the lowest validation loss. Stockfish supplied external supervision. The model did not write its own updates.

### Does the first skill help with a second?

On 169 of the first 192 rook pairs, comparing ranks and files alone identifies the answer on both boards. In an exploratory follow-up, both pawns line up with a fixed rook. A friendly pawn blocks one line. The decoy set adds another friendly pawn beyond the other target. Both pawns change squares in decoy pairs.

| Stage two | One blocker (128) | Fresh rook pairs (128) | Decoy (96) |
| --- | ---: | ---: | ---: |
| Before stage two | 2.1% | 90.1% | 8.0% |
| Fresh start | 55.5% | 72.1% | 10.8% |
| Continued edits | 54.2% | 81.8% | 6.6% |

Both arms saw the same mix of blocker and rook examples. Continuing preserved more of the first skill than starting fresh, with more total training. It still lost 8.33 points on fresh rook pairs relative to its own starting checkpoint. The decoy results give little evidence that the model learned a general rule for blocked lines. They also confound obstruction with piece count. Neither study measures playing strength.

### Reproduce the paired experiment

Run from the repository root with uv and Python 3.14. The CPU report verifies the run and dataset links. It computes pair and board accuracy from saved margins. Each `gain_pp` lists the difference in percentage points (feedback or continuation minus that row), followed by the lower and upper 95% bootstrap limits. We resample pairs after averaging seeds 31, 61 and 97. The intervals condition on those seeds.

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab.paired_report
uv run --frozen pytest
```

The GPU commands need two new output directories. A single RTX 5070 ran both stages. Peak allocated tensor memory was 5,342 MiB. Each run saves local low-rank factors and `run.json`. The full model reproduced all 9,984 held-out board margins across the 15 selected checkpoints on the reference device. Floating-point results may vary across machines.

```sh
uv sync --locked --extra gpu
uv run --frozen --extra gpu python -m chess_weight_lab.internal results/rook
uv run --frozen --extra gpu python -m chess_weight_lab.internal results/obstruction --continue-from results/rook
uv run --frozen python -m chess_weight_lab.paired_report --first results/rook/run.json --second results/obstruction/run.json
```

To rebuild the two datasets, supply a trusted Stockfish 16 binary. The second generator excludes all capture geometries in the tracked `counterfactual/pairs.json`. Both files record the binary digest. Each pair stores two FENs, two sorted UCI moves and scores indexed by board then move. Held-out pairs must pass at both 8,000 and 40,000 nodes. A negative model margin chooses the second move.

```sh
uv run --frozen python -m chess_weight_lab.pairs /path/to/stockfish pairs-local.json
uv run --frozen python -m chess_weight_lab.pairs /path/to/stockfish blockers-local.json --blocked
```

## Experiment 01 · Output weight pilot

Can a frozen language model steer repeated edits to a chess move scorer more
effectively than random selection from the same instructions?

[Read the four-page pilot (PDF)](paper/main.pdf) · [LaTeX](paper/main.tex) · [Positions](positions.json) · [Evidence](pilot/)

**Keeping accepted edits beat resetting them. The editor's advantage over random selection remains uncertain.** The paired 95% interval for the improvement over random is −2.31 to 28.32 cp when we resample both menu seeds and positions. These are move-level observations on one synthetic split. There is no estimate of playing strength.

| Scorer | 40k nodes | 200k nodes |
| --- | ---: | ---: |
| Frozen Qwen3-1.7B | 248.53 | 249.45 |
| Single trial | 248.58 | 249.25 |
| Independent edits | 255.58 | 255.07 |
| Random selection | 244.64 | 243.15 |
| **Recursive selection** | **233.40** | **231.41** |
| Supervised gradient | 229.32 | 227.59 |
| Always pick B, shuffled menu | 226.08 | 223.72 |
| Replay the next seed's letters | 242.72 | 241.25 |
| Highest-value victim, least-value mover | 159.65 | 156.35 |

Entries give mean capped centipawn loss (lower is better). The last three rows, the deeper labels and the two-axis intervals are exploratory checks. The editor picked B in 94 of 200 trials. The fixed-letter check was motivated by this observation.

### Reproduce the pilot without a GPU

From the repository root, using uv and Python 3.14, run

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab report
uv run --frozen python -m chess_weight_lab check
uv run --frozen pytest
```

The report reads `pilot/moves.json` and `pilot/run.json`. Move indices are zero-based in lexicographically sorted UCI order. The check reads `controls.json` and `deep.json` from the same directory. The action log is `pilot/traces.json`. The tests verify all legal move sets, labels, the action mapping and headline estimates.

### Pilot protocol

Qwen3-1.7B scores every legal move by the difference between its Yes and No
logits. It sees the FEN, SAN and UCI move without engine feedback. A frozen
copy of the same policy selects an instruction by constrained decoding. Only
the scorer's two untied output rows change. No generated code runs.

Stockfish 16 labels all moves with 40,000 nodes per position. One board per
independent trajectory. The split contains 160 fitting boards, 64 acceptance
boards and 160 final test boards. The objective is mean loss in centipawns
relative to the top engine move, capped at 500 per position. Lower is better.

1. **Editor advantage.** Compare 20 model-selected edits with 20 random
   selections from the same menu under each of ten order seeds (0 through 9).
2. **Accumulation.** Replay the same model decisions, constructing each edit
   from the original weights. Compare the best accepted standalone edit with
   the model's cumulative checkpoint.
3. **Board dependence.** Repeat scoring after dropping FEN from every test
   prompt. SAN and the legal action set still reveal some board information.

Also report the frozen scorer, the first accepted-or-rejected trial and
a supervised output-gradient control. Gates accept strictly lower loss.
Report paired uncertainty by resampling boards after averaging over seeds.
A gain over the frozen model alone cannot establish editor advantage.
No Elo inference follows from a position test.

The editor chooses one of eight actions. Each contrasts engine-preferred moves against errors on the fit set. It selects all errors, large errors, missed captures or bad captures at either of two step sizes. The selected direction updates a two-row output projection by a rank-one change. The norm of the cumulative difference is bounded by the initial readout norm. The gradient control takes normalized softmax steps on the same readout. The pilot confines edits to the output projection.

### Run the pilot on CUDA

Install the GPU extra and use an empty directory. The first run downloads the [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e). The labeled boards are included. Stockfish is unnecessary for inference. The reference run used batch size 64 and a single RTX 5070. Lower the batch size with `--batch` if needed. Floating-point results can vary across devices.

```sh
uv sync --locked --extra gpu
uv run --frozen --extra gpu python -m chess_weight_lab run --directory results/local
uv run --frozen --extra gpu python -m chess_weight_lab move --directory results/local --seed 0 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

The run caches hidden states, saves `patches.npz` before testing, then writes the selected moves. The move command applies one recursive checkpoint to a FEN and returns a legal UCI move. It does no tree search. Keep holdout results out of checkpoint selection.

### Regenerate pilot engine evidence

Substitute the path to your trusted Stockfish 16 executable. The executable digest, generator seed and per-position node count are recorded in `positions.json`. Use the same binary to reproduce the reference labels. One thread and a fresh game identifier isolate engine searches. The second command uses the local GPU run's cached features and generates the exploratory controls and deeper scores.

```sh
uv run --frozen python -m chess_weight_lab label /path/to/stockfish results/positions.json
uv run --frozen python -m chess_weight_lab check --directory results/local --engine /path/to/stockfish
```

## Research materials

The [bibliography](paper/refs.bib) covers feedback-driven edits, self-editing, model-written search and chess representation studies. Compile `paper/figures/intervals.tex` with pdfLaTeX first, then `paper/main.tex` with pdfLaTeX and Biber. Both documents build with ops-latex. For the paired study, compile `paper/counterfactual/figures/decoy.tex` before `paper/counterfactual/main.tex` with the same tools.

Project code is licensed under [Apache-2.0](LICENSE). Third-party packages, model weights and Stockfish retain their respective licenses. Model weights and the Stockfish executable are not included.
