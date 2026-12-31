# Chess Weight Lab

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

## Reproduce without a GPU

From the repository root, using uv and Python 3.14, run

```sh
uv sync --locked
uv run --frozen python -m chess_weight_lab report
uv run --frozen python -m chess_weight_lab check
uv run --frozen pytest
```

The report reads `pilot/moves.json` and `pilot/run.json`. Move indices are zero-based in lexicographically sorted UCI order. The check reads `controls.json` and `deep.json` from the same directory. The action log is `pilot/traces.json`. The tests verify all legal move sets, labels, the action mapping and headline estimates.

## Pilot protocol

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

The editor chooses one of eight actions. Each contrasts engine-preferred moves against errors on the fit set. It selects all errors, large errors, missed captures or bad captures at either of two step sizes. The selected direction updates a two-row output projection by a rank-one change. The norm of the cumulative difference is bounded by the initial readout norm. The gradient control takes normalized softmax steps on the same readout. This restricted instruction language leaves free-form weight programming and edits to internal layers as open experiments.

## Run the pilot on CUDA

Install the GPU extra and use an empty directory. The first run downloads the [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e). The labeled boards are included. Stockfish is unnecessary for inference. The reference run used batch size 64 and a single RTX 5070. Lower the batch size with `--batch` if needed. Floating-point results can vary across devices.

```sh
uv sync --locked --extra gpu
uv run --frozen --extra gpu python -m chess_weight_lab run --directory results/local
uv run --frozen --extra gpu python -m chess_weight_lab move --directory results/local --seed 0 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

The run caches hidden states, saves `patches.npz` before testing, then writes the selected moves. The move command applies one recursive checkpoint to a FEN and returns a legal UCI move. It does no tree search. Keep holdout results out of checkpoint selection.

## Regenerate engine evidence

Substitute the path to your trusted Stockfish 16 executable. The executable digest, generator seed and per-position node count are recorded in `positions.json`. Use the same binary to reproduce the reference labels. One thread and a fresh game identifier isolate engine searches. The second command uses the local GPU run's cached features and generates the exploratory controls and deeper scores.

```sh
uv run --frozen python -m chess_weight_lab label /path/to/stockfish results/positions.json
uv run --frozen python -m chess_weight_lab check --directory results/local --engine /path/to/stockfish
```

## Research materials

The [bibliography](paper/refs.bib) covers feedback-driven edits, self-editing, model-written search and chess representation studies. Compile `paper/figures/intervals.tex` with pdfLaTeX first, then `paper/main.tex` with pdfLaTeX and Biber. Both documents build with ops-latex. The strongest follow-up is to test pairs of boards where the same capture is sound in one position and loses material in the other.

Project code is licensed under [Apache-2.0](LICENSE). Third-party packages, model weights and Stockfish retain their respective licenses. Model weights and the Stockfish executable are not included.
