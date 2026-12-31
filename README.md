# Chess Weight Lab

Can a frozen language model steer repeated edits to a chess move scorer more
effectively than random selection from the same instructions?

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
