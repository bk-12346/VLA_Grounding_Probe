# VLA Language-Grounding Probe: Does SmolVLA Actually Use the Instruction?

## Problem

My multimodal RL project found that a custom vision-language fusion policy could silently
ignore language conditioning under distribution shift — success rates stayed flat across
meaningfully different instructions, and confidence scores didn't predict failure. That
result was on a system I built. The open question was whether the same failure pattern
shows up in a real, pretrained vision-language-action (VLA) model — the architecture
family actually used in current robot learning research — or whether it was specific to
my fusion design. This is an active, unresolved question in the field: independent 2025–2026
evaluations of VLA models on LIBERO have found they are "largely insensitive to language
variations" and in some cases "ignore language instructions completely" (Fei et al., 2025),
and a parallel line of work shows VLAs defaulting to vision-driven shortcuts over stated
language intent (LIBERO-CF, 2026). This project tests whether that pattern holds at the
representation level, not just in aggregate success rate, and whether it replicates on
SmolVLA (Shukor et al., 2025) specifically.

## What I Tested

I ran SmolVLA (Shukor et al., 2025; LIBERO-finetuned checkpoint) on 7 LIBERO (Liu et al.,
NeurIPS 2023) Goal-suite manipulation tasks, each
under 4 instruction conditions: the original instruction, a meaning-preserving paraphrase,
an object-referent swap (changes the correct target), and a negation (should block the
action if the model is grounding language correctly). For each of the 28 resulting
episodes I captured behavioral outcome (success/failure), the model's language embedding
(via `embed_language_tokens`), and a cross-attention summary from the vision-language
fusion layer (`forward_cross_attn_layer`) — not just aggregate success rates, but whether
the model's internal representation actually shifted when the instruction changed.
Separately, I probed action-generation confidence by resampling the flow-matching noise
5 times per task on the original instruction and measuring variance across the resulting
action chunks, to test whether the model's own uncertainty predicts task success.

## Key Finding

Language embedding similarity was *lowest* for paraphrases (0.81 average) and *highest*
for object-swaps and negations (0.89 and 0.88) — backwards from what grounded language
conditioning would predict. A meaning-preserving reword shifted the model's internal
representation more than a meaning-changing substitution did. This held in 4 of 7 tasks
individually, not just in aggregate, and two tasks (2, 4) showed almost no representational
differentiation across any perturbation type at all. This is a specific instance of the
"affirmation bias" / negation-blindness documented in CLIP-family vision-language models
(Alhamoud et al., 2025 — see Related Work below) — SmolVLA's backbone is CLIP-descended, so the failure mode
plausibly carries through into the language-conditioning pathway for action generation,
not just image-text retrieval.

Separately, action-variance under noise resampling did not predict task success — if
anything, successful tasks showed slightly *higher* variance (0.104) than failed tasks
(0.083), the opposite of what a meaningful confidence signal would show. This directly
cross-validates the calibration finding from my RL project on a different architecture
and a different confidence proxy.

The closest prior work is LIBERO-Para (Kim, 2026), which independently varies action- and
object-phrasing on LIBERO-Goal but evaluates behavior only; this project differs by
probing the representation level directly (embeddings, cross-attention) and by including
negation as a perturbation type, which is where the largest and most literature-consistent
effect showed up.

*(Caveat, stated plainly: N=1 trial per task/variant, 7 tasks, single seed per confidence
probe. This is a small, noisy sample — the per-task and aggregate patterns are consistent
with each other, but should be read as suggestive rather than statistically conclusive.
Behavioral success rate under object-swap and negation is not directly interpretable,
since the environment's success checker evaluates against the original task goal
regardless of which instruction was given.)*

## Why It Matters

Two independent signals — representation-level (embedding/attention) and behavioral-level
(confidence calibration) — point the same direction: this VLA's internal computation
doesn't reliably track what actually matters about the instruction it was given. This has
implications beyond a single benchmark number: for deployment, it's a reliability gap (the
model can't be trusted to distinguish an instruction from its negation); for evaluation
methodology, it shows why representation-level probes catch failures that success-rate
alone would miss, since embedding similarity moved even in cases where behavior didn't;
and for training, it points to a concrete fix already validated in the CLIP literature —
contrastive fine-tuning that explicitly separates negated instructions from their
affirmative counterparts. The natural next step, not attempted here given scope, is
testing whether this fix transfers into the VLA action-generation setting.

## References

- Alhamoud, K., Alshammari, S., Tian, Y., Li, G., Torr, P., Kim, Y., & Ghassemi, M. (2025).
  Vision-Language Models Do Not Understand Negation. *CVPR 2025*. arXiv:2501.09425.
- Fei, S., Wang, S., Shi, J., et al. (2025). LIBERO-Plus: In-depth Robustness Analysis of
  Vision-Language-Action Models. arXiv:2510.13626.
- *When Vision Overrides Language: Evaluating and Mitigating Counterfactual Failures in
  VLAs* (LIBERO-CF). (2026). arXiv:2602.17659.
- Kim, C. (2026). LIBERO-Para: A Diagnostic Benchmark and Metrics for Paraphrase
  Robustness in VLA Models. arXiv:2603.28301.
- Wang, G., Zhang, C., Liu, Q., et al. (2026). LIBERO-X: Robustness Litmus for
  Vision-Language-Action Models. arXiv:2602.06556.
- Shukor, M., Aubakirova, D., Capuano, F., et al. (2025). SmolVLA: A Vision-Language-Action
  Model for Affordable and Efficient Robotics. arXiv:2506.01844.
- Liu, B., Zhu, Y., Gao, C., Feng, Y., Liu, Q., Zhu, Y., & Stone, P. (2023). LIBERO:
  Benchmarking Knowledge Transfer for Lifelong Robot Learning. *NeurIPS 2023, Datasets and
  Benchmarks Track*. arXiv:2306.03310.

*(Multiple independent groups converged on closely related findings within roughly the
same 12-month window, mid-2025 through early 2026 — this is a live, unresolved problem in
the field, not a niche or already-settled question.)*
