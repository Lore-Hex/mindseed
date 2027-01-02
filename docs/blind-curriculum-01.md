# Blind curriculum proposal 01

**Original design.** See [the subsequent training run and evaluation](blind1b.md).
The designer received the brief below in a fresh session with no thread
history. The response is frozen verbatim, before a new model or test was
built. This does not blind the rest of the project or guarantee an unseen
evaluation. The timing and accuracy predictions are hypotheses.

## Brief

You are the independent curriculum designer. No tools or files or external search, and do not inspect any project or prior work. Use only the following training brief. Propose ONE fixed curriculum for a ~100M dense causal decoder, random initialization, 8192-piece tokenizer, 1024 context trained on exactly 1,000,000,000 token targets. It should reason robustly from provided material, generalize to unfamiliar settings, and treat external facts as retrievable separately from trustworthy evidence rather than a goal to memorize. It must train in under five minutes on 8x B300, from precomputed readable text, so no runtime generation/online teacher. Highest quality data over quantity, no upstream weights, no benchmark-specific examples or tuning. Output a concise recipe: exact integer token counts that sum to 1B, selection/generation and rejection rules for each source family, order/loss choices, and a falsifiable prediction about transfer. No benchmark names, no invented results and no proposed alternatives. Reply in under 450 words. Do not run training or change anything.

## Designer output

**Curriculum: evidence-conditioned reasoning**

Use 300M tokens of carefully selected natural language and 700M tokens of procedurally constructed, independently verifiable material. Generate everything offline, without neural teachers.

**Exact allocation** (millions of token targets)

| Source family | Early | Middle | Late | Total |
|---|---:|---:|---:|---:|
| Expository prose | 180 | 90 | 30 | 300 |
| Executable reasoning | 100 | 100 | 40 | 240 |
| Evidence-grounded inference | 60 | 90 | 50 | 200 |
| Unfamiliar systems | 40 | 90 | 60 | 190 |
| Error diagnosis and revision | 20 | 30 | 20 | 70 |
| **Total** | **400** | **400** | **200** | **1,000** |

**Selection and generation**

- **Expository prose:** Select edited explanations, instructional writing, technical manuals and worked derivations. Favor passages defining concepts locally and explaining causal relationships. Reject trivia, encyclopedic inventories, boilerplate, unsupported assertions and passages requiring missing context.
- **Executable reasoning:** Generate arithmetic, ordering, constraint satisfaction, transformations, algorithm tracing and discrete probability problems. Render verified intermediate states as concise natural-language derivations. Reject ambiguous answers, invalid intermediate steps and instances solvable through superficial formatting cues.
- **Evidence-grounded inference:** Construct miniature document collections containing relevant evidence, distractors, conflicting reports and explicit source-authority rules. Require conclusions citing supporting passages, or precise identification of missing information. Make 25% of instances underdetermined. Reject unsupported conclusions and unnecessary citations.
- **Unfamiliar systems:** Invent locally defined operators, machines, grammars, games and fictional scientific laws. Require prediction, inversion, planning and rule induction. Randomize terminology and representations independently of semantics. Reject nonidentifiable rules, redundant premises and trivial solutions.
- **Error diagnosis and revision:** Corrupt a verified derivation or introduce changed evidence. Require identification of the earliest consequential mistake and a corrected conclusion. Reject ambiguous diagnoses and cosmetic corrections.

**Construction and training**

Deduplicate natural passages and synthetic solution structures. Generate counterfactual pairs changing one decisive premise while preserving surface form. Balance answer distributions. Reserve entire generator families, compositions and rendering grammars for evaluation.

Progress from short explicit derivations to longer compositions, dispersed evidence and adversarial distractors. Shuffle within each phase. Use ordinary full-sequence causal cross-entropy, including premises and derivations, without answer masking or auxiliary losses.

Prepack exactly 1,000,000 sequences of 1,000 targets each into the 1,024-position context. Train 3,125 synchronized updates of 320,000 targets using BF16, fused attention and preloaded batches. The five-minute constraint requires **under 96 ms per update**, including amortized overhead; feasibility remains unverified.

**Falsifiable prediction:** On 1,000 held-out counterfactual pairs involving previously unseen rule systems and four balanced answer choices, the trained model will answer both members correctly on at least 50% of pairs.
