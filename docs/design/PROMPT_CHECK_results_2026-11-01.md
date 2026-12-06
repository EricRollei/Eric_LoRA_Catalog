# Prompt check: reliability test results and decisions (2026-11-01)

Addendum to [PROMPT_CHECK.md](PROMPT_CHECK.md).

## Test

`dev/vlm_flaw_test.py`: 130 rated sweep cells from the catalog, qwen/qwen3-vl-8b in LM Studio, one JSON question set
per image, ~3.3 s per image. Compared with Eric's own tags (`python dev/vlm_flaw_test.py --report`).

| Flaw | tagged by Eric | model caught | flagged on cells Eric left untagged |
|---|---|---|---|
| signature or watermark | 24 | 24 | 9 / 40 |
| unwanted NSFW | 16 | 15 | 9 / 40 |
| unwanted text or lettering | 21 | 11 | 3 / 40 |
| added frame or border | 17 | 10 | 4 / 40 |
| faces or hands broken | 17 | 0 | 0 |
| anatomy wrong | 24 | 3 | 2 |

- Single-call prompt score vs Eric's stars: rank correlation +0.10 (stars rate overall quality, so a weak test of
  adherence; the proper checklist method was not tested yet).
- Trigger words read back as text in the image: 6 cells ("weallstarve", "@3l1g05mk", "Raisa" ...) - evidence for the
  comma-vs-period trigger_join test.

## Decisions (Eric)

- **Signature and NSFW detection are trusted.** Eric did not tag these consistently, so the model's extra hits are more
  likely real than false alarms. Use them to save review time.
- **Faces / hands and anatomy are dropped:** unreliable, and not important to Eric.
- **Prompt adherence means:**
  1. everything described is present;
  2. described attributes are right (a blonde woman, not a brunette; a black cat, not a white one);
  3. nothing substituted or added in place of what was asked (three women instead of one, a man instead of the cat,
     no cat at all).
  Anatomy is not part of it.
- **Method change that follows:** the per-prompt checklist (step 1) carries attribute items ("the woman is blonde",
  "the cat is black") and a count item per main subject ("exactly one woman", "one cat"). The per-image step adds one
  question: "are there main subjects the prompt did not ask for, or that replace one it did?" (yes / no + what). A
  substitution or an extra main subject counts as a failed core item.
- No suggestion outlines in the review UI (2026-10-30).
