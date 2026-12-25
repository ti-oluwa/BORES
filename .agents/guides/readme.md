# How the README is written and updated

The README tells a reader what BORES is for, what it does, how it helps and why to use it, without
selling. Read this before changing it. The reference detail belongs in `docs/`, not here.

## Voice

Write it the way FastAPI's docs and README read: a tutorial, in the owner's voice. Technical but
simple, sharp but not harsh, natural, unambiguous. Talk to the reader ("you"), use short sentences
and plain words, put the code early, and keep the back story to a few lines. No stiff, report-like
phrasing ("is meant to", "it should be noted", "the following"), no padding, no sales talk.
Write it like you are teaching someone, in natural speech. Say "You can pick how you want to
watch the run", not "Pick how to watch". Say "Let's start with the basics", "Keep in mind that",
"Don't worry, the error carries a summary". Use "you" and "it", contractions, and short
connecting phrases. Avoid clipped, telegraphic fragments and lists of bare nouns.

Do not write "blah blah: more blah" in prose. End the sentence with a full stop and start a new one,
or use brackets. Keep a colon only where it introduces a code block, a formula or a list, and in
bold labels at the start of a bullet. A semicolon is fine where it really joins two clauses.
After drafting, read each paragraph aloud: if you would not say it to a colleague, rewrite it.

## Who reads it

Reservoir engineers, students and researchers, many of whom are not software people. Explain a term
the first time it appears (black-oil, fully implicit, corner-point). Get technical in moderation,
and never bore the reader with option lists, tuning knobs or internals.

## Shape

1. Logo, badges, one-paragraph answer to "what is a reservoir simulator and what is BORES for", who it
   is for, the disclaimer, the docs link.
2. Install (short).
3. **What you can do with BORES**: one `###` section per *functionality*, named for what a person
   does ("Simulate a reservoir", "Run many cases at once"), never for a feature of the code. Each
   section is a brief statement of the idea and the problem it solves, with a runnable example where
   the idea is best shown by code.
4. Where it stands: what works, what does not, what is not validated. Keep this honest and current.
5. Development, contributing, license: short.

Call them *functionality* ("what can be done with it"), not "features".

## Rules

- At most 5000 words (`wc -w README.md`). Aim well below. Cut detail before adding a section.
- Never mention the `examples/` directory.
- Examples are **valid and copy-and-run**. Use the SPE1 deck `data/SPE1CASE1.DATA` unless the example
  needs something else. Keep them short and keyword-called.
- Every code block is **run before it is committed**: extract the python blocks, run them from the
  repository root with `.venv/bin/python` (a short `simulation_time` via `case.update(...)` keeps it
  quick), and run the process-ensemble block from a script with its `__main__` guard. A block that
  has not run does not go in. Scratch scripts live in the scratchpad, not the repo.
- Say only what is true on `main` today. Check the codemap (`.agents/codemap/`) and the code, not the
  old README or the docs site, which can describe an older API.
- State limits plainly (not validated against another simulator, unsupported deck keywords). Update
  that list whenever a limit is added or removed.
- Do not name other simulators as a justification, and do not use sales language.
- No tables of options, no per-option defaults, no platform-quirk paragraphs. Those go to `docs/`;
  when the detail is lost from the README, list the docs page for the owner to update (never edit
  `docs/` unless the owner asks).

## Updating

1. A change adds, removes or renames something a section shows: fix that section and re-run its block.
2. A new capability a user would look for: add one `###` section under "What you can do", with a
   runnable example if the idea needs one, and keep the word count under the limit.
3. A limit is lifted or found: edit "Where it stands".
4. Re-run `wc -w README.md` and every block, then commit with `docs(readme): ...`.
