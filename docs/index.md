# Model Protocol Lab — documentation

Model Protocol Lab compares how a fixed local language model answers
the same fixtures under different conversation formats. It renders
candidates from a 29-family catalog and bounded BOS, prefix and
thinking-mode variations. It records exact token sequences, answers,
and response boundaries. If search has a sole winner, the lab tests it
once on separate held-out fixtures. It reports an abstention when the
evidence cannot support a choice.

This documentation is organised in four parts, by what you are trying
to do:

- **[Tutorials](tutorials/index.md)** — learning-oriented. A guided
  path through a first experiment, step by step.
- **[How-to guides](how-to/index.md)** — task-oriented. Short routes
  from a concrete job (choosing boundary IDs, authoring fixtures,
  comparing two runs) to the section that documents it.
- **[Reference](reference/index.md)** — information-oriented. The
  complete usage reference, the security and data-handling record,
  and the validation evidence.
- **[Explanation](explanation/index.md)** — understanding-oriented.
  Why the lab measures what it measures, and the design record behind
  each probe.

New here? Start with the [tutorial path](tutorials/index.md). Running
a model today? Go straight to the [usage reference](USAGE.md) — and
read it before your first run: boundary token IDs must be established
from the actual checkpoint tokenizer.

The project itself lives at
[strmt7/model-protocol-lab](https://github.com/strmt7/model-protocol-lab);
the validation record is
[VALIDATION.md](https://github.com/strmt7/model-protocol-lab/blob/main/VALIDATION.md)
and the change history is the
[CHANGELOG](https://github.com/strmt7/model-protocol-lab/blob/main/CHANGELOG.md).
