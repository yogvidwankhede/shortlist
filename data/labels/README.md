# Labels

Grades 0 to 3 by job and resume ID, against [the rubric](../../docs/rubric.md). No resume or job text.

- `jobs-yogvid.jsonl`: people. Merged from about 30 graders, so the `grader` field does not identify who graded. See the note at the top of [the report](../../docs/report.md).
- `ai-claude.jsonl`: Claude Opus 5.6. Not human labels.
- `ai-chatgpt.jsonl`: OpenAI Astra 6.3. Not human labels.
- `ai-muse.jsonl`: the Muse app, which does not show a model version. Not human labels.
- `job-order.txt`: the random order the jobs were graded in.

Only `jobs-*.jsonl` files count as human labels.
