# Data audit (2026-12-27)

Gate (plan, task 1): at least one source with graded or outcome labels must clear. **Result: none does.**

| Source | Licence shown | Labels | Verdict |
|---|---|---|---|
| cnamuangtoun/resume-job-description-fit (rev 08978e21), the public graded benchmark | None; no dataset card | Good / Potential / No Fit | Not cleared |
| niktigerbill/resume-job-description-fit-ru | CC BY 4.0 | Same labels, machine translated | Not cleared: derived from the unlicensed set above |
| med2425/resume-job-fit-merged-v1 | None | Includes LLM-generated labels | Not cleared |
| nonameee12233 and rahulrajpu676 job-resume-matching | MIT tag, but the card says "Please update the dataset license before publishing" | Scores computed from features, positives only | Not cleared: source of the text unstated, labels are not human or outcome labels |
| batuhanmtl/job_resume_fit | "other" | AI and string-match scores | Not cleared |
| holistic-ai/job-fair-resume | MIT tag, empty card | None (resumes only) | Not cleared: provenance unstated |
| lang-uk Djinni jobs and CVs (English) | MIT | None | Licence clear; no labels; CVs are real people's, anonymised |
| nusratrita/resume-job-benchmark-audit (code and ID-only labels) | MIT (repository) | Human labels by ID | Useless without the unlicensed text |
| ESCO taxonomy | Not checked | None | Not checked |

## Owner decision (2026-12-27)
All three routes: Djinni with our own labels, a synthetic corpus, and a licence request for the graded benchmark (not yet sent). Published, licensed, anonymised CVs are allowed.

## Conflict with the design (resolved above)
The design first banned real applicants while listing Djinni (anonymised CVs of real applicants). The owner chose to allow published, licensed, anonymised CVs.

Licences were read from Hugging Face cards and the GitHub API. This is not legal advice.
