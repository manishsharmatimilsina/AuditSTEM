# Results

| File | What it is |
| --- | --- |
| `locked-plan.json` | Models (by file fingerprint), thresholds, sampling rule and main comparison, fixed before the test |
| `summary.csv`, `differences.csv` | The single final test on 18 reserved images: scores and differences with 95% intervals |
| `cases.csv` | The same test, one row per image, sampling pattern, method and pixel budget |
| `confirmation.json` | All of the above in one file |
| `development.json` | Tuning results on the three development images |
| `literature/` | Literature search with the Valency MCP, with references |
| `follow-up/` | Checks made after the final test. Those using the 18 test images are exploratory |

**Known timing error in the locked files.** The `seconds` columns were recorded with four jobs sharing one processor. The adaptive rows also leave out the first look at the 20% preview, so they are about 7 seconds too low. Accuracy is not affected. Use `follow-up/timing.json` for processing times.
