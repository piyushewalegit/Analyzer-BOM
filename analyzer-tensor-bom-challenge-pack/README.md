# BOM Extraction Challenge: candidate pack

Five drawing PDFs of a fictional company. Find every bill of materials on every page and write one JSON file per PDF.

| File | Pages | Notes |
| --- | --- | --- |
| drawing-set-1.pdf | 14 | A3, metric; 3 sheets are scans |
| drawing-set-2.pdf | 12 | 17 x 11 in, inch; 3 sheets are scans |
| drawing-set-3.pdf | 16 | A3 drawings and A4 list sheets; 2 sheets are scans |
| drawing-set-4.pdf | 13 | A3, metric; 2 sheets are scans |
| drawing-set-5-scanned.pdf | 12 | scanned images, no text layer (bonus) |

- `Analyzer-Tensor-BOM-Challenge.pdf` is the full brief.
- `sample-output.json` shows the output format (made-up values, not from these PDFs).
- `python score.py --validate YOUR_OUTPUT_FOLDER` checks your files have the right shape. It cannot tell you your score.

When we score your work we also run your program on a further drawing set that is not in this pack. Code tuned to these five files will do badly on it.

The full brief is in the challenge document you were sent.
