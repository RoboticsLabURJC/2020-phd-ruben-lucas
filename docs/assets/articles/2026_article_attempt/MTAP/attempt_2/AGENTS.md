# Instructions for Editing `attempt_2/`

When modifying `CAV_manuscript.tex` (or any LaTeX file) in `attempt_2/`:

1. **Highlight all revisions in red:** Mark ALL newly added or modified text, numbers, table headers, table cells, and captions using `\red{...}`, `\textcolor{red}{...}`, or `{\color{red} ...}` (consistent with existing revision highlights in `CAV_manuscript.tex`).
2. **Preserve existing formatting and macros:** Keep `\stk`, `sidewaystable`, `booktabs`, `siunitx` (`\SI{...}{...}`), and existing labels/citations intact.
3. **Do not bloat main result tables:** Keep Tables 5 (`tab:algorithms_benchmark_results`), 6 (`tab:ablation_benchmark_results`), and 7 (`tab:perception_comparison`) clean; place additional statistical details or supplementary metrics in dedicated paragraphs or compact separate tables.
4. **Use consistent completion terminology:** Use **Route Completion** (reaching the destination without collision or stagnation) and **Strict Success** (completion with zero collisions, zero lane invasions, and zero stagnation) consistently; do not describe runs with lane invasions as "successful".
