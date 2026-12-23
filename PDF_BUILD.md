# Building the econometric report

Run `python3 scripts/build_report.py` from the repository root, with `myst`
and `typst` on `PATH`. The command rebuilds `Inflation-Dynamics.pdf` without
running estimation or refreshing the data. The PDF is self-contained: since
2026-11-25 (user request, following the advisor's note that the online appendix
was not available to him) it has no online appendix and links to no repository
files; only the two public data sources are linked.

The BEGE results in the report come from the searches run with the exact BEGE
density (the default since 2026-12-21, user decision). The report states only
that the density implementation is adapted from the new exact evaluator; since
2026-12-21 (user decision) it does not print the density evaluation, whose tests
and comparison of the two densities remain in
`BEGE_GARCH/BEGE_Density/BEGE_Density_Exact.md` and
`BEGE_GARCH/BEGE_Density/new_method_test/README.md`. The report built on
2026-12-19 from the earlier stabilized-density results is archived in
`Archive/StabilizedDensity_20261221/Inflation-Dynamics.pdf`.

Set `REPORT_DATE=YYYY-MM-DD` when an explicit report date is needed, for
example when the build server's UTC date differs from the reader's local date.

## Report

The builder prepares a report edition under `_build/report-source/` from the
articles listed in `myst.yml`. It removes executable examples, operational
instructions, source-file references, and operational CSV lists, and states the data date
once (from `DataSummary/data_vintage.json`). It omits the effective-sample correction footnote and the GARCH
recursion-initialization paragraph, and its list of construction rules
omits the inflation-shock and unpublished-CPI-month items. The data decision on the
interpolated October 2025 CPI, a box in `DataSummary/README.md`, is printed as a
footnote to the monthly-inflation construction rule (user request 2026-12-21); the
footnote keeps the decision and its formula but omits the *Why* and *Scope*
paragraphs. The quarterly and monthly coverage tables (start, end, and number of
observations of inflation and of the professional forecast, written by
`data_summary.py`) are stated in the captions of the two inflation figures
instead of as tables, which replaces the sentence on the 1947 and 1969 start
dates (user request 2026-12-21). The BEGE section omits the EWMA-bound footnote
and the clause it explained (user request 2026-12-21); both stay in
`BEGE_GARCH/README.md`.

The report is written for financial economists (user request 2026-12-21).
After the report scope is applied, `economist_wording` in
`scripts/report_editorial.py` rewrites each article's software, file, storage,
and project-history wording in econometric terms. It covers:
- the reference-workbook path;
- "estimation package" defaults;
- internal model IDs, removed from the GARCH best-model tables;
- "saved results" and "collection checks";
- decision dates and earlier-version notes;
- monthly dates, written as 1969M2.

The canonical sources keep their wording. Each passage must be found, so the
build stops if a source changes. The BEGE-EGARCH variance-band paragraph is
printed without its decision date and without the search remark. It retains model equations,
estimation restrictions, result tables, figures, and report colour styling.
Canonical source documents and estimation reports retain their implementation
details.

MyST exports Typst source, which the builder lays out before compiling with
`typst`: sections run on without page breaks, only the title page keeps the
template's wide left margin, notation starts the normal-width body, and paragraph spacing is compact. Native Typst tables, adapted by `scripts/report_tables.typ`, replace the legacy tablex renderer so headers repeat only on continuation pages. Short tables stay together; headings and table lead-ins stay with the following content. The per-file `#set page(margin: auto)` preamble is
removed from the report edition, because it would start every article on a new
page.
Tables use thin horizontal and vertical rules, a light-gray header background,
and stronger rules above and below the header. A body row whose only content is
its first cell (the group labels of the GARCH and BEGE parameter-range tables)
spans the full table width. The footer shows the current page number. All text, monthly
results included, is printed in black (user request 2026-12-23; the monthly results were
printed in grey before); the builder stops if a text-colour rule reaches the Typst export.

Use this builder for the report PDF; a direct `myst build --pdf` in the
repository root exports the original computational documentation.

The PDF presents four mean processes: SPF forecast ($\hat\pi_{t+1}=SPF_t$; called
"Constant" until 2026-12-22, and still keyed `constant`/`Constant` in the saved results),
ARX(1,1), ARX(2,1), and ARX(2,2). At the user's request on 2026-11-14, the pure autoregressions
ARX(1,0) and ARX(2,0) were archived from the report, and on 2026-12-22 the Zero mean (no
conditional mean, added 2026-11-29) was dropped from it as well; its estimates remain in the
result CSVs, and the builder stops if the word Zero remains in the PDF text. Their prior discussion
and results are preserved in `Archive/PureAR_20261114/`, and estimation code
and saved results remain intact. `scripts/report_scope.py` removes these
models from the report text and adjusts the displayed counts. The GARCH
tables in Appendix A contain only the 144 combinations covered by the report,
and the builder stops if this scoping would drop a row from a GARCH selection
table. The BEGE model selection compares only the four report means.

The advisor's revision responses are maintained in
`RevisionResponses/responses.json`. Since 2026-12-21 (user decision) the PDF
prints no response footnotes; the builder only regenerates
`RevisionResponses/README.md`, the completion checklist, with
`scripts/report_revision_notes.py`. The EWMA-bound footnote of the BEGE section
is printed as written in `BEGE_GARCH/README.md`. Recheck the dated numerical
evidence of the responses when new estimates are collected.

The BEGE-EGARCH specification (`BEGE_GARCH/BEGE_EGARCH/SPECIFICATION.md`,
without its script list) is printed inside the BEGE-EGARCH subsection of the
BEGE section rather than as a separate section. Of its *Parameters and
Stability* subsection, printed as *Persistence Restriction*, the report keeps
only the persistence restriction; the parameter-order display and the pointer to
the BEGE parameter table (which follows in the same section) are omitted. The regime-switching section
describes its identification and estimation procedure without citing the BEGE
paper, which is the authors' own work; the canonical
`RegimeSwitching/README.md` keeps the citation.

The regime-switching section (user requests 2026-12-23) states only the general model
($K$ regimes, any mean process), following the appendix (General Estimation) of the
advisor's lecture slides for a single dependent variable, shifted forward one period, in
this report's notation. The general model follows slide 67 line by line: the
$1\times1$ dependent variable $\pi_{t+1}$, the exogenous variable $SPF_t$,
$\mathcal{F}_t\equiv\{\pi_t,\ldots,\pi_0;SPF_t,\ldots,SPF_0\}$, $\theta$, the latent chain
$S_{t+1}$, the function form
$\pi_{t+1}=\mu(S_{t+1},\mathcal{F}_t;\theta)+\sigma(S_{t+1};\theta)z_{t+1}$ with the
$1\times1$ standard normal shock $z_{t+1}$ (the residual given the regime over its
volatility), with the regime values $\mu_{s,t+1}$ and $\sigma_s$ defined in the list after
it; no compact equation follows. Directly after it, the conditional
mean of ARX(1,1), ARX(2,1), and ARX(2,2) is written out in each switching setting ((a)
every mean coefficient, (b) intercept and AR coefficients, (c) none), with the subscript
$S_{t+1}$ on every switching coefficient, followed by the SPF forecast mean. There are no paragraphs on the estimated specifications or on timing and no parameter-count formula, and no partial-switching block (user requests 2026-12-23). The filtering section reminds the reader that $\pi_t$ is inflation, not a transition probability. The filter
uses $P_{t+1\mid t}=g(P_{t\mid t-1},\mathcal{F}_t;\theta)$, Step 1
$P_{t+1\mid t}=\Pi'P_{t\mid t}$, Step 2 (Bayes update with $f_t$ and the Hadamard
product), the combined map, and $\ln L(\theta)$; the smoother, which the slides do not
cover, is derived in the same notation. There are no ARX(1,1) illustrations (the grey
illustrations used earlier on 2026-12-23 were removed at the user's request), and the
build stops if an illustration marker remains. In order, the PDF prints the
specification, the filter and likelihood, the smoother, estimation (MLE, EM with the
implemented transition update, starting values, identification, admissibility with the
perturbation check, search diagnostics, model selection), and the reported statistics
(conditional mean and variance with the jump term, skewness and kurtosis, persistence,
and the list of reported tables; the classification description and the RCM were removed
at the user's request on 2026-12-23). There is no
regime-switching appendix (Appendix B from 2026-12-22 to 2026-12-23). The monthly
regime-switching results page has a footnote, generated from the saved estimates, on why
the monthly log likelihoods are high (user request 2026-12-23).
The source README's Implementation Notes (file numbering of regimes,
checks, numerical settings, decision history, run commands, outputs, and the
sample-averaged moments) are not printed. Regimes are numbered from 1 in the README,
the generated pages, and the figures; the CSV files keep the estimator's 0-based
index. The results pages print the number of starts reaching each
optimum with a nesting check. The best-model pages print no unconditional regime moments and
no results given the current regime (user requests 2026-12-23). The best-model pages print, in the order of the
methodology, the comparison with nested specifications, the equation and parameters,
the transition matrix with unconditional probabilities and expected durations, the
distribution over dates of the conditional mean, variance, skewness, and kurtosis
(without the sample-averaged moments and the empirical-CDF figure of the source
pages), the jump-term table given $\mathcal{F}_t$, the sample means by regime, and the figure of
inflation with the smoothed regime probabilities. The switching blocks are listed only in the
model summary (the separate switching-block table was removed as redundant, 2026-12-23).

Presentation-only transformations in `scripts/report_editorial.py` shorten repeated
result introductions, drop table numbers, and wrap long fitted equations. When no GARCH-family
model selected by a criterion uses the SPF forecast mean, the report states that the selection
without it is the same instead of printing the identical table again. The monthly OLS results
are a subsection of the mean-process section, beside the quarterly OLS results. The
regime-switching samples are stated in the section introduction; the closing Data Frequency
subsection of the source is omitted. The BEGE path tables label the third and fourth conditional cumulants
$\kappa_{3,t}$ and $\kappa_{4,t}$; these are not standardized skewness and kurtosis.
The OLS criteria retain their saved parameter-count convention, with the adjustment
for cross-model comparison stated beside the OLS results.

GARCH equations and their adjacent constraints are maintained in
`GARCH/report_model_equations.md` and included once with the quarterly results.
The monthly results refer to these shared specifications. The quarterly Estimation subsection also prints
the random-start table (parameter bounds and draw distributions) from the
*Parameter Ranges and Random Starts* section of the quarterly results file; the
monthly Estimation subsection lists its own $\bar v$ values and refers to it. The All Model Results
table of each GARCH model-selection report (every model combination) is moved
to Appendix A; the section refers to it there.

The abstract states which model has the lowest quarterly AIC and BIC. That
sentence is written by hand; recheck it with `python ModelComparison/compare_models.py`
(project Python environment, writes `ModelComparison/model_ranking_<frequency>.csv`)
whenever collected results change.

## Model selection with and without the SPF forecast mean

Every model selection in the report is given for two candidate sets, side by side:
all report means, and the report means without the SPF forecast mean, which the OLS
regressions reject (advisor request of 2026-11-25; restored by the user on 2026-12-22
after the one-day removal of 2026-12-21). The GARCH model-selection reports
(`GARCH/estimate_garch_results.py`, rebuilt with `--report-only`) open with an overall
GARCH-family table (criterion by candidate set), followed for AIC and BIC by the
per-distribution-and-family tables over all means and without the SPF forecast mean,
and the best-model details of the families whose selection changes. The regime-switching
results table (`RegimeSwitching/estimate_regime_switching_models.py`,
`build_selection_markdown`) ends with the AIC- and BIC-selected specifications for both
sets. The BEGE selection does the same (below).

The **Model Comparison** section (`ModelComparison/model_comparison.md`, written by
`python ModelComparison/compare_models.py`) closes the main text and is the last article
of `myst.yml`. For each frequency it gives the overall AIC and BIC winners for both
candidate sets and the best model of each class (OLS, GARCH family, regime switching,
BEGE) by each criterion for both sets. It covers the report scope only (four report
means, the eight reported BEGE specifications); `model_ranking_<frequency>.csv` keeps
every admissible estimate with `mean` and `in_report` columns. Rerun it whenever
collected results change.

## BEGE results

The report prints the cross-specification BEGE comparison
(`BEGE_GARCH/model_selection/README.md` and `README_monthly.md`, written by
`BEGE_GARCH/model_selection/select_bege_models.py`) instead of the
per-specification likelihood-best pages, which favored the richest mean
(user decision 2026-11-25). For each frequency it tabulates the best admissible
estimate of every specification and report mean with $k$, LogLik, AIC, and BIC;
reports the AIC- and BIC-selected models over all report means and without the SPF
forecast mean; and prints the parameters, standard errors, equations, and path
quantiles of each distinct selected model. Standard errors are computed only for
these models. Rerun the script after any BEGE collection. The per-specification
pages remain in the specification folders. The builder stops if one of them is
added to the export list. The BEGE *Estimation and Random Starts* section states only the search
size (10,000 starts, saving the best of every 25 optimizations); the job and
draw layout stays in `BEGE_GARCH/README.md`. Its parameter table omits the
log-shape cap row and the notes below the table (the lead-in defines the
mean-start symbols instead), and the Standard Errors subsection describes the
rough standard errors in one sentence; the README keeps all of these details.

## Appendix

The appendix follows the Model Comparison, starts on a new page, and is lettered
(Appendix A, A.1, ...).

- **Appendix A** (generated in the staging area from the two GARCH reports)
  lists the log likelihood, AIC, and BIC of every GARCH-family combination,
  quarterly and monthly. The GARCH sections link to it. It follows the last
  article of `myst.yml`, the Model Comparison.
- The BEGE density evaluation (`BEGE_GARCH/BEGE_Density/BEGE_Density_Exact.md`),
  Appendix B until 2026-12-21, is no longer part of the report (user decision).

The former `OnlineAppendix/` folder was removed on 2026-11-25; its contents
became the report's appendices.

The symmetric-p/full-n and positive-only-p/full-n result pages (both frequencies)
and their comparison were withdrawn from the PDF at the user's request on
2026-11-15. Their methodology and overview references are also excluded. The saved results and preceding PDF
are preserved under `Archive/RestrictedFull_results_withdrawn_20261115/`.
The export article list excludes these result pages. The restricted-results
refinement script stops while its `report_withdrawn.json` marker exists, to
prevent inadvertently republishing the withdrawn results.
