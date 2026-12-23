#!/usr/bin/env python3
"""Build the economics PDF from the canonical documents.

Run: python3 scripts/build_report.py
Requires the MyST and Typst CLIs on PATH. Estimation is never run.

The BEGE results come from the searches run with the exact BEGE density (the default since
2026-12-21, user decision); the report built from the earlier stabilized-density results is
archived in Archive/StabilizedDensity_20261221.

The PDF is self-contained: it holds the data, specifications, methods, estimation
results, and an appendix (Appendix A: GARCH-family results for every model combination).
The regime-switching methodology states only the general model, with the conditional
mean of every estimated specification written out (user request 2026-12-23; the grey
ARX(1,1) illustrations used earlier that day are removed, and the build stops if an
illustration marker remains). It links to no repository files. Since 2026-12-21 (user
decision) it prints no BEGE density evaluation and no advisor-response footnotes; the
October 2025 CPI data decision is a footnote. Every model selection is reported with and
without the SPF forecast mean (formerly "Constant"; user decision 2026-12-22). Monthly results
are printed in black like all other text (user request 2026-12-23; they were grey before), and
the build stops if a text colour rule remains. Source documentation and generated estimation
reports remain unchanged.
"""
from pathlib import Path
from datetime import date
import json
import os
import re
import shutil
import subprocess
from report_editorial import economist_wording, polish
from report_revision_notes import write_checklist
from report_scope import omit_archived_table_rows, scope_report_text

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / '_build' / 'report-source'
PDF_NAME = 'Inflation-Dynamics.pdf'
PREAMBLE = '```{raw:typst}\n#set page(margin: auto)\n```\n\n'
PREAMBLE_RE = re.compile(r'```\{raw:typst\}\n#set page\(margin: auto\)\n```\n*')
# The appendix follows the BEGE results, the last article of myst.yml. Appendix A (every
# GARCH-family combination) is generated in the staging area. The BEGE density evaluation
# (BEGE_GARCH/BEGE_Density/BEGE_Density_Exact.md) is not part of the report.
# The cross-class Model Comparison (with and without the SPF forecast mean) closes the main text.
LAST_ARTICLE = 'ModelComparison/model_comparison.md'
GARCH_APPENDIX = 'Appendix/GARCH_All_Model_Results.md'
GARCH_ALL_RESULTS = {}  # frequency -> All Model Results table, filled while staging the GARCH reports
RS_README = 'RegimeSwitching/README.md'
# Appendix headings are lettered ("Appendix A", "A.1"); a set rule in an included Typst
# file applies to that file only, so each appendix article starts with this block.
APPENDIX_NUMBERING = (
    '```{raw:typst}\n#pagebreak(weak: true)\n'
    '#set heading(numbering: (..n) => if n.pos().len() == 1 { "Appendix " + numbering("A", ..n) } '
    'else { numbering("A.1.a", ..n) })\n```\n\n'
)
# The BEGE-EGARCH specification is merged into the EGARCH subsection of the BEGE section.
EGARCH_SPEC = 'BEGE_GARCH/BEGE_EGARCH/SPECIFICATION.md'
# Reader-facing statement of the BEGE likelihood density, in place of the source notes.
# The report states only its origin, without the evaluator's tests (user decision 2026-12-21).
DENSITY_PARAGRAPH = (
    'Likelihood evaluation uses the exact BEGE density, the closed-form expression in the '
    'confluent hypergeometric function $U$. The implementation is adapted from the new exact '
    'BEGE density evaluator. Every log likelihood, collection check, and standard error of the '
    'BEGE results uses this density.')
# The October 2025 CPI data decision is printed as a footnote to the monthly-inflation
# construction rule instead of the boxed note of DataSummary/README.md.
DATA_DECISION_LABEL = 'october-2025-cpi'


def data_decision_footnote(text):
    """Move the boxed data decision of DataSummary/README.md into a footnote.

    The footnote keeps the decision and its formula (as inline math) and omits the
    *Why* and *Scope* paragraphs, which stay in the canonical README.
    """
    box = re.search(r'\n```\{raw:typst\}\n#\[\n.*?```\{important\} Data decision: (.*?)\n(.*?)\n```\n\n'
                    r'```\{raw:typst\}\n\]\n```\n', text, flags=re.S)
    if box is None:
        raise ValueError('DataSummary/README.md: data-decision box not found')
    title, body = box[1], box[2].split('\n\n*Why:*', 1)[0]
    # Display math becomes inline; a closing period moves outside the math.
    body = re.sub(r'\$\$\n(.*?)\n\$\$',
                  lambda m: '$' + m[1].strip().rstrip('.') + '$' + ('.' if m[1].strip().endswith('.') else ''),
                  body, flags=re.S)
    body = re.sub(r'\s+', ' ', body.replace('**', '')).strip()
    note = f'[^{DATA_DECISION_LABEL}]: Data decision: {title[0].lower() + title[1:]}. {body}'
    text = text[:box.start()] + '\n' + text[box.end():]
    rule = '- **Monthly inflation**: percent change of monthly CPIAUCSL.'
    text = replace_once(text, rule + '\n', rule + f'[^{DATA_DECISION_LABEL}]\n')
    return text.rstrip() + '\n\n' + note + '\n'


# The coverage tables of DataSummary/README.md (written by data_summary.py between
# "% BEGIN auto:<frequency>-coverage" markers) are folded into the figure captions.
FIGURE_CAPTIONS = {
    'quarterly': 'Quarterly inflation $\\pi_t$ and professional forecast $SPF_{t-1}$.',
    'monthly': 'Monthly inflation $\\pi_t$ and professional forecast $SPF_{t-1}$.',
}


def coverage_in_caption(text, frequency):
    """Move one coverage table (start, end, observation count) into its figure caption."""
    block = re.search(rf'% BEGIN auto:{frequency}-coverage\n(.*?)% END auto:{frequency}-coverage\n', text, re.S)
    if block is None:
        raise ValueError(f'DataSummary/README.md: {frequency} coverage table not found')
    cells = {}
    for line in block[1].splitlines():
        parts = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(parts) == 3 and parts[0] in ('Date Start', 'Date End', '#Observations'):
            cells[parts[0]] = parts[1:]
    if set(cells) != {'Date Start', 'Date End', '#Observations'}:
        raise ValueError(f'DataSummary/README.md: {frequency} coverage table changed')
    label = (lambda x: x) if frequency == 'quarterly' else (lambda x: f'{x[:4]}M{int(x[5:])}')
    span = [f'{label(cells["Date Start"][i])}--{label(cells["Date End"][i])} '
            f'({int(cells["#Observations"][i])} observations)' for i in range(2)]
    text = text[:block.start()] + text[block.end():]
    caption = FIGURE_CAPTIONS[frequency]
    return replace_once(text, caption, caption[:-1] + f'. Inflation covers {span[0]}; the professional '
                                                      f'forecast covers {span[1]}.')


# Typst layout for the report: sections run on without page breaks, paragraphs are
# compact, and tables may continue on the next page.
LAYOUT = (
    '#show par: set par(spacing: 1em)\n'
    '#show figure: set block(breakable: true)\n'
)


def replace_section(text, start, end, replacement=''):
    """Replace an explicitly named passage; fail if its source has drifted."""
    a = text.index(start)
    b = text.index(end, a) if end else len(text)
    return text[:a] + replacement + text[b:]


def replace_once(text, old, new):
    """Replace a passage that must exist; fail if its source has drifted."""
    if old not in text:
        raise ValueError(f'Report source passage not found: {old[:60]!r}')
    return text.replace(old, new)


def data_date():
    """Date the data run up to, from the record written by the data update routine."""
    vintage = json.loads((ROOT / 'DataSummary' / 'data_vintage.json').read_text())['vintage']
    d = date.fromisoformat(vintage)
    return f'{d:%B} {d.day}, {d.year}'


def remove_code_examples(text):
    # Keep MyST figures, tables, admonitions, math, and raw PDF styling.
    lines = text.splitlines(keepends=True)
    result = []
    i = 0
    while i < len(lines):
        match = re.match(r'^(`{3,}|~{3,})(.*)$', lines[i].rstrip())
        if not match:
            result.append(lines[i]); i += 1; continue
        fence, info = match.groups()
        end = i + 1
        while end < len(lines) and lines[end].strip() != fence:
            end += 1
        if end == len(lines):
            raise ValueError('Unclosed Markdown fence')
        if info.lstrip().startswith('{'):
            result.extend(lines[i:end + 1])
        i = end + 1
    return ''.join(result)


def egarch_specification():
    """BEGE-EGARCH specification as the body of the BEGE section's EGARCH subsection."""
    text = PREAMBLE_RE.sub('', (ROOT / EGARCH_SPEC).read_text())
    text = replace_section(text, '# BEGE-EGARCH Specification', 'The inflation residual is',
        'This extension of Full BEGE replaces the GJR-type shape recursions with coupled '
        'EGARCH-type recursions on the log shapes. ')
    text = replace_section(text, '## Estimation Scripts', None)
    # The variance band is stated without the comparison of the two density searches.
    # The band paragraph (the last of the specification) is stated without its history, the
    # decision date, or the BEGE-EGARCH search remark (user request 2026-12-21).
    text = replace_section(text, 'As in every BEGE specification, the estimation imposes the variance band', None,
        'As in every BEGE specification, estimation imposes the variance band: a parameter vector whose '
        'implied conditional variance leaves $[10^{-5}V,\\ 10^{5}V]$ at any date, with $V$ the sample '
        'variance of the residuals, receives a penalty value.\n')
    # The report keeps only the persistence restriction of Parameters and Stability.
    # The parameter-order display, the pointer to the BEGE parameter table (which
    # follows in the same section), and the shared-settings sentence are omitted.
    text = replace_once(text, '## Parameters and Stability', '## Persistence Restriction')
    text = replace_section(text, 'Parameter order in estimation output:', 'The persistence restriction')
    text = replace_section(text, ' The parameter bounds, random-start', '\n\n')
    # Subsections of the EGARCH subsection (level 3) are level-4 run-in headings.
    text = re.sub(r'^## ', '#### ', text, flags=re.M)
    return text.strip() + '\n\n'


def report_text(name, text):
    if name == RS_README:
        # The implementation notes (code, numerical checks, file layout, and the history of
        # the estimation decisions) stay in the source document.
        text = replace_section(text, '## Implementation Notes', None)
        # The methodology states only the general model (user request 2026-12-23).
        if re.search(r'illustration -->|ARX\(1,1\) illustration', text):
            raise ValueError(f'{RS_README}: an ARX(1,1) illustration remains in the methodology')
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    if name == 'README.md':
        text = text.replace(
            'This computational notebook documents the data construction, model specifications, estimation workflows, and best-model reporting used to study U.S. quarterly inflation dynamics.',
            'This report studies U.S. inflation dynamics through conditional mean, volatility, and regime-switching models. It presents the data, econometric specifications, estimation methods, and empirical results, with quarterly estimates as the primary focus and monthly estimates as supplementary evidence.')
        text = text.replace('This notebook is organized', 'This report is organized')
        text = replace_once(text, '\nThe following notation is used throughout:',
            '\nAppendix A lists the log likelihood, AIC, and BIC of every GARCH-family model combination.\n\n'
            'The following notation is used throughout:')
    elif name == 'DataSummary/README.md':
        text = replace_section(text, '## Routine Data Update', '### Current Vintage')
        # The report states the data date once, in the Data Coverage list; vintage
        # history, reference-workbook checks and cross-vintage notes are omitted.
        text = text.replace('### Current Vintage', '## Data Coverage')
        text = re.sub(r'^- \*\*Data vintage\*\*: .*$', f'- **Data retrieved**: {data_date()}.', text, count=1, flags=re.M)
        text = re.sub(r'^- \*\*Reference check\*\*.*\n', '', text, flags=re.M)
        text = replace_section(text, '### Comparability of Committed Results', '```{figure} cpi_inflation_quarterly.png')
        # The coverage tables are stated in the figure captions; the caption replaces the
        # sentence on the 1947 and 1969 start dates.
        text = coverage_in_caption(text, 'quarterly')
        text = coverage_in_caption(text, 'monthly')
        text = replace_once(text, 'Inflation data are available from 1947, but the professional forecast series begins in 1969.\n', '')
        text = replace_once(text, 'the value used in the current vintage is listed under [Current Vintage](#current-vintage).',
            'its value is listed under [Data Coverage](#data-coverage).')
        text = replace_once(text, 'its end date and size for the current vintage are listed under [Current Vintage](#current-vintage).',
            'its end date and size are listed under [Data Coverage](#data-coverage).')
        # The GARCH recursion-initialization paragraph is omitted from the report.
        text = replace_section(text, 'For the reported GARCH-family estimates, conditional-variance recursion starts', '\n\n')
        # The effective-sample correction footnote is omitted from the report.
        text = replace_once(text, '[^effective-sample-correction]\n', '\n')
        text = replace_section(text, '[^effective-sample-correction]: ', '\n', '')
        text = replace_section(text, 'These rules were reverse-engineered', '```{raw:typst}')
        # The monthly SPF rule names the original workbook in plain text.
        text = replace_once(text, 'This is the method of the original data, `Aggregate_CPI_inflation_20230513.xls`:',
            'This is the method of the original data (Aggregate_CPI_inflation_20230513.xls):')
        # The report's construction rules omit the inflation-shock and
        # unpublished-CPI-month items (kept in the canonical README).
        text = replace_section(text, '- **Inflation shock**', '\n\n')
        # The data decision is a footnote to the monthly-inflation rule; its Why and
        # Scope paragraphs stay only in the canonical DataSummary/README.md.
        text = data_decision_footnote(text)
        text = replace_once(text, '(not published by BLS; filled by geometric interpolation, see the data decision above)',
                            '(not published by BLS; filled by geometric interpolation)')
        text = replace_once(text, '(see the data decision under [Data Sources and Construction](#data-sources-and-construction))',
                            '(see the data decision in the construction rules under [Data Sources and Construction](#data-sources-and-construction))')
        text = text.replace('Summary statistics for the trimmed effective sample are reported below (generated by `data_summary.py`).', 'Summary statistics for the effective sample are reported below.')
        text = text.replace('Summary statistics for the trimmed monthly effective sample (generated by `data_summary.py`):', 'Summary statistics for the monthly effective sample:')
        text = replace_section(text, 'The monthly counterpart to the quarterly estimation dataset', '\n\nThe monthly effective sample',
            'For an observation $\\pi_t$, the monthly sample requires both $SPF_{t-1}$ and $SPF_{t-2}$. Forecasts are available for target months starting in **1969M1**, so the effective sample begins in **1969M2** and ends in **2026M9** (**692 observations**). The quarterly professional forecast is geometrically de-compounded into a monthly rate and is constant within each target quarter.')
    elif name == 'MeanProcess/README.md':
        text = text.replace('The OLS results below are generated by `mean_process_ols.py`.\n\n', '')
    elif name == 'MeanProcess/OLS_Results_Monthly.md':
        # As a level-2 heading the article's heading keeps the label #ols-results-monthly that
        # the regime-switching section links to (a level-1 heading becomes the article title
        # without a label). main() demotes it in the export below the mean-process section.
        text = replace_once(text, '\n# OLS Results (Monthly)\n', '\n## OLS Results (Monthly)\n')
    elif name == 'GARCH/README.md':
        text = replace_section(
            text, '## Volatility Recursion Specifications',
            '## Estimation Initialization And Collection',
            'The complete mean and volatility equations, with each set of parameter '
            'restrictions stated immediately after its equation, are given with the '
            'quarterly GARCH results. Those specifications also apply to the monthly '
            'results.\n\n',
        )
        text = replace_section(text, '### Running the search on the CBS Grid', '## Log-Likelihood Specifications')
        # The delta-method standard error of the GJR negative-shock coefficient is standard.
        text = replace_section(text, ' For GJR-GARCH, `arch` estimates the indicator form', '## Log-Likelihood Specifications', '\n\n')
        text = replace_section(text, 'The GARCH-family estimation is executed', 'The reported estimate for a combination',
            'Parameters are estimated by constrained maximum likelihood using SLSQP and **5,000 starting points per model combination**. Initial values are drawn within the parameter bounds and stationary region; volatility persistence and inflation-lag AR roots are restricted below $1-10^{-6}$ in modulus.\n\n')
        text = replace_section(text, 'The second check is needed', 'Standard errors are robust',
            'First-order checks screen out steep likelihood ridges that can otherwise be mistaken for maxima. Up to five local restarts are used before rejecting a candidate. The mixture variance-ratio restriction prevents near-degenerate components from generating spurious likelihood improvements. If no estimate passes all checks, the best converged first-order-valid estimate is reported with a qualification. Conditional-variance recursion uses the default initialization of the estimation method.\n\n')
        text = replace_section(text, 'The same estimation menu', None,
            'The monthly analysis uses the same three volatility families, seven mean processes, three innovation distributions, and 5,000 starting points per combination as the quarterly analysis. The effective sample is the monthly effective sample described in the Data Summary. All model restrictions and selection criteria are identical across frequencies.\n')
        text = text.replace('## Estimation Initialization And Collection', '## Estimation and Inference')
        text = replace_once(text, "Standard errors are robust (sandwich) and are computed only for each combination's reported estimate.",
            "Standard errors are robust (sandwich) and are computed only for each combination's reported estimate. For estimates on parameter bounds or active constraints, the usual normal approximation may fail, so these standard errors require caution.")
    elif name == RS_README:
        # MyST resolves a link to another article's implicit heading only as a label link.
        text = replace_once(text, '](../MeanProcess/OLS_Results_Monthly.md#ols-results-monthly)', '](#ols-results-monthly)')
        # The samples are stated in the section introduction, so the closing Data Frequency
        # subsection (a near-empty page in the report) is omitted.
        text = replace_section(text, '## Data Frequency', None, '\n')
        # The procedure is the authors' own, so the report describes it without a citation.
        text = replace_section(text, 'The identification and likelihood-maximization procedure follows',
            'The methodology is stated for the general model',
            'I estimate Gaussian regime-switching versions of the inflation mean processes below, with '
            'unconditional initial regime probabilities, variance-based regime labeling, multiple initial '
            'parameter vectors, and final-solution perturbation checks. The quarterly estimates use the '
            'effective sample 1969Q2--2026Q3 (230 observations) and the monthly estimates 1969M2--2026M9 '
            '(692 observations); the specification menu, estimation procedure, and admissibility criteria '
            'are identical across frequencies.\n\n')
        if re.search(r'Bekaert|the paper', text):
            raise ValueError(f'{name}: citation of the paper remains in the report edition')
    elif name == 'BEGE_GARCH/README.md':
        # File names, the stabilized-density option and its folders stay in the source notes.
        text = replace_section(text, 'Likelihood evaluation uses the exact BEGE density',
                               '\n\n## Selection and Reporting', DENSITY_PARAGRAPH)
        text = replace_once(text, ', both from the 2026-10-20 data vintage.', '.')
        # The report states the search size without its job/draw layout.
        text = replace_section(text, 'For each BEGE specification and mean process, I randomly sample',
            '\n\nThe table below summarizes',
            'For each BEGE specification and mean process, I run the optimizer from 10,000 random '
            'starting points and save the best result of every 25 optimizations. Thus a report covering '
            'seven mean processes contains 2,800 saved results from 70,000 optimizations.')
        # The parameter table is printed without the log-shape cap row and without
        # its notes; the mean-start symbols are defined in the lead-in instead.
        text = replace_once(text, '| Log-shape cap | $\\ln p_t,\\ln n_t\\le50$ in BEGE-EGARCH | --- |\n', '')
        text = replace_section(text, 'Notes:\n\n- $U[a,b]$ is the uniform distribution', '## Density Evaluation')
        text = replace_once(text, 'parameter. Constant BEGE is maximized',
            'parameter. In the mean-process rows, $\\hat\\theta_j$ and $\\widehat{SE}_j$ are the OLS estimate '
            'of mean parameter $j$ and its HAC(12) standard error. Constant BEGE is maximized')
        # The rough standard errors are described briefly; the README lists the method chain.
        text = replace_section(text, 'Every reported parameter receives a standard error.', '$<0.0001$.',
            'Every reported parameter receives a standard error. An estimate on a bound of its admissible '
            'range, or one whose sandwich standard error is not numerically identified, receives a rough '
            'standard error marked with $\\dagger$, because the usual normal approximation does not apply '
            'there; the note under its parameter table states how it is computed. Standard errors below '
            'the display precision are shown as ')
        text = replace_once(text, 'twice on the 2026-10-20 data vintage, once with', 'twice, once with')
        # The EWMA-bound footnote and the clause it explains are omitted (user request 2026-12-21).
        text = replace_once(text, '; no EWMA variance-path bound is imposed.[^ewma-bound]', '.')
        text = replace_section(text, '[^ewma-bound]: ', '\n\n', '')
        # The report states the variance band without the density comparison of the source notes.
        text = replace_once(text, ': with the exact density, its log-shape recursion', ': its log-shape recursion')
        text = replace_once(text, 'The band binds for no estimate of the other searches, under either density, so',
                            'The band binds for no estimate of the other searches, so')
        # The script and file names behind the cross-specification comparison stay in the README.
        text = replace_section(text, 'The cross-specification comparison is produced by', '\n\n')
        text = text.replace('The by-mean best\nrows remain available in the CSV outputs linked from each report. ', '')
        text = text.replace('using the four-point\ncentered finite-difference method implemented by\n`statsmodels.tools.numdiff.approx_hess`.', 'using four-point centered finite differences.')
        text = text.replace('the collector uses an', 'inference uses an')
        text = replace_section(text, '### BEGE-EGARCH (extension)\n', '## Estimation and Random Starts',
                               '### BEGE-EGARCH (extension)\n\n' + egarch_specification())
    if 'garch_family_best_models.md' in name:
        text = omit_archived_table_rows(text)
        # Selection tables have one row per distribution and family; a selected archived
        # pure-AR mean would silently drop a row, so require all nine rows.
        for table in re.findall(r'^\| Distribution \| Family \| Order \|.*?(?=\n\n|\Z)', text, re.M | re.S):
            if len(table.splitlines()) != 2 + 9:
                raise ValueError(f'{name}: a GARCH selection table lost rows to the four-mean report scope')
        # The overall selection table has one row per criterion and candidate set.
        for table in re.findall(r'^\| Criterion \| Candidate means \|.*?(?=\n\n|\Z)', text, re.M | re.S):
            if len(table.splitlines()) != 2 + 4:
                raise ValueError(f'{name}: the overall GARCH selection table lost rows to the report scope')
        text = re.sub(r', data vintage \d{4}-\d{2}-\d{2}\)', ')', text)
        # The table of every model combination is printed in Appendix A.
        start, end = '## All Model Results', '## Best Models by Criterion and Volatility Family'
        section = text[text.index(start):text.index(end)]
        n_models = sum(1 for line in section.splitlines()
                       if line.startswith('| ') and not line.startswith('| Distribution |'))
        if n_models == 0:
            raise ValueError(f'{name}: no rows in the All Model Results table')
        frequency = 'monthly' if 'results_garch_distributions_monthly/' in name else 'quarterly'
        GARCH_ALL_RESULTS[frequency] = section[len(start):].strip()
        text = replace_section(text, start, end,
            f'{start}\n\nThe log likelihood, AIC, and BIC of all {n_models} estimated model '
            f'combinations are listed in [Appendix A](#appendix-garch-{frequency}).\n\n')
        if 'results_garch_distributions_monthly/' in name:
            equations = (
                'The mean equations, volatility equations, innovation distributions, and '
                'parameter restrictions are identical to those stated with the quarterly '
                'GARCH results and are not repeated here.\n\n'
            )
        else:
            equations = (ROOT / 'GARCH' / 'report_model_equations.md').read_text()
            if not equations.startswith(PREAMBLE):
                raise ValueError('GARCH report equations must retain the Typst preamble')
            equations = equations[len(PREAMBLE):] + '\n\n'
        # Random-start ranges: the table is printed with the quarterly results;
        # the monthly results give their own v-bar values and refer to it.
        ranges = text[text.index('## Parameter Ranges and Random Starts'):text.index('## Model Selection')]
        vbar = re.search(r'^\$\\bar v\$ denotes .*$', ranges, re.M).group(0)
        if 'results_garch_distributions_monthly/' in name:
            starts = ('Each model combination uses 5,000 starts. Start 1 is the default start of the estimation '
                      'package; starts 2--5,000 are random draws from the ranges in the random-start table of the '
                      'quarterly GARCH results. ' + vbar.replace('$\\bar v$ denotes', 'On the monthly sample, $\\bar v$,') )
            starts = replace_once(starts, 'Zero mean):', 'Zero mean), is:') + ' Reported standard errors are robust.'
        else:
            table = re.search(r'^\| Parameter \|.*?(?=\n\n)', ranges, re.M | re.S).group(0)
            table = replace_once(table, '| Parameter | `arch` bound / constraint | Random-start draw |',
                                 '| Parameter | Bounds and selection restrictions | Random-start draw |')
            table = replace_once(table, '`arch` estimates $\\gamma_i-\\alpha_i\\in[-1,2]$', 'estimated as $\\gamma_i-\\alpha_i\\in[-1,2]$')
            starts = ('Each model combination uses 5,000 starts. Start 1 is the default start of the estimation '
                      "package (Gaussian mixture: the Student's $t$ estimates plus $(p_1,\\mu_1,\\sigma_1^2)=(0.3,0.1,1)$ "
                      'when that vector is feasible). Starts 2--5,000 are random draws from the third column of Table 1. '
                      "Every draw lies inside the estimation package's bounds and constraints (second column) and inside the "
                      'stationary region, where volatility persistence and the AR roots are below $1-10^{-6}$ in modulus, '
                      'so every random start is used as drawn. Reported standard errors are robust. ' + vbar + '\n\n'
                      '**Table 1: Parameter bounds and random-start draws**\n\n' + table)
        text = replace_section(text, '## Parameter Ranges and Random Starts', '## Model Selection',
            '## Estimation\n\n' + starts + '\n\n' + equations + '\n\n')
        text = re.sub(r' and is flagged in the CSV `selection_status` column', ' and is qualified accordingly', text)
        text = text.replace('Reported in README notation. (`arch` estimates the equivalent indicator form.)', 'Reported in the model notation defined above.')
        text = text.replace('of the README specification', 'of the model specification')
        # The delta-method variance of gamma_i is standard; the report omits it (as in the GARCH section).
        text, n = re.subn(r'; its standard error uses the delta method on the same robust covariance matrix, \$[^$]+\$\.',
                          '.', text)
        # One note per GJR-GARCH detail block (AIC and BIC).
        expected = text.count('#### GJR-GARCH\n')
        if n != expected:
            raise ValueError(f'{name}: expected {expected} GJR delta-method notes, found {n}')
        text = text.replace('For GJR-GARCH, `arch` estimates', 'For GJR-GARCH, the estimation uses')
        text = text.replace("`arch` estimates", 'The estimation uses')
    if re.fullmatch(r'BEGE_GARCH/([^/]+_BEGE|BEGE_EGARCH)/README(_monthly)?\.md', name):
        # The report compares BEGE models by AIC and BIC (BEGE_GARCH/model_selection);
        # the per-specification likelihood-best pages are not part of it.
        raise ValueError(f'{name}: per-specification BEGE pages are not exported to the report')
    if re.fullmatch(r'BEGE_GARCH/model_selection/README(_monthly)?\.md', name):
        # The density is stated once, in the BEGE section.
        text = replace_section(text, 'Density: every likelihood, collection check and standard error below',
                               'Each BEGE specification is estimated with each of')
    if name in ('RegimeSwitching/results/regime_switching_best_model.md',
                'RegimeSwitching/results_monthly/regime_switching_best_model.md'):
        # The report prints the distribution over dates of the conditional mean, variance,
        # skewness, and kurtosis defined in the methodology, without the sample-averaged
        # moments (source notes only) and the empirical-CDF figure.
        text = replace_section(text, '## Unconditional and Sample-Averaged Moments',
                               '## Empirical Distributions of Conditional Moments')
        text = replace_once(text, 'The table and empirical CDFs describe', 'The table describes')
        text = replace_section(text, 'The average conditional skewness or kurtosis generally differs',
                               '## Conditional Variance and the Jump Term')
    text = polish(name, text)
    # Remove executable examples, retaining equations, tables, figures and colour rules.
    text = remove_code_examples(text)
    # Replace residual source paths with reader-facing descriptions.
    text = re.sub(r', `Aggregate_CPI_inflation_(Quarterly|Monthly)\.pkl`', '', text)
    text = text.replace('`arch` convergence flag 0', 'a zero convergence flag')
    text = text.replace('`arch`', 'the estimation package')
    text = text.replace('`NA`', 'unavailable')
    text = text.replace(' (Median_PGDP_Level.xlsx)', '').replace(' (`Median_PGDP_Level.xlsx`)', '')
    text = text.replace('`Aggregate_CPI_inflation_20230513.xls`', 'the 2023 reference data')
    text = text.replace('2026-10-20 .', '2026-10-20.')
    text = text.replace('and give statistical summary', 'and presents summary statistics')
    text = text.replace('BEGE_GARCH/README.md', 'the BEGE methodology section')
    # Inline identifiers such as model IDs are labels, not code examples.
    text = re.sub(r'(?<!`)`([^`\n]+)`(?!`)', r'\1', text)
    # The page margin is set once for the whole report (see LAYOUT); a per-article
    # page rule would start every article on a new page.
    text = PREAMBLE_RE.sub('', text)
    text = re.sub(r'\n{4,}', '\n\n\n', text).lstrip()
    # Advisor-response footnotes are no longer added (user decision 2026-12-21);
    # the responses stay in RevisionResponses/README.md.
    # Reader-facing wording for the report's audience of financial economists.
    return economist_wording(name, scope_report_text(name, text))


def compact_layout(typ):
    """Lay out MyST's Typst export compactly; only the title page keeps the template's wide margin."""
    if '\n#pagebreak()\n' not in typ:
        raise ValueError('MyST Typst export no longer separates articles with page breaks')
    typ = typ.replace('\n#pagebreak()\n', '\n')
    typ = replace_once(typ, '#import "myst-imports.typ": *\n', '#import "myst-imports.typ": *\n' + LAYOUT)
    first = re.search(r'^#include "(.+)"$', typ, re.M)
    # Keep the title/abstract/roadmap on one page. Put the notation at the
    # beginning of the normal-width body, rather than spilling the title-page
    # margin onto a mostly empty second page.
    intro = STAGE / 'exports' / first[1]
    before, marker, notation = intro.read_text().partition('The following notation is used throughout:')
    if not marker:
        raise ValueError('Introductory notation block not found')
    intro.write_text(before.rstrip() + '\n')
    (STAGE / 'exports' / 'report-notation.typ').write_text(
        '#import "myst-imports.typ": *\n\n*Notation and reporting conventions.*\n\n'
        + marker + notation)
    return typ.replace(first[0] + '\n', first[0] +
        '\n\n#set page(margin: auto)\n#include "report-notation.typ"\n', 1)


def sample_line(frequency):
    """Effective-sample sentence from the record written by the data update routine."""
    v = json.loads((ROOT / 'DataSummary' / 'data_vintage.json').read_text())[frequency]
    label = lambda x: x if frequency == 'quarterly' else f'{x[:4]}M{int(x[5:])}'
    return f'Effective sample: {label(v["start"])}--{label(v["end"])} ({v["nobs"]} observations).\n\n'


def write_garch_appendix():
    """Appendix A: log likelihood, AIC, and BIC of every GARCH-family combination."""
    if set(GARCH_ALL_RESULTS) != {'quarterly', 'monthly'}:
        raise ValueError('Both GARCH reports must be staged before Appendix A is written')
    # Appendix A is the first appendix: restart the heading counter so it is lettered A.
    numbering = APPENDIX_NUMBERING.replace('#pagebreak(weak: true)\n', '#pagebreak(weak: true)\n#counter(heading).update(0)\n')
    text = (numbering +
            '(appendix-garch)=\n# GARCH-Family Results for All Model Combinations\n\n'
            'The tables list every estimated GARCH-family combination of innovation distribution, '
            'mean process, and volatility process. Each row reports the estimate selected for that '
            'combination from 5,000 starts, as described in the GARCH model-selection sections, '
            'with its log likelihood, AIC, and BIC.\n\n'
            '(appendix-garch-quarterly)=\n## Quarterly\n\n'
            + sample_line('quarterly') + GARCH_ALL_RESULTS['quarterly'] + '\n\n'
            '(appendix-garch-monthly)=\n## Monthly\n\n'
            + sample_line('monthly') + GARCH_ALL_RESULTS['monthly'] + '\n')
    text = scope_report_text(GARCH_APPENDIX, text)
    target = STAGE / GARCH_APPENDIX
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def prepare():
    write_checklist()
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    config = (ROOT / 'myst.yml').read_text()
    articles = re.findall(r'^        - file: (.+?)\s*$', config, re.M)
    if articles[-1] != LAST_ARTICLE:
        raise ValueError(f'The model comparison ({LAST_ARTICLE}) must be the last article; '
                         'Appendix A follows it.')
    # Appendix A, generated below from the staged GARCH reports, follows the BEGE results.
    config = replace_once(config, f'        - file: {LAST_ARTICLE}\n',
                          f'        - file: {LAST_ARTICLE}\n        - file: {GARCH_APPENDIX}\n')
    # The BEGE-EGARCH specification appears inside the BEGE section instead.
    config = replace_once(config, f'        - file: {EGARCH_SPEC}\n', '')
    # Export Typst source, which main() lays out before compiling the PDF.
    config = replace_once(config, '    - format: pdf\n', '    - format: typst\n')
    config = replace_once(config, '      output: Inflation-Dynamics.pdf\n', '      output: exports/Inflation-Dynamics.typ\n')
    config = config.replace('Inflation Dynamics - Computational Notebook', 'Inflation Dynamics')
    config = config.replace('kind: "Computation Notebook"', 'kind: "Econometric Report"')
    config = config.replace('This repository contains computational notebooks and resources related to the study of inflation dynamics in economics.', 'An econometric analysis of U.S. inflation dynamics.')
    report_date = os.environ.get('REPORT_DATE')
    if report_date:
        # Explicit dates make exports reproducible across server time zones.
        report_date = date.fromisoformat(report_date).isoformat()
        config = config.replace('date: null', f'date: "{report_date}"')
    (STAGE / 'myst.yml').write_text(config)
    articles.remove(EGARCH_SPEC)
    GARCH_ALL_RESULTS.clear()
    for name in articles:
        source = ROOT / name
        text = source.read_text()
        if not text.strip():
            print('Empty source retained without invented content:', name)
        target = STAGE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report_text(name, text))
    write_garch_appendix()
    # Mirror image paths so figure references and relative cross-references survive.
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in {'.git', '_build', '.venv', 'venv', '.claude', '.agents', '__pycache__'}]
        for filename in files:
            source = Path(directory) / filename
            if source.suffix.lower() in {'.png', '.jpg', '.jpeg', '.svg'}:
                target = STAGE / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    print('Prepared report sources:', STAGE, flush=True)
    print('Omitted implementation examples and operational instructions.', flush=True)


def fix_links(typ):
    """Repair link targets in MyST's Typst export.

    MyST escapes Markdown characters such as `_` and `#` inside link URLs, and
    Typst keeps those backslashes in the PDF link, which breaks GitHub links.
    MyST also auto-links abbreviations that look like domain names (`Sw.AR`).
    """
    typ = re.sub(r'#link\("http://([^"/\s]+)"\)\[\1\]', r'\1', typ)
    typ = re.sub(r'(#link\(")([^"]*)("\))',
                 lambda m: m[1] + re.sub(r'\\([_#*$@~`<>\[\]])', r'\1', m[2]) + m[3], typ)
    if re.search(r'#link\("[^"]*\\', typ):
        raise ValueError('A link target in the Typst export still contains a backslash')
    return typ


def main():
    prepare()
    subprocess.run(['myst', 'build', '--typst'], cwd=STAGE, check=True)
    # MyST starts every article at level 1, so the monthly OLS results are demoted in the
    # export to a subsection of the mean-process section, beside the quarterly OLS results
    # (2026-12-23).
    monthly_ols = '\n= OLS Results (Monthly) <ols-results-monthly>\n'
    demoted = 0
    for part in (STAGE / 'exports').glob('*.typ'):
        text = fix_links(part.read_text())
        if monthly_ols in text:
            if re.search(r'^==+ ', text, flags=re.M):
                raise ValueError(f'{part.name}: the monthly OLS article has subsections to demote')
            text = text.replace(monthly_ols, '\n== OLS Results (Monthly) <ols-results-monthly>\n')
            demoted += 1
        # Monthly results are printed in black like all other text (user request 2026-12-23).
        if re.search(r'set text\(fill:', text):
            raise ValueError(f'{part.name}: a text colour rule remains; monthly results must be black')
        # Standalone bold instructions and table captions should introduce
        # content on the same page, including the filtering/smoothing steps.
        # A caption may end in a footnote (the revision responses), which stays attached.
        text = re.sub(r'^\*[^*\n]+\*(#footnote\[.*\])?$',
            lambda m: '#block(sticky: true)[' + m[0] + ']', text, flags=re.M)
        if part.name == 'lapreprint.typ':
            # The template's final counter can be stale when the long document
            # reaches Typst's layout iteration limit. Show the actual page only.
            text = replace_once(text,
                '#counter(page).display() of #counter(page).final().first()',
                '#counter(page).display()')
            text = replace_once(text, '(short-title, short-citation).join(spacer)',
                '(short-title, short-citation).filter(x => x != none).join(spacer)')
            text = replace_once(text, 'show heading: it => context {',
                'show heading: it => block(sticky: true, context {')
            text = replace_once(text, '\n  }\n\n\n  if (logo != none)',
                '\n  })\n\n\n  if (logo != none)')
        if part.name == 'myst-imports.typ':
            text = replace_once(text,
                '#import "@preview/tablex:0.0.9": tablex, cellx, hlinex, vlinex',
                (ROOT / 'scripts' / 'report_tables.typ').read_text())
        part.write_text(text)
    if demoted != 1:
        raise ValueError(f'Monthly OLS heading found in {demoted} export parts, expected 1')
    typ = STAGE / 'exports' / 'Inflation-Dynamics.typ'
    typ.write_text(compact_layout(typ.read_text()))
    pdf = STAGE / PDF_NAME
    subprocess.run(['typst', 'compile', str(typ), str(pdf)], cwd=STAGE, check=True)
    if not pdf.is_file() or pdf.stat().st_size == 0:
        raise RuntimeError('PDF compilation failed; the previous report was preserved.')
    shutil.copy2(pdf, ROOT / pdf.name)
    print('Updated:', ROOT / pdf.name)


if __name__ == '__main__':
    main()
