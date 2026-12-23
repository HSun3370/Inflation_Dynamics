"""Presentation-only edits to the report edition; never alter fitted values."""
import re


def wrap_fitted_equations(text):
    """Wrap the long fitted GJR and ARX equations at a term boundary."""
    def wrap(match):
        body = match[1].strip()
        if '\n' in body or '=' not in body:
            return match[0]
        # Five or more terms in a fitted volatility equation, or the six-term
        # ARX(2,2) observation equation, can collide with the equation number.
        if not (body.startswith(r'\hat{\sigma}_t^2 =')
                or body.startswith(r'\ln \hat{\sigma}_t^2 =')
                or body.startswith(r'\pi_{t+1} =')):
            return match[0]
        # GARCH's signed coefficients have no space after the sign. Restrict
        # splitting to signed numeric coefficients, leaving t-1 indices alone.
        terms = re.split(r'\s+(?=[+-]\s*\d)', body)
        if len(terms) < 5:
            return match[0]
        cut = 3
        first = ' '.join(terms[:cut]).replace(' = ', ' &= ', 1)
        second = ' '.join(terms[cut:])
        return '\n$$\n\\begin{aligned}\n' + first + '\\\\\n&' + second + '\n\\end{aligned}\n$$\n'

    return re.sub(r'\n\$\$\n(.*?)\n\$\$\n', wrap, text, flags=re.S)


def polish(name, text):
    if name == 'DataSummary/README.md':
        text = text.replace('Inflation ($\\pi$)', r'Inflation ($\pi_t$)')
        text = text.replace('$SPF$ |', r'$SPF_{t-1}$ |')
        text = text.replace(r'$\pi - SPF$', r'$\pi_t-SPF_{t-1}$')
        text = re.sub(r' This is the method of the original data \(Aggregate_CPI_inflation_20230513.xls\):.*?(?=\n)', '', text)
    if name == 'GARCH/README.md':
        text = text.replace('first-order (KKT)', 'first-order Karush–Kuhn–Tucker (KKT)')
        text = text.replace('(iv) the sample log-likelihood', '(iv) their sum, the sample log-likelihood')
        # The sum of contributions is already defined once for all distributions.
        text = re.sub(r',\n\$\$\nand the sample log-likelihood is\n\$\$\n.*?\n\$\$',
                      '.\n$$', text, flags=re.S)
        # Put the mixture density and its component density on separate lines.
        text = text.replace(r'f_{\mathrm{mix}}(z) \;=\;',
                            '\\begin{aligned}\nf_{\\mathrm{mix}}(z) &\\;=\\;', 1)
        text = text.replace(r', \qquad \varphi(z;\mu,s^{2}) \;=\;',
                            ',\\\\\n\\varphi(z;\\mu,s^{2}) &\\;=\\;', 1)
        text = text.replace(r'\exp \left\{-\frac{(z-\mu)^{2}}{2 s^{2}}\right\}.',
                            '\\exp \\left\\{-\\frac{(z-\\mu)^{2}}{2 s^{2}}\\right\\}.\n\\end{aligned}', 1)
    if name == 'MeanProcess/README.md':
        # Monthly estimates immediately follow in their own article.
        text = re.sub(r'## Monthly Results\n.*', '', text, flags=re.S)
    if name == 'BEGE_GARCH/README.md':
        text, n = re.subn(r'The BEGE exercises estimate all seven mean processes:\n.*?(?=The bounds and starting-value draws of the mean parameters)',
            'Each BEGE volatility specification is paired with the seven mean processes defined in '
            'Mean Process Specification. Mean and volatility parameters are estimated jointly.\n\n',
            text, flags=re.S)
        if n != 1:
            raise ValueError(f'{name}: BEGE mean-process list not found')
    if 'garch_family_best_models.md' in name:
        frequency = 'Monthly' if 'monthly/' in name else 'Quarterly'
        text = text.replace('# Model Selection Report', f'# GARCH Model Selection ({frequency})')
        # A selection without the SPF forecast mean that equals the one over all means is
        # stated once, not printed as a second identical table.
        text = re.sub(r'(No model selected by (?:AIC|BIC) uses the SPF forecast mean), so the next '
                      r'table repeats the previous one\.\n\n\*\*Table \d+: [^\n]*without the SPF '
                      r'forecast mean[^\n]*\*\*\n\n(?:\|[^\n]*\n)+',
                      r'\1, so the selection without it is the same and is not repeated.\n', text)
        if 'table repeats the previous one' in text:
            raise ValueError(f'{name}: a repeated GARCH selection table remains')
        text = re.sub(r'\*\*Table \d+: ', '**', text)
        text = text.replace('third column of Table 1', 'third column of the parameter-bounds table below')
        # Table numbers are dropped in the report, so no numbered reference may remain.
        leftover = re.findall(r'\bTables? \d', text)
        if leftover:
            raise ValueError(f'{name}: numbered table references remain: {leftover}')
    if name.endswith('regime_switching_results.md'):
        frequency = 'Monthly' if 'results_monthly/' in name else 'Quarterly'
        # The generated selection tables have no heading of their own.
        start = text.index('Each model is selected')
        text = (text[:start] + '```{raw:typst}\n#pagebreak(weak: true)\n```\n\n'
                + f'# Regime-Switching Results ({frequency})\n\n' + text[start:])
        text = text.replace('`Sw.Dist` reflects whether $\\sigma^2$ is regime-specific.',
            '$K$ is the number of regimes. Sw.AR includes the intercept and inflation lags; '
            'Sw.SPF denotes the forecast coefficients; Sw.Dist denotes the innovation variance. '
            'Y means switching and N means shared.')
    if name.endswith('regime_switching_best_model.md'):
        frequency = 'Monthly' if 'results_monthly/' in name else 'Quarterly'
        text = text.replace('# Best Regime-Switching Model', f'# Best Regime-Switching Model ({frequency})')
    if re.fullmatch(r'BEGE_GARCH/model_selection/README(_monthly)?\.md', name):
        text = text.replace('Empirical path quantiles:', 'Empirical path quantiles (definitions in Residual Dynamics):')
    # Keep short lead-ins with the equation or table they introduce.
    labels = (r'Mean process:|BEGE volatility process:|Volatility process:|'
              r'Parameter table:|Distribution parameters:|Empirical path quantiles[^\n]*:')
    text = re.sub(r'^(' + labels + r')$',
                  lambda m: '```{raw:typst}\n#block(sticky: true)[' + m[0] + ']\n```',
                  text, flags=re.M)
    text = text.replace(r'1-10^{-6}', r'1-\delta')
    text = text.replace(r'\frac12', r'\frac{1}{2}')
    return wrap_fitted_equations(text)


# ---------------------------------------------------------------------------
# Reader-facing wording for financial economists (user request 2026-12-21).
# Applied to each staged article after the report scope is set: it removes
# software, file, storage and project-history wording and states procedures in
# econometric terms. Every passage must be found, so source drift stops the build.
# ---------------------------------------------------------------------------

def _flex(old):
    """Regex for `old` in which any run of whitespace matches any run of whitespace."""
    return r'\s+'.join(re.escape(part) for part in old.split())


def _sub(name, text, old, new, count=None):
    pattern = _flex(old)
    found = len(re.findall(pattern, text))
    if found == 0 or (count is not None and found != count):
        raise ValueError(f'{name}: wording passage found {found} times: {old[:70]!r}')
    return re.sub(pattern, lambda _: new, text)


GARCH_REPORTS = ('GARCH/results_garch_distributions/garch_family_best_models.md',
                 'GARCH/results_garch_distributions_monthly/garch_family_best_models.md')
BEGE_SELECTION = ('BEGE_GARCH/model_selection/README.md', 'BEGE_GARCH/model_selection/README_monthly.md')


def economist_wording(name, text):
    s = lambda old, new, count=None: _sub(name, text, old, new, count)
    if name == 'README.md':
        text = s('(monthly, **692 months**; the unpublished October 2025 CPI is interpolated, see the data '
                 'decision in the Data Summary)',
                 '(monthly, **692 months**; the October 2025 CPI, which BLS did not publish, is interpolated)')
        text = s('Symmetric, InflationDeflation, BadGood', 'Symmetric, Inflation/Deflation, BadGood')
        text = s('Here $k$ is the parameter count used by the estimator;', 'Here $k$ is the number of estimated parameters;')
    elif name == 'DataSummary/README.md':
        text = re.sub(r'The newly constructed quarterly and monthly data follow the construction and timing '
                      r'conventions in [^\n]*? the workbook first shared with me\. Each update is checked against '
                      r'this reference over the overlapping sample\. The updated vintage incorporates subsequent '
                      r'CPI revisions; the October 2025 interpolation is documented below\.',
                      'The quarterly and monthly data follow the construction and timing conventions of the 2023 '
                      'reference data set, which the construction reproduces over the overlapping sample; the '
                      'current data incorporate subsequent CPI revisions.', text)
        if 'workbook first shared' in text:
            raise ValueError(f'{name}: data-source paragraph changed')
        text = s('The workbook is built from two public sources:', 'The data are built from two public sources:')
        # Monthly dates in the summary tables are written 1969M2, as elsewhere in the report.
        text, n = re.subn(r'(?m)^(\| Date (?:Start|End) .*)$',
                          lambda m: re.sub(r'(\d{4})-(\d{2})', lambda d: f'{d[1]}M{int(d[2])}', m[1]), text)
        if n != 4:
            raise ValueError(f'{name}: expected four Date Start/End rows, found {n}')
        text = s('(see the data decision in the construction rules under [Data Sources and '
                 'Construction](#data-sources-and-construction))',
                 '(see the footnote to the construction rules under [Data Sources and '
                 'Construction](#data-sources-and-construction))')
    elif name == 'MeanProcess/README.md':
        text = s("use the estimation package's count of fitted mean coefficients;", 'count only the fitted mean coefficients;')
        text = s('The displayed values retain the original convention.', 'The displayed values use the regression convention.')
    elif name == 'GARCH/README.md':
        text = s('Conditional-variance recursion uses the default initialization of the estimation method.',
                 'The conditional-variance recursion starts from a backcast: an exponentially weighted average '
                 'of the first 75 squared residuals with decay factor 0.94 (its logarithm for EGARCH).')
        text = s('Each best model in the reports also lists', 'Each best model also lists')
        text = s('over the effective sample, as in the BEGE reports.', 'over the effective sample, as for the BEGE models.')
    elif name in GARCH_REPORTS:
        text = s('Start 1 is the default start of the estimation package', 'Start 1 is a standard default starting value')
        if name == GARCH_REPORTS[0]:
            text = s("inside the estimation package's bounds and constraints (second column)",
                     'inside the parameter bounds and constraints (second column)')
        text = s("at the estimation package's mean starting values", 'at the starting values of the mean parameters')
        text = s('For each model combination, the reported row uses the highest log-likelihood estimate that passes '
                 'all admissibility checks (convergence, first-order conditions, volatility and mean stationarity, '
                 'and the mixture variance ratio) across 5000 starts. If no start passes all checks, the reported row '
                 'uses the best converged start that satisfies the first-order conditions and is qualified accordingly.',
                 'For each model combination, the reported estimate has the highest log likelihood among the 5,000 '
                 'starts that pass all admissibility checks (convergence, first-order conditions, volatility and mean '
                 'stationarity, and the mixture variance ratio). If no start passes all checks, the reported estimate '
                 'is the best converged one that satisfies the first-order conditions, and it is qualified accordingly.')
        text = s('Reported in the model notation defined above.\n', '')
        text = s('For GJR-GARCH, the estimation uses the indicator coefficient $\\gamma_i-\\alpha_i$ (row '
                 '$\\gamma_i-\\alpha_i$). The negative-shock coefficient of the model specification is '
                 '$\\gamma_i = \\alpha_i + (\\gamma_i-\\alpha_i)$ (row $\\gamma_i$).',
                 'The GJR-GARCH estimation parameterizes the negative-shock loading by the indicator coefficient '
                 '$\\gamma_i-\\alpha_i$; the table reports it and the negative-shock coefficient '
                 '$\\gamma_i = \\alpha_i + (\\gamma_i-\\alpha_i)$.')
        # Model IDs are internal labels: drop that column from the best-model tables.
        text, n_head = re.subn(r'\| Model ID \| (.*)\n\|---\|', r'| \1\n|', text)
        text, n_rows = re.subn(r'(?m)^\| M\d{3} \| ', '| ', text)
        if n_head == 0 or n_head != n_rows or 'Model ID' in text:
            raise ValueError(f'{name}: Model ID column not removed cleanly ({n_head} headers, {n_rows} rows)')
    elif name.startswith('RegimeSwitching/results'):
        if not name.endswith('regime_switching_results.md'):
            text = s('Selected by AIC among the eligible estimates.', 'Selected by AIC among the admissible estimates.')
    elif name == 'BEGE_GARCH/README.md':
        text = s('mean-process menu, random-search protocol, density evaluator, and result selection rules. The '
                 'model-specific shape recursions and restrictions are reported.',
                 'mean-process menu, random-search protocol, likelihood density, and selection rules; they differ '
                 'in the shape recursions and restrictions given below.')
        text = s('Best-model collection also imposes mean-process stationarity before a BEGE estimate is eligible '
                 'for reporting.', 'A reported BEGE estimate must also satisfy mean-process stationarity.')
        text = re.sub(r'\[\^variance-band\]: The band was added on 2026-12-21\..*?(?=\n\n|\Z)',
                      '[^variance-band]: The band enters estimation as a likelihood penalty and is checked again '
                      'for every reported estimate. It matters for BEGE-EGARCH: without it, the log-shape '
                      'recursion can drive a shape to its numerical cap $e^{50}$, where the conditional variance '
                      'exceeds $10^{11}$. The estimates of the other specifications satisfy the band at every date.',
                      text, flags=re.S)
        if 'The band was added' in text:
            raise ValueError(f'{name}: variance-band footnote changed')
        text = s('using the project-wide fixed $\\sqrt{2/\\pi}$ centering convention for the magnitude term:',
                 'using the fixed centering constant $\\sqrt{2/\\pi}$ of the EGARCH models for the magnitude term:')
        text = s('constraints, and re-checked at collection.', 'constraints, and checked again for the reported estimates.')
        text = s('I run the optimizer from 10,000 random starting points and save the best result of every 25 '
                 'optimizations. Thus a report covering four mean processes contains 1,600 saved results from '
                 '40,000 optimizations.',
                 'I run the optimizer from 10,000 random starting points, in blocks of 25, and keep the best '
                 'estimate of each block. Across the four mean processes, each specification therefore has 1,600 '
                 'candidate estimates from 40,000 optimizations.')
        text = s('Every log likelihood, collection check, and standard error', 'Every log likelihood, admissibility check, and standard error')
        text = s('among the saved results that pass the selection checks:', 'among the candidate estimates that pass the admissibility checks:')
        text = s('the documented parameter and stability constraints.', 'the parameter and stability constraints stated above.')
    elif name in BEGE_SELECTION:
        text = s('among the saved results that pass the collection checks:',
                 'among the candidate estimates that pass the admissibility checks:')
    if name in (GARCH_REPORTS[1], 'RegimeSwitching/results_monthly/regime_switching_best_model.md'):
        text = re.sub(r'(?m)^(Effective sample: \**)(\d{4})-(\d{2})(?:--|–)(\d{4})-(\d{2})',
                      lambda m: f'{m[1]}{m[2]}M{int(m[3])}--{m[4]}M{int(m[5])}', text)
        if re.search(r'(?m)^Effective sample: \**\d{4}-\d{2}', text):
            raise ValueError(f'{name}: monthly sample dates not rewritten')
    return text
