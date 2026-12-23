"""Limit the PDF to the four report means (SPF forecast and the SPF-based ARX means);
preserve estimation archives.

The pure autoregressions ARX(1,0) and ARX(2,0) were archived from the report on 2026-11-14,
and the Zero mean (no conditional mean) on 2026-12-22 (user decision). Their estimates stay
in the result CSVs and in the source notes; this module removes them from the PDF text.
"""
import re

ARCHIVED_MEANS = {'ARX(1,0)', 'ARX(2,0)', 'Zero'}


def omit_archived_table_rows(text):
    return '\n'.join(line for line in text.split('\n')
                     if not (line.startswith('|') and any(m in line for m in ARCHIVED_MEANS)))


def _required(name, text, pattern, repl, flags=0):
    new, n = re.subn(pattern, repl, text, flags=flags)
    if n == 0:
        raise ValueError(f'{name}: Zero-mean passage not found: {pattern[:70]!r}')
    return new


def drop_zero_mean(name, text):
    """Remove the Zero mean, which is estimated but not reported, from the PDF text."""
    # Table rows (regime-switching results, GARCH tables, OLS-based tables).
    text = re.sub(r'(?m)^\|[^\n]*\| Zero \|[^\n]*\n', '', text)
    text = re.sub(r'(?m)^\| Zero \|[^\n]*\n', '', text)
    r = lambda pattern, repl, flags=0: _required(name, text, pattern, repl, flags)
    if name == 'README.md':
        text = r(r'; Zero has no conditional mean\.', '.')
        text = r(r'The label \*\*Zero\*\* in the mean menu means .*?\$u_t=\\pi_t\$\. ', '')
    elif name == 'MeanProcess/README.md':
        text = r(r'(?m)^- \*\*Zero\*\*:.*\n', '')
        text = r(r'Zero has no conditional mean: inflation itself is the residual, so the volatility model '
                 r'describes inflation directly\. SPF forecast uses the professional forecast as the '
                 r'conditional mean\. Neither has estimated mean coefficients\.',
                 'SPF forecast uses the professional forecast as the conditional mean and has no '
                 'estimated mean coefficients.')
        text = r(r'the Zero and SPF forecast calculations count one residual-variance parameter',
                 'the SPF forecast calculation counts one residual-variance parameter')
        text = r(r'(?ms)^\*\*Zero\*\*:\n.*?(?=^\*\*|\Z)', '')
    elif name == 'BEGE_GARCH/README.md':
        text = r(r'Zero and SPF forecast have no inflation lags, so the check does not apply\.',
                 'SPF forecast has no inflation lags, so the check does not apply.')
    elif name == 'RegimeSwitching/README.md':
        text = r(r'The mean processes are Zero, SPF forecast,', 'The mean processes are SPF forecast,')
        text = r(r'The SPF forecast mean fixes\s+\$\\mu\(S_\{t\+1\},\\mathcal\{F\}_t;\\theta\)=SPF_t\$ and Zero fixes\s+'
                 r'\$\\mu\(S_\{t\+1\},\\mathcal\{F\}_t;\\theta\)=0\$; neither has estimated mean\s+'
                 r'coefficients, so each contributes one specification, with switching\s+'
                 r'volatility only, for each number of regimes\.',
                 'The SPF forecast mean fixes $\\\\mu(S_{t+1},\\\\mathcal{F}_t;\\\\theta)=SPF_t$; it has no '
                 'estimated mean coefficients, so it contributes one specification, with switching '
                 'volatility only, for each number of regimes.')
        text = r(r'For\s+the\s+SPF\s+forecast\s+and\s+Zero\s+means,\s+the\s+mean\s+is\s+fixed',
                 'For the SPF forecast mean, the mean is fixed')
        text = r(r'; for Zero, the residuals are \$\\pi_\{t\+1\}\$\.', '.')
    elif 'garch_family_best_models.md' in name:
        text = r(r'ARX means, \$\\pi_t-SPF_\{t-1\}\$ for the SPF forecast mean, and \$\\pi_t\$ for the Zero mean\)',
                 'ARX means and $\\\\pi_t-SPF_{t-1}$ for the SPF forecast mean)')
        text = r(r'Zero -?[0-9.]+, ', '')
        if 'monthly' not in name:
            # Mean equations of the quarterly GARCH section.
            text = r(r'for ARX models, \$\\pi_t-SPF_\{t-1\}\$ in the time indexing used below for the SPF '
                     r'forecast model, and \$\\pi_t\$ for the Zero model\.',
                     'for ARX models and $\\\\pi_t-SPF_{t-1}$ in the time indexing used below for the SPF '
                     'forecast model.')
            text = r(r'\*\*Zero \(no conditional mean\)\.\*\*\n.*?(?=\*\*SPF forecast \(professional-forecast benchmark\)\.\*\*)',
                     '', re.S)
    elif name.startswith('MeanProcess/OLS_Results'):
        text = r(r'(?ms)^\*\*Zero\*\*:\n.*?(?=^\*\*|\Z)', '')
    if re.search(r'\bZero\b', text):
        line = next(l for l in text.splitlines() if re.search(r'\bZero\b', l))
        raise ValueError(f'{name}: the Zero mean remains in the PDF text: {line[:120]!r}')
    return text


def scope_report_text(name, text):
    # OLS specification bullets, fitted equations and diagnostics.
    text = re.sub(r'^- \*\*ARX\([12],0\)\*\*:.*\n', '', text, flags=re.M)
    text = re.sub(r'^\*\*ARX\([12],0\)\*\*:\n.*?(?=^\*\*|\Z)',
                  '', text, flags=re.M | re.S)
    # The GARCH equation appendix gives each pure AR model its own block.
    text = re.sub(r'^\*\*ARX\([12],0\)\.\*\*\n.*?(?=^\*\*ARX|\Z)',
                  '', text, flags=re.M | re.S)
    text = text.replace('Zero, SPF forecast, ARX(1,0), ARX(1,1), ARX(2,0), ARX(2,1), and ARX(2,2)',
                        'SPF forecast, ARX(1,1), ARX(2,1), and ARX(2,2)')
    text = text.replace('; ARX(1,0) and ARX(2,0) are pure autoregressions without the professional forecast', '')
    text = text.replace(', and ARX(1,0) and ARX(2,0) are pure autoregressions without the professional forecast', '')
    text = re.sub(r' ARX\(1,0\) and ARX\(2,0\) are pure\nautoregressions.*?inflation lags\.',
                  '', text, flags=re.S)
    text = text.replace('For ARX(1,0) and ARX(1,1)', 'For ARX(1,1)')
    text = text.replace('For ARX(2,0), ARX(2,1) and ARX(2,2)', 'For ARX(2,1) and ARX(2,2)')
    text = re.sub(r', ARX\([12],0\) [0-9.]+', '', text)
    text = text.replace('Seven types of mean processes', 'Four types of mean processes')
    text = text.replace('seven mean', 'four mean')
    text = text.replace('contains 2,800 saved results from 70,000 optimizations',
                        'contains 1,600 saved results from 40,000 optimizations')
    text = text.replace('among the 252 model combinations', 'among the 144 model combinations')
    text = drop_zero_mean(name, text)
    if re.search(r'ARX\([12],\s*0\)|ARX_[12]_0|six mean|seven mean|five mean|60,000|70,000|2,400|2,800|'
                 r'(?:252|180) (?:reported )?model combinations', text):
        raise ValueError(f'{name}: archived mean or outdated search count remains in PDF text')
    return text
