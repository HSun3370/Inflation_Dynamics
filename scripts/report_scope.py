"""Limit the PDF to the five report means (Zero, Constant, and the SPF-based ARX means);
preserve estimation archives."""
import re

ARCHIVED_MEANS = {'ARX(1,0)', 'ARX(2,0)'}


def omit_archived_table_rows(text):
    return '\n'.join(line for line in text.split('\n')
                     if not (line.startswith('|') and any(m in line for m in ARCHIVED_MEANS)))


def scope_report_text(name, text):
    # OLS specification bullets, fitted equations and diagnostics.
    text = re.sub(r'^- \*\*ARX\([12],0\)\*\*:.*\n', '', text, flags=re.M)
    text = re.sub(r'^\*\*ARX\([12],0\)\*\*:\n.*?(?=^\*\*|\Z)',
                  '', text, flags=re.M | re.S)
    # The GARCH equation appendix gives each pure AR model its own block.
    text = re.sub(r'^\*\*ARX\([12],0\)\.\*\*\n.*?(?=^\*\*ARX|\Z)',
                  '', text, flags=re.M | re.S)
    text = text.replace('Zero, Constant, ARX(1,0), ARX(1,1), ARX(2,0), ARX(2,1), and ARX(2,2)',
                        'Zero, Constant, ARX(1,1), ARX(2,1), and ARX(2,2)')
    text = text.replace('; ARX(1,0) and ARX(2,0) are pure autoregressions without the professional forecast', '')
    text = text.replace(', and ARX(1,0) and ARX(2,0) are pure autoregressions without the professional forecast', '')
    text = re.sub(r' ARX\(1,0\) and ARX\(2,0\) are pure\nautoregressions.*?inflation lags\.',
                  '', text, flags=re.S)
    text = text.replace('For ARX(1,0) and ARX(1,1)', 'For ARX(1,1)')
    text = text.replace('For ARX(2,0), ARX(2,1) and ARX(2,2)', 'For ARX(2,1) and ARX(2,2)')
    text = re.sub(r', ARX\([12],0\) [0-9.]+', '', text)
    text = text.replace('Seven types of mean processes', 'Five types of mean processes')
    text = text.replace('seven mean', 'five mean')
    text = text.replace('contains 2,800 saved results from 70,000 optimizations',
                        'contains 2,000 saved results from 50,000 optimizations')
    text = text.replace('252 reported model combinations', '180 reported model combinations')
    if re.search(r'ARX\([12],\s*0\)|ARX_[12]_0|six mean|seven mean|60,000|70,000|2,400|2,800', text):
        raise ValueError(f'{name}: archived mean or outdated search count remains in PDF text')
    return text
