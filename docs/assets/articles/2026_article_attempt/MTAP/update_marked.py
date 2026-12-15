import difflib
import re

with open('attempt_1/CAV_manuscript.tex', 'r') as f1:
    lines1 = f1.readlines()

with open('attempt_2/CAV_manuscript_clean.tex', 'r') as f2:
    lines2 = f2.readlines()

s = difflib.SequenceMatcher(None, lines1, lines2)
opcodes = s.get_opcodes()

marked_lines = []

for tag, i1, i2, j1, j2 in opcodes:
    if tag == 'equal':
        marked_lines.extend(lines2[j1:j2])
    else:
        for line in lines2[j1:j2]:
            stripped = line.strip()
            if not stripped or stripped.startswith('%'):
                marked_lines.append(line)
            elif any(stripped.startswith(cmd) for cmd in [
                '\\section', '\\subsection', '\\subsubsection', '\\paragraph',
                '\\begin', '\\end', '\\label', '\\caption',
                '\\hline', '\\documentclass', '\\usepackage', '\\newif', '\\anonymous'
            ]):
                if stripped.startswith('\\abstract{'):
                    content = stripped[len('\\abstract{'):-1]
                    marked_lines.append(f"\\abstract{{\\textcolor{{red}}{{{content}}}}}\n")
                else:
                    marked_lines.append(line)
            elif stripped.startswith('\\item \\textbf{'):
                m = re.match(r'^(\s*\\item\s+\\textbf\{[^}]+\}:?)(.*)$', line)
                if m:
                    prefix = m.group(1)
                    rest = m.group(2)
                    if rest.strip():
                        marked_lines.append(f"{prefix} \\textcolor{{red}}{{{rest.strip()}}}\n")
                    else:
                        marked_lines.append(line)
                else:
                    marked_lines.append(line)
            elif stripped.startswith('\\item \\textit{'):
                m = re.match(r'^(\s*\\item\s+\\textit\{[^}]+\}:?)(.*)$', line)
                if m:
                    prefix = m.group(1)
                    rest = m.group(2)
                    if rest.strip():
                        marked_lines.append(f"{prefix} \\textcolor{{red}}{{{rest.strip()}}}\n")
                    else:
                        marked_lines.append(line)
                else:
                    marked_lines.append(line)
            elif stripped.startswith('$$') or stripped.startswith('\\[') or stripped.startswith('\\begin{equation}') or stripped.startswith('\\end{equation}'):
                marked_lines.append(line)
            else:
                if '&' in line and '\\\\' in line:
                    marked_lines.append(line)
                else:
                    indent = len(line) - len(line.lstrip())
                    ind_str = line[:indent]
                    marked_lines.append(f"{ind_str}\\textcolor{{red}}{{{stripped}}}\n")

with open('attempt_2/CAV_manuscript.tex', 'w') as f_out:
    f_out.writelines(marked_lines)

print("Marked manuscript generated successfully from clean.")
