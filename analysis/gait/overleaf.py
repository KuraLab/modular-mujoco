"""Package the Japanese report and independent panels for Overleaf."""
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent


def main():
    figures = HERE/'results/figures'
    source = (HERE/'gait.tex').read_text(encoding='utf-8')
    preamble, content = source.split(r'\begin{document}')
    main_tex = preamble[preamble.index(r'\documentclass'):].split(r'\graphicspath')[0]
    main_tex += '\\begin{document}\n\\input{gait-content}\n\\end{document}\n'
    content = content.split(r'\end{document}')[0].strip() + '\n'
    files = set((figures/'panels').glob('*.pdf'))

    def include(match):
        file = figures/match[1]
        if not file.is_file():
            raise FileNotFoundError(file)
        files.add(file)
        return r'\includegraphics[width=\linewidth]{Figures/' + file.name + '}'

    content = re.sub(r'\\includegraphics\[width=\\linewidth\]\{([^}]+)\}', include, content)
    with ZipFile(HERE/'gait-overleaf.zip', 'w', compression=ZIP_DEFLATED) as archive:
        archive.writestr('main.tex', main_tex)
        archive.write(HERE/'latexmkrc', 'latexmkrc')
        archive.writestr('gait-content.tex', content)
        for file in sorted(files):
            archive.write(file, 'Figures/'+file.name)


if __name__ == '__main__':
    main()
