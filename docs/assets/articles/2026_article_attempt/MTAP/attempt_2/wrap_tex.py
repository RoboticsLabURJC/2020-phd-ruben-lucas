import sys
import textwrap


def wrap_tex_file(path: str, width: int =120) -> None:
    """Wrap long non-comment, non-table lines in a LaTeX file to stdout."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if len(s) <= width or s.lstrip().startswith("%") or "&" in s:
                print(s)
            else:
                indent = s[: len(s) - len(s.lstrip())]
                print(
                    textwrap.fill(
                        s,
                        width=width,
                        subsequent_indent=indent,
                        break_long_words=False,
                        break_on_hyphens=False,
                    )
                )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <tex-file>", file=sys.stderr)
        sys.exit(1)
    wrap_tex_file(sys.argv[1])

