"""Check DECISIONS.md against its own claims.

The file states counts about itself -- how many entries, how many are
git-backed, how many decisions came from the owner. Those counts were wrong
four times in a row, every time because an entry was added and the header was
not updated. Each error was found by hand, afterwards, and one of them survived
a commit.

This is the first piece of the outer loop with actual enforcement rather than a
rule. It is narrow on purpose: it checks that the file is consistent with
itself and that its commit hashes exist. It cannot check whether an entry is
true, and nothing here substitutes for reading one.

Known blind spot, found the first time this ran on a real edit: it checks the
owner-decision TOTAL, not the per-day breakdown in the same sentence. The
total was right and the breakdown said "four" beside a list of five. Prose
that restates a number a second time is not covered. Widening the check to
parse that sentence was considered and dropped -- it would pin the wording of
a paragraph that should stay free to be rewritten.

    python scripts/check_decisions.py

Exit code 0 if consistent, 1 if not. Run it before committing a change to
DECISIONS.md -- protocol section 6.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TARGET = REPO / "agentic_feature_discovery_framework" / "DECISIONS.md"

FIELDS = ("Context", "Chose", "Rejected", "Trigger", "Reversible?", "Source")

RECALLED_MARK = "recalled — no artifact"

# The file must keep telling readers that recalled entries are weak evidence.
# Checked verbatim rather than by keyword: this paragraph is the reason the
# recalled entries are safe to keep in the same sequence as the git-backed
# ones, and softening it quietly would change what the file means.
REQUIRED_WARNING = (
    "Entries marked `recalled` come from a conversation with no surviving\n"
    "transcript. They are one participant's recollection, written after the "
    "fact,\nand cannot be checked against any artifact."
)

WORD_NUMBERS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
        "twenty".split()
    )
}


def parse_entries(text: str) -> list[dict]:
    """Split the file into entries. An entry starts at '## <ISO date> — ...'."""
    parts = re.split(r"^## (?=\d{4}-\d{2}-\d{2})", text, flags=re.M)[1:]
    entries = []
    for part in parts:
        head = part.split("\n", 1)[0]
        body = "## " + part
        entries.append(
            {
                "date": head[:10],
                "title": head.strip(),
                "body": body,
                "fields": {
                    f: len(re.findall(rf"^\*\*{re.escape(f)}:\*\*", body, flags=re.M))
                    for f in FIELDS
                },
                "source": _field_text(body, "Source"),
                "trigger": _field_text(body, "Trigger"),
            }
        )
    return entries


def _field_text(body: str, field: str) -> str:
    """Text of one field, from its marker to the next field or the entry end."""
    m = re.search(
        rf"^\*\*{re.escape(field)}:\*\*(.*?)(?=^\*\*\w|\Z)", body, flags=re.M | re.S
    )
    return m.group(1).strip() if m else ""


def git_commits_exist(hashes: set[str]) -> list[str]:
    missing = []
    for h in sorted(hashes):
        result = subprocess.run(
            ["git", "cat-file", "-e", f"{h}^{{commit}}"],
            cwd=REPO,
            capture_output=True,
        )
        if result.returncode != 0:
            missing.append(h)
    return missing


def main() -> int:
    if not TARGET.exists():
        print(f"FAIL  {TARGET} not found")
        return 1
    text = TARGET.read_text()
    entries = parse_entries(text)
    problems: list[str] = []

    # -- every entry carries all six fields, exactly once each ---------------
    for e in entries:
        for f in FIELDS:
            n = e["fields"][f]
            if n != 1:
                problems.append(
                    f"entry {e['date']} '{e['title'][13:50]}': "
                    f"**{f}:** appears {n} times, expected 1"
                )

    # -- evidence class: recalled entries say so, the rest cite something ----
    recalled = [e for e in entries if RECALLED_MARK in e["source"]]
    git_backed = [e for e in entries if RECALLED_MARK not in e["source"]]
    for e in git_backed:
        if not re.search(r"`[^`]+`", e["source"]):
            problems.append(
                f"entry {e['date']} '{e['title'][13:50]}': Source cites no "
                f"artifact and is not marked recalled"
            )

    # -- header counts match reality ----------------------------------------
    m = re.search(
        r"\*\*(\d+) entries: (\d+) git-backed, (\d+) recalled\.\*\*", text
    )
    if not m:
        problems.append("header line '**N entries: G git-backed, R recalled.**' not found")
    else:
        stated = tuple(int(g) for g in m.groups())
        actual = (len(entries), len(git_backed), len(recalled))
        if stated != actual:
            problems.append(
                f"header says {stated[0]} entries / {stated[1]} git-backed / "
                f"{stated[2]} recalled; file has {actual[0]} / {actual[1]} / "
                f"{actual[2]}"
            )
        if stated[1] + stated[2] != stated[0]:
            problems.append(
                f"header is not self-consistent: {stated[1]} + {stated[2]} "
                f"!= {stated[0]}"
            )

    # -- owner attribution matches the Trigger fields ------------------------
    # This is the claim that most needs checking. The file exists partly to
    # stop the history reading as more owner-directed than it was, so a count
    # that drifts upward unchallenged defeats the point.
    owner = [e for e in entries if re.search(r"owner instruction", e["trigger"], re.I)]
    m = re.search(r"\*\*(\w+) came from the owner\*\*", text)
    if not m:
        problems.append("attribution line '**N came from the owner**' not found")
    else:
        word = m.group(1).lower()
        stated_owner = WORD_NUMBERS.get(word)
        if stated_owner is None:
            problems.append(f"cannot read owner count from the word {word!r}")
        elif stated_owner != len(owner):
            problems.append(
                f"attribution says {word} ({stated_owner}) owner decisions; "
                f"{len(owner)} entries have an owner-instruction Trigger"
            )

    # -- entries stay in chronological order ---------------------------------
    dates = [e["date"] for e in entries]
    if dates != sorted(dates):
        for a, b in zip(dates, dates[1:]):
            if b < a:
                problems.append(f"entries out of order: {a} is followed by {b}")

    # -- the recalled-evidence warning is still there, unsoftened ------------
    if REQUIRED_WARNING not in text.replace("> ", ""):
        problems.append("the 'recalled' evidence warning is missing or reworded")

    # -- every cited commit hash exists --------------------------------------
    hashes = set()
    for e in entries:
        hashes |= set(re.findall(r"`([0-9a-f]{7,40})`", e["source"]))
    for h in git_commits_exist(hashes):
        problems.append(f"Source cites commit {h}, which does not exist")

    # -- report --------------------------------------------------------------
    if problems:
        print(f"FAIL  {len(problems)} problem(s) in DECISIONS.md\n")
        for p in problems:
            print(f"  - {p}")
        return 1

    print(
        f"ok  {len(entries)} entries "
        f"({len(git_backed)} git-backed, {len(recalled)} recalled), "
        f"{len(owner)} owner-triggered, {len(hashes)} commit hashes resolve"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
