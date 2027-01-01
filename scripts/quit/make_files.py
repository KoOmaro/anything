#!/usr/bin/env python3
"""Makes a folder of text that takes a while to index: notes of a few
thousand words each, in words that are made up, so that the index of them
grows as large as they are.

Usage: make_files.py OUT_DIR MEGABYTES

Prints a word that is in every one of the files.
"""
import os
import random
import sys

out = os.path.abspath(sys.argv[1])
megabytes = int(sys.argv[2])
random.seed(59)
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def word(least, most):
    return "".join(random.choice(LETTERS) for _ in range(random.randint(least, most)))


# Many different words, a few of them often and most of them seldom, as in
# what people write.
words = [word(3, 11) for _ in range(200_000)]
weights = [1.0 / (n + 1) ** 0.9 for n in range(len(words))]
passages = [" ".join(random.choices(words, weights, k=1000)) + ".\n" for _ in range(600)]
in_all = "quitting" + word(6, 6)
per_file = 3
files = megabytes * 1024 * 1024 // (per_file * sum(map(len, passages)) // len(passages))
folder = out
for n in range(files):
    if n % 200 == 0:
        folder = os.path.join(out, f"shelf{n // 10_000:02}", f"box{n // 200 % 50:02}")
        os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"note{n}.txt"), "w") as note:
        # Words of its own, too: no two notes are the same to the index.
        note.write(f"{in_all} {word(12, 12)} {word(12, 12)} {word(12, 12)}\n")
        note.write("".join(random.choices(passages, k=per_file)))
print(in_all)
