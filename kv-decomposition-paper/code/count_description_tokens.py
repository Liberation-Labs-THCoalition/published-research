"""Count the pilot description's tokens: the length the neutral cache was cut to.

value_only_injection.py tokenizes GRAPH_TOPOLOGY_TEXT, takes its length (topo_len), and cuts the
repeated neutral text's token ids to that length (run_experiment, the "length-matched neutral cache").
No log of the May run records topo_len. Version 1.0 gave it as 637 tokens; version 1.1 dropped the
number for want of a log. This script recomputes it without running the experiment.

It reads GRAPH_TOPOLOGY_TEXT from the script with ast (the script is not imported or executed) and
tokenizes it with the model's tokenizer, as the script's own call tokenizer(text) does (Qwen2.5 adds
no special tokens to plain text). Positive control: ")" and ")" followed by a blank line must give
ids [8] and [692], the boundary ids the re-run of 20 October 2026 reports (data/rerun_20261020).

Usage:
    python count_description_tokens.py [path/to/tokenizer.json]
With no path it fetches Qwen/Qwen2.5-1.5B's tokenizer.json through huggingface_hub.

Run 2026-11-28: 637 with Qwen2.5-1.5B's tokenizer.json (sha256 c0382117...e87539), and 637 with the
Qwen2.5-7B-Instruct and Qwen2.5-32B-Instruct tokenizers; controls [8] and [692] in all three.
"""
import ast
import os
import sys

from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "value_only_injection.py")


def description_text():
    tree = ast.parse(open(SCRIPT, encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "GRAPH_TOPOLOGY_TEXT":
            return node.value.value
    raise SystemExit("GRAPH_TOPOLOGY_TEXT not found in " + SCRIPT)


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("Qwen/Qwen2.5-1.5B", "tokenizer.json")
    tok = Tokenizer.from_file(path)
    nl = chr(10)
    ctrl_a = tok.encode(")").ids
    ctrl_b = tok.encode(")" + nl + nl).ids
    if ctrl_a != [8] or ctrl_b != [692]:
        raise SystemExit("positive control failed: %r %r (expected [8] [692])" % (ctrl_a, ctrl_b))
    n = len(tok.encode(description_text()).ids)
    print("description tokens:", n, "| controls:", ctrl_a, ctrl_b, "| tokenizer:", os.path.basename(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
