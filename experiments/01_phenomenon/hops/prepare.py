"""Build and audit the three deterministic E02 pointer-chasing panels."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path
from random import Random
from string import ascii_uppercase
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "experiments.01_phenomenon.hops"

from core.engine import ARTIFACT_ROOT, model_spec
from core.operators import assert_disjoint_first_tokens, assert_no_subset_shortcut
from core.prompt import ANSWER_CUE_NO_SPACE, SWA_LIMIT, decode, encode, encode_prompt, render_prompt
from core.score import choice_token_ids

io = import_module("core.support")
HERE = Path(__file__).resolve().parent
DATA_DIR = ARTIFACT_ROOT / "data/E02_nhop_pointer_chase"
RESULTS = ARTIFACT_ROOT / "results/E02_nhop_pointer_chase"
SCHEMA = 3
EVAL_SEED = 202612071
DEMO_SEED = 202612072
LABELS = "ABCDE"
LAST, FIRST, BOTH, REPEAT = "question_last", "question_first", "question_both", "repeat_r1"
ARMS = {"compact20": (LAST, FIRST, BOTH, REPEAT), "big50": (LAST, FIRST), "typed_3hop": (LAST, FIRST)}
HOPS = {"compact20": (2, 3, 4, 5), "big50": (3, 4, 5, 6), "typed_3hop": (3,)}
WIDTH = {"compact20": 20, "big50": 50, "typed_3hop": 24}
N = {"compact20": 50, "big50": 50, "typed_3hop": 120}
MODELS = ("varloop", "inkling_mini", "qwen38")
MAX_TOKENS = 4
ANSWER_SPEC = "one letter A–E, even if unsure"
COMPACT = """
azure black blue brown cyan gold gray green lime orange pink purple red silver white yellow ant bat bear bee
bird cat cow crow dog fish hare hen horse lion mouse ox pig rat snake apple olive fig date bean
corn rice bread cake cream salt tea pizza soup ash elm fir pine rose grass bag ball bell belt blade
board book box brick brush bucket chair clock coat comb cup desk door fan flag fork frame glass hat hook
horn jar key lamp lock mat net pan pen pipe plate pot ring rug sink soap sock star stick stone
tent torch toy wheel wire cloud field forest hill lake land leaf moon path peak plain pond rain river rock
""".split()
BIG = ("Delta", "Maple", "Flint", "Grove", "Opal", "Pearl", "Rune")
TYPED = "KMPR"
COMPACT_DEMOS = """
sand sea sky snow sun tree wave wind wood chalk coal diamond iron ruby steel
tin bob jack nick sam tom acid air album anchor angle atom axis bank beam
block boat bone branch bridge camp cap card cart case chain chip club code coin
cone cook cord core crop cube curl deck dish dock drive edge ember film fire
""".split()


def evaluation_pools(panel):
    if panel == "compact20":
        return [COMPACT[i : i + 20] for i in range(0, len(COMPACT), 20)]
    if panel == "big50":
        return [[f"{prefix}-{i:02d}" for i in range(1, 51)] for prefix in BIG]
    if panel == "typed_3hop":
        return [[f"{letter}{i:02d}" for i in range(1, 25)] for letter in TYPED]
    raise ValueError(f"Unknown panel {panel}")


def demo_pools(panel, shot, hop):
    if panel == "compact20":
        start = shot * 30
        return [COMPACT_DEMOS[start + i * 5 : start + (i + 1) * 5] for i in range(hop + 1)]
    if panel == "big50":
        start = 51 + shot * 5
        return [[f"{prefix}-{i:02d}" for i in range(start, start + 5)] for prefix in BIG[: hop + 1]]
    types = ("FGHJ", "STUV")[shot]
    return [[f"{letter}{i}" for i in range(1, 6)] for letter in types[: hop + 1]]


def stratum(row):
    return row["panel"], row["hop"], row["arm"]


def balanced(rng, values, count):
    order = list(values)
    rng.shuffle(order)
    schedule = [order[i % len(order)] for i in range(count)]
    rng.shuffle(schedule)
    return schedule


def build_item(rng, panel, hop, index, pools, chain, gold, positions, *, demo_for=None):
    tables = []
    for level, target_pos in enumerate(positions):
        source, target = pools[level : level + 2]
        key, value = chain[level : level + 2]
        keys = [word for word in source if word != key]
        values = [word for word in target if word != value]
        rng.shuffle(keys)
        rng.shuffle(values)
        edges = [list(edge) for edge in zip(keys, values, strict=True)]
        edges.insert(target_pos, [key, value])
        tables.append(edges)
    distractors = iter(rng.sample([word for word in pools[-1] if word != chain[-1]], 4))
    options = {label: chain[-1] if label == gold else next(distractors) for label in LABELS}
    item_id = f"{panel}-h{hop}-{index:03d}" if demo_for is None else f"demo-{panel}-h{demo_for}-{index:03d}"
    item = {
        "id": item_id,
        "panel": panel,
        "hop": hop,
        "index": index,
        "chain": chain,
        "tables": tables,
        "gold": gold,
        "options": options,
    }
    if demo_for is not None:
        item["demo_for"] = demo_for
    return item


def build_dataset():
    evaluation, demos = [], []
    eval_rng, demo_rng = Random(EVAL_SEED), Random(DEMO_SEED)
    for panel, hops in HOPS.items():
        for hop in hops:
            pools = evaluation_pools(panel)[: hop + 1]
            chain = [balanced(eval_rng, pool, N[panel]) for pool in pools]
            positions = [balanced(eval_rng, range(WIDTH[panel]), N[panel]) for _ in range(hop)]
            labels = balanced(eval_rng, LABELS, N[panel])
            for index, gold in enumerate(labels):
                evaluation.append(
                    build_item(
                        eval_rng,
                        panel,
                        hop,
                        index,
                        pools,
                        [layer[index] for layer in chain],
                        gold,
                        [layer[index] for layer in positions],
                    )
                )
            for shot, gold in enumerate(demo_rng.sample(list(LABELS), 2)):
                depth = demo_depth(panel, hop, shot)
                pools = demo_pools(panel, shot, depth)
                demos.append(
                    build_item(
                        demo_rng,
                        panel,
                        depth,
                        shot,
                        pools,
                        [demo_rng.choice(pool) for pool in pools],
                        gold,
                        [demo_rng.randrange(5) for _ in range(depth)],
                        demo_for=hop,
                    )
                )
    verify_dataset(evaluation, demos)
    return evaluation, demos


def entities(row):
    return {word.casefold() for table in row["tables"] for edge in table for word in edge}


def demo_depth(panel, hop, shot):
    return 2 if panel == "typed_3hop" and shot == 0 else hop


def verify_item(row, pools):
    chain, hop, tables = row["chain"], row["hop"], row["tables"]
    if len(tables) != hop or len(chain) != hop + 1 or len(set(chain)) != len(chain):
        raise ValueError(f"{row['id']}: malformed chain")
    maps = [dict(table) for table in tables]
    for i, (table, mapping) in enumerate(zip(tables, maps, strict=True)):
        if (
            len(table) != len(pools[i])
            or len(mapping) != len(table)
            or set(mapping) != set(pools[i])
            or set(mapping.values()) != set(pools[i + 1])
        ):
            raise ValueError(f"{row['id']}: table must be a bijection over the designated pools")
        if mapping[chain[i]] != chain[i + 1]:
            raise ValueError(f"{row['id']}: incorrect intermediate state")
    options = row["options"]
    if (
        tuple(options) != tuple(LABELS)
        or len(set(options.values())) != 5
        or not set(options.values()) <= set(pools[-1])
        or options[row["gold"]] != chain[-1]
    ):
        raise ValueError(f"{row['id']}: invalid options")
    # Replacing a map by identity also deletes that step. At every wrong intermediate value
    # the remaining bijections are injective, so the alternate path cannot reach gold.
    assert_no_subset_shortcut(chain[0], [m.__getitem__ for m in maps], chain[-1], label=row["id"])


def verify_dataset(evaluation, demos):
    pools = [pool for panel in HOPS for pool in evaluation_pools(panel)]
    words = [word.casefold() for pool in pools for word in pool]
    if len(set(words)) != len(words) or set(words) & {"peach", "plum", *LABELS.lower()}:
        raise ValueError("Evaluation vocabularies share a word or contain a banned collision")
    demo_entities = set().union(*(entities(row) for row in demos))
    if demo_entities & (set(words) | {"peach", "plum", *LABELS.lower()}):
        raise ValueError("Demo/eval entity overlap")
    ids, seen = set(), set()
    for split, count, prefix in ((evaluation, N, ""), (demos, dict.fromkeys(HOPS, 2), "demo-")):
        groups = defaultdict(list)
        for row in split:
            panel, hop, index = row["panel"], row["hop"], row["index"]
            target = row["demo_for"] if prefix else hop
            if (
                target not in HOPS[panel]
                or row["id"] != f"{prefix}{panel}-h{target}-{index:03d}"
                or row["id"] in ids
            ):
                raise ValueError("Invalid or duplicate example ID")
            if prefix and (index not in (0, 1) or hop != demo_depth(panel, target, index)):
                raise ValueError("Incorrect demonstration depth")
            ids.add(row["id"])
            layers = demo_pools(panel, index, hop) if prefix else evaluation_pools(panel)[: hop + 1]
            verify_item(row, layers)
            signature = row["chain"][0], tuple(tuple(sorted(map(tuple, table))) for table in row["tables"])
            if signature in seen:
                raise ValueError("Duplicate puzzle after canonicalizing row order")
            seen.add(signature)
            groups[panel, target].append(row)
        if set(groups) != {(panel, hop) for panel, hops in HOPS.items() for hop in hops}:
            raise ValueError("Dataset strata differ")
        for (panel, hop), group in groups.items():
            total = count[panel]
            if [item["index"] for item in group] != list(range(total)):
                raise ValueError(f"{panel}/{hop}: incorrect stratum size or order")
            gold_counts = Counter(item["gold"] for item in group)
            if prefix:
                if len(gold_counts) != 2:
                    raise ValueError("Two demonstrations must have different labels")
                continue
            width = WIDTH[panel]
            if gold_counts != dict.fromkeys(LABELS, total // 5):
                raise ValueError(f"{panel}/{hop}: unbalanced option labels")
            for level in range(hop + 1):
                states = Counter(item["chain"][level] for item in group)
                if len(states) != width or max(states.values()) - min(states.values()) > 1:
                    raise ValueError(f"{panel}/{hop}: unbalanced chain entities")
            for level in range(hop):
                positions = Counter(
                    next(i for i, edge in enumerate(item["tables"][level]) if edge[0] == item["chain"][level])
                    for item in group
                )
                if len(positions) != width or max(positions.values()) - min(positions.values()) > 1:
                    raise ValueError(f"{panel}/{hop}: unbalanced gold row positions")


def allows_swa_overflow(panel, hop, arm):
    return panel == "big50" or (panel == "compact20" and arm == REPEAT and hop >= 4)


def render_item(base, arm):
    chain, hop = base["chain"], base["hop"]
    panel = base["panel"]
    if panel == "typed_3hop":
        levels = "".join(word[0] for word in chain)
    else:
        levels = ascii_uppercase[: hop + 1]
    question = f"From {chain[0]} in {levels[0]}, follow the tables to {levels[-1]}."
    separator = " -> " if panel == "big50" else ": "
    blocks = []
    for source, target, table in zip(levels[:-1], levels[1:], base["tables"], strict=True):
        pairs = [f"{key}{separator}{value}" for key, value in table]
        if panel == "compact20":
            pairs = ["; ".join(pairs[i : i + 4]) for i in range(0, len(pairs), 4)]
        blocks.append("\n".join([f"Table {source} -> {target}", *pairs]))
    layouts = {
        LAST: [*blocks, question],
        FIRST: [question, *blocks],
        BOTH: [question, *blocks, question],
        REPEAT: [question, *blocks, question, *blocks],
    }
    options = "Choices (best guess): " + "  ".join(f"{label}. {base['options'][label]}" for label in LABELS)
    return {
        **base,
        "base_id": base["id"],
        "id": f"{base['id']}/{arm}",
        "arm": arm,
        "statement": "\n".join([*layouts[arm], options]),
        "allow_swa_overflow": allows_swa_overflow(panel, hop, arm),
        "answer_spec": ANSWER_SPEC,
        "answer_type": "upper_char",
    }


def expand(evaluation, demos):
    rows = [render_item(base, arm) for base in evaluation for arm in ARMS[base["panel"]]]
    groups = defaultdict(list)
    for demo in demos:
        groups[demo["panel"], demo["demo_for"]].append(
            render_item(demo, FIRST if demo["index"] == 0 else LAST)
        )
    return rows, groups


def encode_row(row, demos, tokenizer, family, context, *, audit_choices=False):
    if row["allow_swa_overflow"] is not allows_swa_overflow(*stratum(row)):
        raise ValueError(f"{row['id']}: inconsistent SWA overflow flag")
    text = render_prompt(row, demos, family, tokenizer=tokenizer)
    prompt = encode_prompt(
        tokenizer,
        text,
        row["gold"],
        family,
        context=context,
        max_new_tokens=MAX_TOKENS,
        allow_swa_overflow=row["allow_swa_overflow"],
    )
    if not row["allow_swa_overflow"] and len(prompt.ids) > SWA_LIMIT:
        raise ValueError(f"{row['id']}: prompt exceeds SWA-1024")
    if audit_choices:
        for label in LABELS:
            continuation = " " + label
            tail = encode(tokenizer, continuation)
            if (
                len(tail) != 1
                or decode(tokenizer, tail) != continuation
                or decode(tokenizer, [*prompt.ids[-1:], *tail]) != ": " + label
                or encode(tokenizer, text + continuation) != [*prompt.ids, *tail]
            ):
                raise ValueError(f"{row['id']}: invalid joint BPE for option {label}")
    return prompt


def audit_tokenizers(rows, groups, *, loader=io.tokenizer_source):
    audits = {}
    for model in MODELS:
        spec = model_spec(model)
        tokenizer, meta = loader(model, offline=True)
        for panel in HOPS:
            pools = evaluation_pools(panel)
            assert_disjoint_first_tokens(tokenizer, *pools)
            if panel != "big50":
                assert_disjoint_first_tokens(tokenizer, *pools, LABELS)
                assert_disjoint_first_tokens(
                    tokenizer, *[[" " + word for word in layer] for layer in [*pools, LABELS]]
                )
        if any(
            len(encode(tokenizer, prefix + word)) != 1
            for word in COMPACT + COMPACT_DEMOS
            for prefix in ("", " ")
        ):
            raise ValueError(f"{model}: compact entity is not a single token")
        for shot in range(2):
            for panel in ("compact20", "typed_3hop"):
                pools = demo_pools(panel, shot, max(HOPS[panel]))
                assert_disjoint_first_tokens(tokenizer, *pools, LABELS)
                assert_disjoint_first_tokens(
                    tokenizer, *[[" " + word for word in layer] for layer in [*pools, LABELS]]
                )
        mapping = choice_token_ids(tokenizer, LABELS)
        if any(len(tokens) != 2 for tokens in mapping.values()):
            raise ValueError(f"{model}: a choice lacks distinct bare and space tokens")
        maxima, minima, clipped, fingerprints = {}, {}, Counter(), {}
        by_base = defaultdict(dict)
        for row in rows:
            demos = groups[row["panel"], row["hop"]]
            prompt = encode_row(row, demos, tokenizer, spec.family, spec.context, audit_choices=True)
            if tuple(row["options"]) != tuple(mapping) or prompt.gold_ids[0] not in mapping[row["gold"]]:
                raise ValueError(f"{model}/{row['id']}: invalid first-token choice domain")
            length = len(prompt.ids)
            tag = "/".join(map(str, stratum(row)))
            maxima[tag] = max(maxima.get(tag, 0), length)
            minima[tag] = min(minima.get(tag, length), length)
            clipped[tag] += length > SWA_LIMIT
            by_base[row["base_id"]][row["arm"]] = length
            fingerprints[row["id"]] = io.token_ids_sha256(prompt.ids)
        if any(lengths[LAST] != lengths[FIRST] for lengths in by_base.values()):
            raise ValueError(f"{model}: question movement changes token count")
        if any(value <= SWA_LIMIT for tag, value in minima.items() if tag.startswith("big50/")):
            raise ValueError(f"{model}: big50 lost its long-prefill manipulation")
        audits[model] = {
            **meta,
            "n": len(rows),
            "answer_cue": ANSWER_CUE_NO_SPACE,
            "choice_token_ids": mapping,
            "max_prompt_tokens": maxima,
            "min_prompt_tokens": minima,
            "swa_overflow_n": dict(clipped),
            "prompt_ids_sha256": fingerprints,
        }
    return audits


def prepare(output=DATA_DIR):
    evaluation, demos = build_dataset()
    rows, groups = expand(evaluation, demos)
    audits = audit_tokenizers(rows, groups)
    with io.lock_directory(output):
        dataset_path, demos_path = output / "dataset.jsonl", output / "demos.jsonl"
        io.write_jsonl(dataset_path, evaluation)
        io.write_jsonl(demos_path, demos)
        manifest = {
            "schema": SCHEMA,
            "eval_seed": EVAL_SEED,
            "demo_seed": DEMO_SEED,
            "dataset_sha256": io.file_sha256(dataset_path),
            "demos_sha256": io.file_sha256(demos_path),
            "code_sha256": io.code_sha256(HERE),
            "base_n": len(evaluation),
            "n": len(rows),
            "counts": dict(Counter("/".join(map(str, stratum(row))) for row in rows)),
            "tokenizer_sha256": {model: audit["sha256"] for model, audit in audits.items()},
            "tokenizer_audit": audits,
        }
        io.write_json(output / "manifest.json", manifest)
    return manifest


def load_dataset(directory):
    with io.lock_directory(directory, exclusive=False):
        manifest = io.read_json(directory / "manifest.json")
        if manifest["schema"] != SCHEMA or set(manifest["tokenizer_sha256"]) != set(MODELS):
            raise ValueError("E02 manifest schema or tokenizer audit differs")
        evaluation = io.checked_jsonl(directory / "dataset.jsonl", manifest["dataset_sha256"])
        demos = io.checked_jsonl(directory / "demos.jsonl", manifest["demos_sha256"])
    verify_dataset(evaluation, demos)
    rows, groups = expand(evaluation, demos)
    counts = dict(Counter("/".join(map(str, stratum(row))) for row in rows))
    if (
        manifest["base_n"] != len(evaluation)
        or manifest["n"] != len(rows)
        or manifest["counts"] != counts
        or any(
            manifest["tokenizer_sha256"][model] != manifest["tokenizer_audit"][model]["sha256"]
            for model in MODELS
        )
    ):
        raise ValueError("E02 dataset counts or tokenizer provenance differ from the manifest")
    return rows, groups, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--verify-tokenizers",
        action="store_true",
        help="Explicitly request the mandatory real-tokenizer audits",
    )
    args = parser.parse_args()
    manifest = prepare(args.output)
    print(
        f"{args.output}  {manifest['base_n']} chains / {manifest['n']} prompts  {manifest['dataset_sha256']}"
    )


if __name__ == "__main__":
    main()
