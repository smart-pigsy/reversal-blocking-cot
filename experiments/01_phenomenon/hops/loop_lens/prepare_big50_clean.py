"""Freeze balanced big50_clean pairs and audit the exact no-CoT prompt token IDs."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from random import Random
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if not __package__:
    sys.path.insert(0, str(ROOT))

from core.engine import ARTIFACT_ROOT, model_spec
from core.operators import assert_no_subset_shortcut
from core.prompt import ANSWER_CUE_NO_SPACE, SWA_LIMIT, decode, encode, encode_prompt, render_prompt
from core.score import REFUSAL_WORDS, choice_token_ids

io = import_module("core.support")
DATA_DIR = ARTIFACT_ROOT / "data/E02_nhop_pointer_chase/loop_lens_45deg"
SCHEMA = "e02-loop-lens-45deg-data-v1"
SEED = 202612091
PANEL = "big50_clean"
HOPS = (1, 2, 3, 4, 5, 6)
ARMS = ("question_first", "question_last")
N = 100
WIDTH = 50
LABELS = "ABCDE"
MODELS = ("varloop", "inkling_mini", "qwen38")
CONTEXT = 8192
ANSWER_SPEC = "one letter A–E, even if unsure"
DOMAINS = ("Creature", "Color", "Plant", "Mineral", "Instrument", "Vehicle", "Planet")

# Fixed roster of coined names screened on both tokenizers. The audit below
# checks the entire roster again, independently of the screening.
ENTITIES = tuple(
    """
Wausturo Choicinel Soindulen Gepeno Fourdoru Quenira Shointeno Traurnuro
Greifuro Snuntinel Croawavel Hauploth Naustoth Zipeno Loutrilo Drailoth
Blizalin Niorrena Fuplena Meabira Neillovan Laeravel Sentaro Kravinel
Crufiban Gliolera Rarniban Cezenel Chemash Friplorin Claerreno Shaecera
Preastavel Plaebrena Queagravel Stuchoru Kiniban Zoafinel Zairera Troistoru
Seabena Slontoru Tetovan Criolira Chusenel Diomino Prasevar Grochura
Nuthevar Kouwira Struzura Toibeno Clobera Feamera Foimmura Kaurnena
Smibroth Vournena Puforu Wovyel Yoirila Pandimar Straunniban Groundilo
Creastoru Frelyel Voirnino Reagrena Treidiban Chaustiban Thugimar Hidinel
Plirdyel Fraustoth Praucilo Tourraro Steibavel Mesenel Strepevar Skaillevar
Clantaro Braekrena Trikrash Breaburo Jucoru Moiparo Glullovan Faillimar
Floatyel Frailulen Deistena Speirneno Cheawavel Lairrovan Doirdaro Caendeno
Coukalin Branevar Sheakrash Hoatevar Beisenel Baigulen Proarnalin Floilaro
Spaubera Yeinaro Spanenel Jeitash Goanena Gammaro Tanira Reachila
Detreno Woaplera Noifimar Graetrinel Tenovan Poigrilo Coizalin Veigilo
Gioplilo Cleathira Fioloru Mallera Duporu Theasoth Siobilo Trililo
Traililo Bloalenel Pagraro Loadorin Sommaro Vaupura Rawash Sabrorel
Sidrenel Studilo Jaeninel Jozenel Boikiban Geatash Maubinel Seaniban
Heitorel Roantavel Zeindena Barrovan Keatera Staivash Broishira Ledaro
Fredalin Yaunavel Gaefuro Swubira Jobrenel Batrorin Sucoru Burnira
Saetura Paemmoth Colalin Slovuro Grucila Ventimar Provino Voarnaro
Kozena Cuvoth Taerimar Peifura Claralin Valena Flornoth Sharroth
Tioreno Varrenel Daellaro Leathoth Biopulen Prioboru Spoiseno Butena
Grandash Nousira Demino Kennimar Fanuro Trutheno Cloudash Nordevar
Quiordinel Logilo Coplorel Bashevar Violluro Visorel Wikavel Meluro
Soutrilo Jerrenel Clonevar Merrovan Quaninel Britrulen Piollira Vuwenel
Mushevar Maporu Beaniban Horimar Heatulen Betila Mobino Chainnura
Lastenel Denalin Yearuro Herroth Letino Lukevar Gilulen Marnevar
Southyel Liobira Dreammena Putrevar Paplovan Catovan Linnyel Weimovan
Chiommash Pushalin Trusturo Yuforel Wedrenel Sirnorel Kurimar Godinel
Plantimar Bearavel Currira Porila Kiollila Sunnoth Nosiban Courruro
Loivenel Hinera Nomaro Doubrinel Pairdash Podura Lontera Yetorin
Kimuro Kreisash Ramorin Maiwino Groupyel Saneno Notila Gemmena
Derdyel Prominel Dealiban Tonyel Youlliban Pedorel Soundenel Hitrila
Fordoth Hamoru Sellimar Davovan Gearrulen Tellila Gennoth Dirrevar
Cumimar Sandilo Ciordino Bagrimar Maillevar Semmino Sumoru Thaikevar
Kapuro Malevar Kuvalin Litulen Jonimar Randiban Stopimar Sadira
Quadroth Jurdera Toastenel Raindoth Preisoth Surdira Mathenel Vonuro
Zennera Vorreno Hiobravel Perash Kolera Theirriban Statralin Tesimar
Niobreno Contimar Sitriban Mantera Miordena Macimar Pourdira Pasteno
Maryel Braineno Katreno Quizuro Vendorin Gesilo Predash Regyel
Nonnera Solila Lotinel Caploth Casiban Pokilo Cachevar Jannevar
Spiogrino Gotimar Funtenel Thukeno Fatovan Qualino Jimiban Monnera
Probilo Ruveno Crudorin Subulen Donalin Learnalin
""".split()
)
POOLS = tuple(ENTITIES[i : i + WIDTH] for i in range(0, len(ENTITIES), WIDTH))


def code_sha256(*files):
    digest = sha256()
    for path in sorted(set(files)):
        digest.update(str(path.relative_to(ROOT)).encode("utf-8") + b"\0")
        digest.update(io.file_sha256(path).encode("ascii") + b"\n")
    return digest.hexdigest()


def dataset_code_sha256():
    return code_sha256(
        Path(__file__).resolve(),
        ROOT / "core/prompt.py",
        ROOT / "core/operators.py",
        ROOT / "core/score.py",
        ROOT / "core/engine.py",
        Path(io.__file__).resolve(),
    )


def balanced(rng, values):
    schedule = list(values) * (N // len(values))
    rng.shuffle(schedule)
    return schedule


def make_chain(rng, hop, index, chain, positions, gold):
    tables = []
    for level, position in enumerate(positions):
        source, target = POOLS[level : level + 2]
        key, value = chain[level : level + 2]
        keys = [word for word in source if word != key]
        values = [word for word in target if word != value]
        rng.shuffle(keys)
        rng.shuffle(values)
        pairs = [list(pair) for pair in zip(keys, values, strict=True)]
        pairs.insert(position, [key, value])
        tables.append(pairs)
    distractors = iter(rng.sample([word for word in POOLS[hop] if word != chain[-1]], 4))
    options = {label: chain[-1] if label == gold else next(distractors) for label in LABELS}
    return {
        "base_id": f"{PANEL}-h{hop}-{index:03d}",
        "hop": hop,
        "index": index,
        "domains": list(DOMAINS[: hop + 1]),
        "chain": chain,
        "tables": tables,
        "gold": gold,
        "options": options,
    }


def render_row(base, arm):
    domains = base["domains"]
    route = " -> ".join(domains)
    question = f"Question: Starting at {base['chain'][0]}, follow {route}. What is the final {domains[-1]}?"
    tables = []
    for source, target, pairs in zip(domains[:-1], domains[1:], base["tables"], strict=True):
        tables.append("\n".join([f"Table {source} -> {target}", *(f"{a} -> {b}" for a, b in pairs)]))
    blocks = [question, *tables] if arm == ARMS[0] else [*tables, question]
    options = "Choices: " + "  ".join(f"{label}. {base['options'][label]}" for label in LABELS)
    # Both movable blocks have the same blank-line boundaries in either arm.
    statement = "\n\n".join(["Use the lookup tables to answer the question.", *blocks, options])
    return {
        **base,
        "id": f"{base['base_id']}/{arm}",
        "arm": arm,
        "panel": PANEL,
        "statement": statement,
        "answer_type": "upper_char",
        "answer_spec": ANSWER_SPEC,
        "allow_swa_overflow": True,
    }


def build_dataset():
    rng = Random(SEED)
    rows = []
    for hop in HOPS:
        states = [balanced(rng, pool) for pool in POOLS[: hop + 1]]
        positions = [balanced(rng, range(WIDTH)) for _ in range(hop)]
        for index, gold in enumerate(balanced(rng, LABELS)):
            base = make_chain(
                rng,
                hop,
                index,
                [level[index] for level in states],
                [level[index] for level in positions],
                gold,
            )
            rows.extend(render_row(base, arm) for arm in ARMS)
    verify_dataset(rows)
    return rows


def verify_dataset(rows):
    if len(rows) != len(HOPS) * N * len(ARMS):
        raise ValueError("Incorrect dataset size")
    canonical = set()
    for group_index, hop in enumerate(HOPS):
        state_counts = [Counter() for _ in range(hop + 1)]
        row_counts = [Counter() for _ in range(hop)]
        gold_counts = Counter()
        for index in range(N):
            start = (group_index * N + index) * len(ARMS)
            pair = rows[start : start + len(ARMS)]
            row = pair[0]
            base = {
                k: row[k]
                for k in ("base_id", "hop", "index", "domains", "chain", "tables", "gold", "options")
            }
            label = f"{PANEL}-h{hop}-{index:03d}"
            chain, tables, options, gold = (row[k] for k in ("chain", "tables", "options", "gold"))
            if (
                (row["base_id"], row["hop"], row["index"], row["domains"])
                != (label, hop, index, list(DOMAINS[: hop + 1]))
                or len(chain) != hop + 1
                or len(tables) != hop
                or pair != [render_row(base, arm) for arm in ARMS]
            ):
                raise ValueError(f"{label}: malformed chain or paired prompts")
            if (
                tuple(options) != tuple(LABELS)
                or len(set(options.values())) != len(LABELS)
                or not set(options.values()) <= set(POOLS[hop])
                or options[gold] != chain[-1]
            ):
                raise ValueError(f"{label}: invalid options")
            for level, word in enumerate(chain):
                state_counts[level][word] += 1
            steps = []
            for level, table in enumerate(tables):
                mapping = dict(table)
                if (
                    len(table) != WIDTH
                    or set(mapping) != set(POOLS[level])
                    or set(mapping.values()) != set(POOLS[level + 1])
                    or mapping.get(chain[level]) != chain[level + 1]
                ):
                    raise ValueError(f"{label}: table is not a bijection along the designated chain")
                row_counts[level][table.index([chain[level], chain[level + 1]])] += 1
                steps.append(mapping.__getitem__)
            assert_no_subset_shortcut(chain[0], steps, chain[-1], label=label)
            signature = chain[0], tuple(tuple(sorted(map(tuple, table))) for table in tables)
            if signature in canonical:
                raise ValueError(f"{label}: duplicate canonical puzzle")
            canonical.add(signature)
            gold_counts[gold] += 1
        if (
            gold_counts != dict.fromkeys(LABELS, 20)
            or any(counts != dict.fromkeys(POOLS[level], 2) for level, counts in enumerate(state_counts))
            or any(counts != dict.fromkeys(range(WIDTH), 2) for counts in row_counts)
        ):
            raise ValueError(f"Hop {hop}: gold, chain states or row positions are unbalanced")


def audit_entities(tokenizer):
    if (
        len(ENTITIES) != len(DOMAINS) * WIDTH
        or len({word.casefold() for word in ENTITIES}) != len(ENTITIES)
        or any(re.fullmatch(r"[A-Za-z]+", word) is None for word in ENTITIES)
    ):
        raise ValueError("Expected seven disjoint domains of 50 alphabetic entities")
    prefixes = ("", " ")
    forbidden = {
        encode(tokenizer, prefix + word)[0] for prefix in prefixes for word in (*LABELS, *REFUSAL_WORDS)
    }
    first_ids = {}
    owners = {}
    for kind, prefix in zip(("bare", "leading_space"), prefixes, strict=True):
        ids = []
        for word in ENTITIES:
            tokens = encode(tokenizer, prefix + word)
            if not 1 <= len(tokens) <= 3 or decode(tokenizer, tokens) != prefix + word:
                raise ValueError(f"{prefix + word!r}: expected 1–3 tokens and exact decoding")
            first = tokens[0]
            if first in forbidden or (first in owners and owners[first] != word):
                raise ValueError(f"{prefix + word!r}: first-token collision")
            owners[first] = word
            ids.append(first)
        if len(set(ids)) != len(ENTITIES):
            raise ValueError(f"{kind}: entity first-token IDs are not pairwise distinct")
        first_ids[kind] = ids
    return first_ids


def encode_row(row, tokenizer, family, *, audit_choices=False):
    if row["allow_swa_overflow"] is not True or row["answer_type"] != "upper_char":
        raise ValueError(f"{row['id']}: invalid prompt settings")
    text = render_prompt(row, [], family, allow_zero_shot=True)
    prompt = encode_prompt(
        tokenizer, text, row["gold"], family, context=CONTEXT, max_new_tokens=1, allow_swa_overflow=True
    )
    if audit_choices:
        for label in LABELS:
            continuation = " " + label
            tail = encode(tokenizer, continuation)
            if (
                len(tail) != 1
                or decode(tokenizer, tail) != continuation
                or decode(tokenizer, [prompt.ids[-1], *tail]) != ": " + label
                or encode(tokenizer, text + continuation) != [*prompt.ids, *tail]
            ):
                raise ValueError(f"{row['id']}: invalid joint BPE for option {label}")
    return prompt


def stratum(row):
    return f"{row['hop']}/{row['arm']}"


def audit_tokenizers(rows):
    audits = {}
    for model in MODELS:
        tokenizer, meta = io.tokenizer_source(model, offline=True)
        family = model_spec(model).family
        vocab = audit_entities(tokenizer)
        choices = choice_token_ids(tokenizer, LABELS)
        if any(len(ids) != 2 for ids in choices.values()):
            raise ValueError(f"{model}: missing bare or space choice token")
        lengths, paired, fingerprints = defaultdict(list), defaultdict(dict), {}
        for row in rows:
            prompt = encode_row(row, tokenizer, family, audit_choices=True)
            length = len(prompt.ids)
            lengths[stratum(row)].append(length)
            paired[row["base_id"]][row["arm"]] = length
            fingerprints[row["id"]] = io.token_ids_sha256(prompt.ids)
        for base_id, pair in paired.items():
            if pair[ARMS[0]] != pair[ARMS[1]]:
                raise ValueError(f"{model}/{base_id}: paired prompt lengths differ: {pair}")
        audits[model] = {
            **meta,
            "family": family,
            "n": len(rows),
            "answer_cue": ANSWER_CUE_NO_SPACE,
            "choice_token_ids": choices,
            "entity_first_token_ids": vocab,
            "min_prompt_tokens": {tag: min(values) for tag, values in lengths.items()},
            "max_prompt_tokens": {tag: max(values) for tag, values in lengths.items()},
            "swa_overflow_n": {tag: sum(n > SWA_LIMIT for n in values) for tag, values in lengths.items()},
            "prompt_ids_sha256": fingerprints,
        }
    return audits


def prepare(output=DATA_DIR):
    rows = build_dataset()
    audits = audit_tokenizers(rows)
    with io.lock_directory(output):
        path = output / "dataset.jsonl"
        io.write_jsonl(path, rows)
        manifest = {
            "schema": SCHEMA,
            "seed": SEED,
            "dataset_sha256": io.file_sha256(path),
            "code_sha256": dataset_code_sha256(),
            "base_n": len(rows) // len(ARMS),
            "n": len(rows),
            "counts": dict(Counter(map(stratum, rows))),
            "domains": dict(zip(DOMAINS, POOLS, strict=True)),
            "tokenizer_sha256": {model: audit["sha256"] for model, audit in audits.items()},
            "tokenizer_audit": audits,
        }
        io.write_json(output / "manifest.json", manifest)
    return manifest


def load_dataset(directory):
    if directory.name == "dataset.jsonl":
        directory = directory.parent
    with io.lock_directory(directory, exclusive=False):
        manifest = io.read_json(directory / "manifest.json")
        if (
            manifest["schema"] != SCHEMA
            or manifest["seed"] != SEED
            or manifest["code_sha256"] != dataset_code_sha256()
            or set(manifest["tokenizer_sha256"]) != set(MODELS)
            or set(manifest["tokenizer_audit"]) != set(MODELS)
        ):
            raise ValueError("Frozen dataset schema, generator or tokenizer provenance differs")
        rows = io.checked_jsonl(directory / "dataset.jsonl", manifest["dataset_sha256"])
    ids = {row["id"] for row in rows}
    if (
        manifest["base_n"] != len(HOPS) * N
        or manifest["n"] != len(ids)
        or len(ids) != len(rows)
        or manifest["counts"] != dict(Counter(map(stratum, rows)))
    ):
        raise ValueError("Frozen dataset counts differ from manifest")
    for model, audit in manifest["tokenizer_audit"].items():
        if (
            audit["sha256"] != manifest["tokenizer_sha256"][model]
            or audit["family"] != model_spec(model).family
            or audit["n"] != len(rows)
            or set(audit["prompt_ids_sha256"]) != ids
        ):
            raise ValueError(f"{model}: frozen audit provenance differs")
    return rows, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--verify-tokenizers", action="store_true", help="Run the mandatory real-tokenizer audit"
    )
    args = parser.parse_args()
    manifest = prepare(args.output)
    print(
        f"{args.output}  {manifest['base_n']} chains / {manifest['n']} prompts  {manifest['dataset_sha256']}"
    )


if __name__ == "__main__":
    main()
