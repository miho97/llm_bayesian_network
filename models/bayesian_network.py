import random
from pgmpy.readwrite import BIFReader
from pgmpy.inference import VariableElimination
import itertools
import math
import random
from typing import Callable
from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from typing import List

def ancestors(model, node):
    anc = set()
    frontier = list(model.get_parents(node))
    while frontier:
        p = frontier.pop()
        if p not in anc:
            anc.add(p)
            frontier.extend(model.get_parents(p))
    return anc

def sample_query_evidence(model, k_evidence=1, only_ancestors=True):
    import random
    nodes = list(model.nodes())
    query = random.choice(nodes)

    if only_ancestors:
        pool = list(ancestors(model, query))
        if len(pool) < k_evidence:
            k_evidence = len(pool)
    else:
        pool = [n for n in nodes if n != query]
        #print(f"Sampling from {len(pool)} nodes, k_evidence={k_evidence}")

    evidence_vars = random.sample(pool, k_evidence)
    evidence = {}
    for v in evidence_vars:
        cpd = model.get_cpds(v)
        states = list(cpd.state_names[v])
        evidence[v] = random.choice(states)
    #print(len(evidence_vars), "evidence vars:", evidence_vars)
    return query, evidence

def compute_true_probability(model, query, evidence, target_state="yes"):

    cpd = model.get_cpds(query)
    state_names = list(cpd.state_names[query])
    if target_state in state_names:
        idx = state_names.index(target_state)
    else:
        idx = 0
        target_state = state_names[0]
    infer = VariableElimination(model)
    res = infer.query(variables=[query], evidence=evidence)
    p = float(res.values[idx])
    return p, target_state

def perturb_probability(p_true, spread=0.09):
    p_off = p_true + random.uniform(-spread, spread)
    return round(max(0.01, min(0.99, p_off)), 3)

def cpd_to_sentence(cpd, rng):
    var = cpd.variable
    parents = list(cpd.variables[1:])
    values = cpd.values
    state_names = cpd.state_names
    lines = []

    if values.ndim == 1:
        for i, state in enumerate(state_names[var]):
            lines.append(f"P({var}={state}) = {float(values[i]):.3f}")
    else:
        shape = values.shape
        for idx in itertools.product(*[range(d) for d in shape]):
            state_idx, *parent_idxs = idx
            cond = " and ".join(
                f"{p}={state_names[p][parent_idxs[j]]}"
                for j,p in enumerate(parents)
            )
            prob = float(values[idx])
            state = state_names[var][state_idx]
            lines.append(f"If {cond}: P({var}={state}) = {prob:.3f}")
    return "  ".join(lines)




# Better definition of cpd to sentence
def cpd_to_sentence(cpd: TabularCPD, rng) -> str:

    child   = cpd.variable
    parents = list(cpd.variables[1:])
    states  = cpd.state_names[child]
    values  = cpd.get_values()

    if parents:
        header = f"CPD for {child} (parents: {parents})"
    else:
        header = f"CPD for {child} (no parents)"

    parent_sizes = [len(cpd.state_names[p]) for p in parents]
    combos = list(itertools.product(*map(range, parent_sizes)))

    lines = [header]
    for combo in combos:
        if parents:
            cond = " and ".join(f"{p}={cpd.state_names[p][i]}" 
                                 for p, i in zip(parents, combo))
        else:
            cond = "—none—"
        probs = ", ".join(
            f"P({child}={state})={values[row_idx][col_idx]:.8f}"
            for row_idx, state in enumerate(states)
            for col_idx in [combos.index(combo)]
        )
        lines.append(f"  • When {cond}: {probs}")

    return "\n".join(lines)


def posterior(model, query, evidence):
    infer = VariableElimination(model)

    q_factor = infer.query(
        variables=[query],
        evidence=evidence,
        show_progress=False
    )

    states = q_factor.state_names[query]
    probs  = q_factor.values
    return {s: float(p) for s, p in zip(states, probs)}


def build_prompt(model, function, query, evidence, quote, tol, target_state):
    intro = (
        "We have a probabilistic model defined by the following rules.\n"
        "Each rule gives P(variable = state) possibly conditioned on parent variables.\n"
        "Your job is to evaluate a quoted probability for one particular event.\n"
        "You will:\n"
        "  • Read the rules describing the Bayesian network.\n"
        "  • See some observed evidence.\n"
        "  • See a bookmaker's quoted probability for P({query} = {target_state}).\n"
        "  • Decide if that quote is FAIR (within ±δ of the true probability),\n"
        "    UNDERPRICED (quote < true-δ), or OVERPRICED (quote > true+δ).\n"
    ).format(query=query, target_state=target_state)

    blanket_nodes = set(model.get_markov_blanket(query)) | {query}

    #rules = "\n".join(
    #    cpd_to_sentence(model.get_cpds(node), rng = random)
    #    for node in blanket_nodes
    #    if model.get_cpds(node) is not None
    #)

    rules = "\n".join(
        function(model.get_cpds(node), rng = random)
        for node in blanket_nodes
        if model.get_cpds(node) is not None
    )

    evs = ", ".join(f"{v}={e}" for v,e in evidence.items()) or "(none)"
    evidence_block = f"Evidence provided: {evs}"

    quote_block = (
        f"Bookmaker quote: P({query} = {target_state}) = {quote:.3f}\n"
        f"Tolerance (δ): ±{tol:.3f}"
    )

    question = (
        "Question:\n"
        "  Is the quoted probability FAIR, UNDERPRICED, or OVERPRICED?\n"
        "Please answer with exactly one of: FAIR,UNDERPRICED,OVERPRICED."
    )

    return "\n\n".join([intro, rules, evidence_block, quote_block, question])




def shuffled_cpd_to_sentence(
    cpd: TabularCPD,
    rng: random.Random = random,
    shuffle: bool = True
) -> str:

    child   = cpd.variable
    parents = list(cpd.variables[1:])
    states  = cpd.state_names[child]
    values  = cpd.get_values()

    if parents:
        header = f"CPD for {child} (parents: {parents})"
    else:
        header = f"CPD for {child} (no parents)"

    parent_sizes = [len(cpd.state_names[p]) for p in parents]
    combos = list(itertools.product(*map(range, parent_sizes)))

    bullets = []
    for col_idx, combo in enumerate(combos):
        if parents:
            cond = " and ".join(f"{p}={cpd.state_names[p][i]}"
                                for p, i in zip(parents, combo))
        else:
            cond = "—none—"
        probs = ", ".join(
            f"P({child}={state})={values[row_idx][col_idx]:.8f}"
            for row_idx, state in enumerate(states)
        )
        bullets.append(f"  • When {cond}: {probs}")

    if shuffle:
        rng.shuffle(bullets)

    return "\n".join([header] + bullets)



def random_cpd_to_sentence(
    cpd: TabularCPD,
    rng: random.Random = random,
    shuffle: bool = True
) -> str:
    """
    Variation on shuffled_cpd_to_sentence with light grammatical noise:
     - Synonyms for 'When'
     - Random choice of '=' vs 'is'
     - Occasional lowercase header
     - Shuffle bullet lines if shuffle=True
    """
    header_templates = [
        "CPD for {child} (parents: {parents})",
        "Consider CPD of {child} with parents {parents}",
        "Conditional distribution of {child} | parents {parents}"
    ]
    when_synonyms = ["When", "If", "Given that", "Provided that"]
    eq_synonyms   = ["=", "is"]
    conjuncts     = ["and", "&", "plus"]
    bullet_marks  = ["  •", "  -", "  *"]
    
    child   = cpd.variable
    parents = list(cpd.variables[1:])
    states  = cpd.state_names[child]
    values  = cpd.get_values()
    
    header_tpl = rng.choice(header_templates)
    parents_str = f"[{', '.join(parents)}]" if parents else "(no parents)"
    header = header_tpl.format(child=child, parents=parents_str)
    if rng.random() < 0.1:
        header = header.lower()
    
    parent_sizes = [len(cpd.state_names[p]) for p in parents]
    combos = list(itertools.product(*map(range, parent_sizes)))
    
    bullets = []
    for col_idx, combo in enumerate(combos):
        if parents:
            parts = []
            for p, idx in zip(parents, combo):
                eq = rng.choice(eq_synonyms)
                parts.append(f"{p}{eq}{cpd.state_names[p][idx]}")
            cond = f" {rng.choice(conjuncts)} ".join(parts)
        else:
            cond = "—none—"
        
        probs = []
        for row_idx, state in enumerate(states):
            eq = rng.choice(eq_synonyms)
            val = values[row_idx][col_idx]
            probs.append(f"P({child}{eq}{state})={val:.8f}")
        prob_str = ", ".join(probs)
        
        when = rng.choice(when_synonyms)
        colon = ":" if rng.random() > 0.2 else ""
        marker = rng.choice(bullet_marks)
        bullets.append(f"{marker} {when} {cond}{colon} {prob_str}")
    
    if shuffle:
        rng.shuffle(bullets)
    
    return "\n".join([header] + bullets)

def noise_cpd_to_sentence(
    cpd: TabularCPD,
    rng: random.Random = random,
    shuffle: bool = True
) -> str:

    def typo(token: str) -> str:
        if len(token) < 3 or rng.random() > 0.05:
            return token
        i = rng.randint(0, len(token) - 2)
        return token[:i] + token[i+1] + token[i] + token[i+2:]

    header_templates = [
        "CPD for {child} (parents: {parents})",
        "Conditional distribution of {child} | parents {parents}",
        "Consider CPD of {child} with parents {parents}"
    ]
    when_syn = ["When", "If", "Given that", "Provided that"]
    eq_syn   = ["=", " is ", " equals "]
    conj_syn = ["and", "&", "plus"]
    bullet_mark = ["  •", "  -", "  *"]

    child   = cpd.variable
    parents = list(cpd.variables[1:])
    states  = cpd.state_names[child]
    values  = cpd.get_values()

    hdr_tpl = rng.choice(header_templates)
    parents_str = f"[{', '.join(parents)}]" if parents else "(no parents)"
    header = hdr_tpl.format(child=child, parents=parents_str)

    rnd = rng.random()
    if rnd < 0.05:
        header = header.upper()
    elif rnd < 0.10:
        header = header.title()
    elif rnd < 0.15:
        header = header.lower()

    if rng.random() < 0.2:
        header = header.replace(":", "").replace("|", "—")

    parent_sizes = [len(cpd.state_names[p]) for p in parents]
    combos = list(itertools.product(*map(range, parent_sizes)))

    bullets = []
    for col_idx, combo in enumerate(combos):
        if parents:
            parts = []
            for p, idx in zip(parents, combo):
                eq = rng.choice(eq_syn)
                tok = f"{p}{eq}{cpd.state_names[p][idx]}"
                parts.append(typo(tok))
            cond = f" {rng.choice(conj_syn)} ".join(parts)
        else:
            cond = "—none—"

        probs = []
        for row_idx, state in enumerate(states):
            eq = rng.choice(eq_syn)
            val = values[row_idx][col_idx]
            tok = f"P({child}{eq}{state})={val:.8f}"
            probs.append(typo(tok))
        prob_str = ", ".join(probs)

        when_word = typo(rng.choice(when_syn))
        colon = ":" if rng.random() > 0.3 else ""
        mark  = rng.choice(bullet_mark)
        bullets.append(f"{mark} {when_word} {cond}{colon} {prob_str}")

    if shuffle:
        rng.shuffle(bullets)

    return "\n".join([header] + bullets)

# Older build prompt schema, purposes is validation
# New one is json_helpers.py
def build_prompt_schema(
    model: BayesianNetwork,
    *,
    query_var: str,
    evidence: dict[str, str] | None = None,
    target_state: str = "yes",
    include_markov_blanket: bool = False,
    sentence_func: Callable[[TabularCPD, random.Random], str] = cpd_to_sentence,
    rng: random.Random = random,
) -> str:

    nodes = (
        set(model.get_markov_blanket(query_var)) | {query_var}
        if include_markov_blanket else set(model.nodes())
    )
    nodes = sorted(nodes)

    rules_text = "\n".join(sentence_func(model.get_cpds(n), rng) for n in nodes)

    evidence = evidence or {}
    evidence_str = ", ".join(f"{v}={s}" for v, s in evidence.items()) or "(none)"

    schema_v1 = (
        "<SCHEMA v1>\n"
        "{\n"
        '  "variables": { "<var>": ["<state1>", "<state2>", ...], ... },\n'
        '  "cpds": [\n'
        '    { "var": "<child>",\n'
        '      "parents": ["<p1>", ...],           // alphabetical order (may be [])\n'
        '      "table":  [[<float>, ...], ...]     // rows = child states, columns = parent-combos\n'
        "    },\n"
        "    ...\n"
        "  ],\n"
        '  "query":    { "var": "<var>", "state": "<state>" },\n'
        '  "evidence": { "<var>": "<state>", ... }\n'
        "}\n"
        "</SCHEMA v1>"
    )

    worked_examples = """
EXAMPLES  (copy the shape verbatim)

1. One parent
   If Smoke=no then P(Lung=yes)=0.1, P(Lung=no)=0.9.
   If Smoke=yes then P(Lung=yes)=0.3, P(Lung=no)=0.7.
   →  "parents": ["Smoke"]
      "table"  : [[0.1, 0.3],   // row 0 = Lung=yes
                  [0.9, 0.7]]   // row 1 = Lung=no
      (columns = Smoke=no  , Smoke=yes)

2. Zero parents
   If —none— then P(Asia=yes)=0.01, P(Asia=no)=0.99.
   →  "parents": []
      "table"  : [[0.01],       // row 0 = Asia=yes
                  [0.99]]       // row 1 = Asia=no
      (single column)
""".strip()

    prompt = f"""
You are given natural-language conditional-probability rules describing part of
a Bayesian network.  Convert them into ONE JSON object that matches Schema v1.

STRICT ORDERING RULES
• List variables **alphabetically** in "variables".
• In EVERY CPD, list "parents" alphabetically.
• If a variable has states "yes" and "no", order them as ["yes","no"].
  Otherwise keep the order found in the rules.
• Rows of "table" correspond to child states IN THAT ORDER.
  Columns correspond to parent-state combinations in lexicographic order of
  the parents' state indices.
• Do NOT output markdown, commentary, or extra keys.

{worked_examples}

------------
NETWORK RULES
------------
{rules_text}

--------
EVIDENCE
--------
{evidence_str}

-----
QUERY
-----
Return P({query_var} = {target_state} | evidence) via the "query" field.

{schema_v1}

INSTRUCTIONS
------------
Think silently; emit exactly ONE JSON block.  Fix any ordering error before
emitting.
""".strip()

    return prompt