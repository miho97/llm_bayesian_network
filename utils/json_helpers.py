
import json
from typing import Dict, Any, List
from pgmpy.base import DAG
from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import BayesianNetwork
import random
from typing import Callable
import numpy as np
from pathlib import Path
import sys, os
sys.path.append(str(Path.cwd().parent))
from models import bayessian_network

def bn_to_json(model: DAG) -> Dict[str, Any]:
    variables: Dict[str, List[str]] = {}
    for cpd in model.get_cpds():
        variables[cpd.variable] = cpd.state_names[cpd.variable]
    cpds = []
    for cpd in model.get_cpds():
        child = cpd.variable
        parents = list(cpd.variables[1:])
        table_2d = cpd.get_values().tolist()
        cpds.append(
            {
                "var": child,
                "parents": parents,
                "table": table_2d,
            }
        )

    return {"variables": variables, "cpds": cpds}

def json_to_bn(js):
    g = BayesianNetwork([(p, c["var"])
                         for c in js["cpds"] for p in c["parents"]])
    for c in js["cpds"]:
        cpd = TabularCPD(
            variable=c["var"],
            variable_card=len(js["variables"][c["var"]]),
            values=c["table"],
            evidence=c["parents"],
            evidence_card=[len(js["variables"][p]) for p in c["parents"]],
            state_names={
                v: js["variables"][v] for v in [c["var"]] + c["parents"]
            }
        )
        g.add_cpds(cpd)
    g.check_model()
    return g

def schema_exact(pred, gold, tol=1e-12):
    if pred["variables"] != gold["variables"]:
        print(f"pred variables are {pred["variables"]}")
        print(f"gold variables are {gold["variables"]}")
        return False, "variables or state names differ"
    p_cpds = {c["var"]: c for c in pred["cpds"]}
    g_cpds = {c["var"]: c for c in gold["cpds"]}
    if p_cpds.keys() != g_cpds.keys():
        print(f"pred keys are {p_cpds.keys()}")
        print(f"gold keys are {g_cpds.keys()}")
        return False, "mismatching CPD list"
    for var in p_cpds:
        if p_cpds[var]["parents"] != g_cpds[var]["parents"]:
            return False, f"parent list mismatch for {var}"
        if not np.allclose(
            p_cpds[var]["table"], g_cpds[var]["table"], atol=tol
        ):  
            print("there is numeric mismatch")
            print(f"pred: {p_cpds[var]["table"]}")
            print(f"gold: {g_cpds[var]["table"]}")
            return False, f"numeric CPT mismatch for {var}"

    return True, "schema exact"

# This variant solves unnecessary floating point preciseon rounding issues
def schema_exact(pred: dict, gold: dict, ndec: int = 2):

    if pred["variables"] != gold["variables"]:
        print("pred variables are", pred["variables"])
        print("gold variables are", gold["variables"])
        return False, "variables or state names differ"

    p_cpds = {c["var"]: c for c in pred["cpds"]}
    g_cpds = {c["var"]: c for c in gold["cpds"]}
    if p_cpds.keys() != g_cpds.keys():
        print("pred keys are", p_cpds.keys())
        print("gold keys are", g_cpds.keys())
        return False, "mismatching CPD list"

    for var in p_cpds:
        if p_cpds[var]["parents"] != g_cpds[var]["parents"]:
            return False, f"parent list mismatch for {var}"

        p_tab = np.round(np.asarray(p_cpds[var]["table"], dtype=float), ndec)
        g_tab = np.round(np.asarray(g_cpds[var]["table"], dtype=float), ndec)

        if p_tab.shape != g_tab.shape:
            print("shape mismatch", var, p_tab.shape, g_tab.shape)
            return False, f"CPT shape mismatch for {var}"

        if not np.allclose(p_tab, g_tab, atol=0, rtol=0):
            print("there is numeric mismatch")
            print("pred:", p_tab.tolist())
            print("gold:", g_tab.tolist())
            return False, f"numeric CPT mismatch for {var}"

    return True, "schema exact"


import numpy as np

def schema_exact(pred: dict, gold: dict, ndec: int = 2):

    if pred["variables"] != gold["variables"]:
        print("pred variables are", pred["variables"])
        print("gold variables are", gold["variables"])
        return False, "variables or state names differ", 0, 0

    p_cpds = {c["var"]: c for c in pred["cpds"]}
    g_cpds = {c["var"]: c for c in gold["cpds"]}
    if p_cpds.keys() != g_cpds.keys():
        print("pred keys are", p_cpds.keys())
        print("gold keys are", g_cpds.keys())
        return False, "mismatching CPD list", 0, 0

    total_cells   = 0
    matched_cells = 0

    for var in p_cpds:
        if p_cpds[var]["parents"] != g_cpds[var]["parents"]:
            return False, f"parent list mismatch for {var}", 0, 0

        p_tab = np.round(np.asarray(p_cpds[var]["table"], dtype=float), ndec)
        g_tab = np.round(np.asarray(g_cpds[var]["table"], dtype=float), ndec)

        if p_tab.shape != g_tab.shape:
            print("shape mismatch", var, p_tab.shape, g_tab.shape)
            return False, f"CPT shape mismatch for {var}", 0, 0

        eq_mask = p_tab == g_tab
        matched_cells += int(eq_mask.sum())
        total_cells   += eq_mask.size

        if not eq_mask.all():
            print("there is numeric mismatch")
            print("pred:", p_tab.tolist())
            print("gold:", g_tab.tolist())
            return False, f"numeric CPT mismatch for {var}", matched_cells, total_cells

    return True, "schema exact", matched_cells, total_cells



def llm_predict(client,prompt: str, system_prompt) -> str:
    """Send prompt, return raw JSON string (no markdown)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": prompt}
    ]
    resp = client.chat.completions.create(
        model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        messages=messages,
        temperature=0.0,
        max_tokens=5000,
    )
    return resp.choices[0].message.content.strip()

def build_prompt_schema(
    model: BayesianNetwork,
    *,
    query_var: str,
    evidence: dict[str, str] | None = None,
    target_state: str = "yes",
    include_markov_blanket: bool = False,
    sentence_func: Callable[[TabularCPD, random.Random], str] = bayessian_network.cpd_to_sentence,
    rng: random.Random = random,
) -> str:

    # Depends wether we choose Markov blanket
    scope = (set(model.get_markov_blanket(query_var)) | {query_var}) \
            if include_markov_blanket else set(model.nodes())
    rules_text = "\n".join(
        sentence_func(model.get_cpds(n), rng)
        for n in sorted(scope)
    )


    # Evidence defining conditions
    evidence = evidence or {}
    evidence_str = ", ".join(f"{v}={s}" for v, s in evidence.items()) or "(none)"

    # Simple schema definition
    schema_stub = """<SCHEMA v2>
        {
        "variables": { … },      // all var names α-sorted
        "cpds": [ … ],           // each {var, parents, table, state_names}
        "query":   { … },
        "evidence":{ … }
        }
        </SCHEMA v2>"""

    ordering_notes = """
    STRICT ORDERING RULES:
    • “variables” map: keys α-sorted.
    • In each CPD:
    ◦ “parents” list α-sorted.
    ◦ For any var whose states include both “yes” and “no”, list states as ["yes","no"]; otherwise use the order from the model.
    ◦ “table”: rows follow the child's state order; columns follow parent-state combinations enumerated in descending lexicographic order with “yes”>“no”.  E.g. for two parents → [YY, YN, NY, NN].
    """

    # Final property assemble
    prompt = f"""
    You are given natural-language conditional-probability rules describing part of a
    Bayesian network.  Convert them into *one* JSON object exactly matching Schema v2.

    {ordering_notes}

    NETWORK RULES
    -------------
    {rules_text}

    EVIDENCE
    --------
    {evidence_str}

    QUERY
    -----
    Return P({query_var} = {target_state} | evidence) via the "query" field.

    {schema_stub}

    INSTRUCTIONS
    ------------
    Think silently and output **only** the JSON block—no extra commentary or markdown.
    """.strip()

    return prompt




# SLigthly different version of the prompt builder
def build_prompt_schema_general(
    model: BayesianNetwork,
    *,
    query_var: str,
    evidence: dict[str, str] | None = None,
    target_state: str | None = None,
    include_markov_blanket: bool = False,
    sentence_func: Callable[[TabularCPD, random.Random], str] = bayessian_network.shuffled_cpd_to_sentence,
    rng: random.Random = random,
) -> str:

    state_list = list(model.get_cpds(query_var).state_names[query_var])
    if target_state is None:
        target_state = rng.choice(state_list)
    elif target_state not in state_list:
        raise ValueError(f"{target_state!r} is not a state of {query_var}")


    scope = (set(model.get_markov_blanket(query_var)) | {query_var}) \
            if include_markov_blanket else set(model.nodes())

    state_block = "\n".join(
        f"{v}: {', '.join(model.states[v])}"
        for v in sorted(scope)
    )

    rules_text = "\n".join(
        sentence_func(model.get_cpds(v), rng) for v in sorted(scope)
    )

    evidence = evidence or {}
    evidence_str = ", ".join(f"{v}={s}" for v, s in evidence.items()) or "(none)"

    ordering_notes = r"""
    STRICT ORDERING RULES
    • "variables" map: keys α-sorted.
    • State order for every variable = order shown in the STATE LISTS block
    (yes/no keeps ["yes","no"]; nothing may be renamed).
    • Each CPD object MUST contain exactly:
        "var", "parents", "table", "state_names".
    • For every CPD
        - "parents" α-sorted.
        - Row index i = the i-th state in that variable's list.
        - Columns are generated by nested loops over **indices** from the
            parent state lists:

                for idx0 in parent0_states:
                    for idx1 in parent1_states:
                        ...
            The column order is therefore
            (0,0,…), (0,1,…), … , (max0,max1,…).

        - A ZERO-parent node must have table shape [n_states, 1]
            (one column; do NOT flatten).
    • Output ONE JSON block only — no markdown, headings, or commentary.
    """

    schema_stub = """<SCHEMA v2>
    {
    "variables": { … },
    "cpds": [ … ],
    "query":    { … },
    "evidence": { … }
    }
    </SCHEMA v2>"""

    prompt = f"""
    You are given conditional-probability rules AND exact state lists.  Convert
    them into ONE JSON object that follows *Schema v2*.

    {ordering_notes}

    STATE LISTS
    -----------
    {state_block}

    NETWORK RULES
    -------------
    {rules_text}

    EVIDENCE
    --------
    {evidence_str}

    QUERY
    -----
    Return P({query_var} = {target_state}) via the "query" field.

    {schema_stub}

    INSTRUCTIONS
    ------------
    Think silently and emit exactly ONE JSON block that satisfies every rule.
    """.strip()

    return prompt

