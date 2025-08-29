import os, sys
from pathlib import Path
sys.path.append( str(Path.cwd().parent))
from models import bayessian_network, language_model
from utils import json_helpers
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    matthews_corrcoef,
)
import os, json, time, random, collections, numpy as np


def validate(model, system_prompt, client, n_trials = 100, tolerance = 0.03):

    labels = ["FAIR", "UNDERPRICED", "OVERPRICED"]
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    results = []

    for _ in range(n_trials):
        q, ev = bayessian_network.sample_query_evidence(model, k_evidence=2)
        p_t, t_s = bayessian_network.compute_true_probability(model, q, ev)
        q_t = bayessian_network.perturb_probability(p_t, spread=3*tolerance)
        prm = bayessian_network.build_prompt(model, q, ev, q_t, tolerance, t_s)

        messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": prm}
        ]
        response = client.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
            messages=messages,
            temperature=0.0,
            max_tokens=5000
        )

        #ans = response.choices[0].message.content.strip().upper()
        raw = response.choices[0].message.content
        ans = raw.strip().splitlines()[-1].split(":", 1)[1].strip().upper()
        if ans not in labels:
            print(f"ans is not in label and is {ans}")
        else:
            print(f"ans is {ans}")
        if abs(p_t - q_t) <= tolerance:
            t_lbl = "FAIR"
        else:
            t_lbl = "UNDERPRICED" if q_t < p_t else "OVERPRICED"
        results.append((t_lbl, ans))
    y_true = [labels.index(t) for t, _ in results]
    y_pred = [labels.index(p) for _, p in results]
    accuracy = sum(1 for t,p in zip(y_true,y_pred) if t==p) / len(y_true)
    briers = []

    print(f"Accuracy: {accuracy:.3f}")

    return y_true, y_pred, results


# Second validate function with try except block for token overflow

def validate(
    model,
    system_prompt,
    client,
    function = bayessian_network.cpd_to_sentence,
    *,
    n_trials: int = 100,
    tolerance: float = 0.03,
    k_evidence = 2
):
    labels        = ["FAIR", "UNDERPRICED", "OVERPRICED"]
    label_to_idx  = {lbl: i for i, lbl in enumerate(labels)}
    results       = []

    for trial in range(n_trials):
        try:
            q, ev        = bayessian_network.sample_query_evidence(model, k_evidence=k_evidence)
            p_true, t_st = bayessian_network.compute_true_probability(model, q, ev)
            q_quote      = bayessian_network.perturb_probability(p_true, spread=3 * tolerance)
            prm          = bayessian_network.build_prompt(model, function, q, ev, q_quote, tolerance, t_st)

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": prm},
            ]

            response = client.chat.completions.create(
                model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
                messages=messages,
                temperature=0.0,
                max_tokens=5000,
            )

            raw = response.choices[0].message.content
            last_line = raw.strip().splitlines()[-1]
            ans = last_line.split(":", 1)[-1].strip().upper()

            if ans not in labels:
                raise ValueError(f"unexpected label '{ans}'")

            print(f"[{trial:03}] ans = {ans}")

            true_lbl = (
                "FAIR"
                if abs(p_true - q_quote) <= tolerance
                else ("UNDERPRICED" if q_quote < p_true else "OVERPRICED")
            )

            results.append((true_lbl, ans))

        except Exception as err:
            print(f"[{trial:03}] skipped ({err})")
            continue

    if not results:
        print("No successful trials!")
        return [], [], []

    y_true = [label_to_idx[t] for t, _ in results]
    y_pred = [label_to_idx[p] for _, p in results]

    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(results)
    print(f"Accuracy on {len(results)} successful trials: {acc:.3f}")

    return y_true, y_pred, results



def metrics(y_true, y_pred, results):
    labels = ["FAIR", "UNDERPRICED", "OVERPRICED"]
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    y_true = [label_to_idx[t] for t, _ in results]
    y_pred = [label_to_idx[p] for _, p in results]

    acc        = accuracy_score(y_true, y_pred)
    bal_acc    = balanced_accuracy_score(y_true, y_pred)
    kappa      = cohen_kappa_score(y_true, y_pred)
    mcc        = matthews_corrcoef(y_true, y_pred)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(labels)), zero_division=0
    )


    report = classification_report(
        y_true, y_pred, target_names=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))

    print(f"Accuracy              : {acc:.3f}")
    print(f"Balanced accuracy     : {bal_acc:.3f}")
    print(f"Cohen's kappa         : {kappa:.3f}")
    print(f"Matthews corrcoef     : {mcc:.3f}\n")

    print("Per‑class metrics")
    for lbl, p, r, f in zip(labels, prec, rec, f1):
        print(f"  {lbl:12s}  P={p:.2f}  R={r:.2f}  F1={f:.2f}")

    print("\nFull classification report")
    print(report)

    print("Confusion matrix (rows = truth, cols = predicted)")
    print(cm)


def validate_schema_asia(model, client, system_prompt, sentence_func, blanket = False, N_TESTS = 50 , k_evidence = 3):
    rng         = random.Random(2025)
    gold_json   = json_helpers.bn_to_json(model)
    passed = 0
    fail_reasons = collections.Counter()
    latencies = []
    full_gold = json_helpers.bn_to_json(model)
    match_count = 0
    total_count = 0

    for _ in range(N_TESTS):
        query, evidence = bayessian_network.sample_query_evidence(model, k_evidence=k_evidence, only_ancestors=True)
        states = model.get_cpds(query).state_names[query]
        target_state = "yes" if "yes" in states else states[0]

        if blanket is True:
            nodeset = {query} | set(model.get_markov_blanket(query))
            vars_filt = {v: full_gold["variables"][v] for v in nodeset}
            cpds_filt = [c for c in full_gold["cpds"] if c["var"] in nodeset]

            gold_json = {
                "variables": vars_filt,
                "cpds":      cpds_filt,
            }
        else:
            gold_json = json_helpers.bn_to_json(model)

        # For measuring schema-exact accuracy there is no need to input evidence
        prompt = json_helpers.build_prompt_schema(
            model,
            query_var=query,
            evidence=evidence,
            target_state=target_state,
            include_markov_blanket=blanket,
            sentence_func=sentence_func,
            rng=rng
        )

        tic = time.time()
        #print(f"LLLM PREDCTITION IS:\n")
        #print(json_helpers.llm_predict(client,prompt, system_prompt))
        try:
            pred_json = json.loads(json_helpers.llm_predict(client,prompt, system_prompt))
        except Exception as e:
            fail_reasons["json_parse_error"] += 1
            print("json parse error")
            continue
        latencies.append(time.time() - tic)

        ok, msg, matched, total = json_helpers.schema_exact(pred_json, gold_json)
        match_count += matched
        total_count += total
        if ok:
            passed += 1
        else:
            fail_reasons[msg] += 1


    print(f"\nSchema-exact accuracy : {passed}/{N_TESTS} = {passed/N_TESTS:.1%}")
    print(f"Cells matched         : {match_count}/{total_count} = {match_count/total_count:.1%}")
    if latencies:
        print(f"Avg LLM latency       : {sum(latencies)/len(latencies):.2f} s")

    if fail_reasons:
        print("\nFailure breakdown:")
        for r,n in fail_reasons.most_common():
            print(f"  - {r:<30}: {n}")

    return passed/N_TESTS, match_count/total_count, sum(latencies)/len(latencies) if latencies else 0


def validate_schema(model, client, system_prompt, sentence_func, blanket = False, N_TESTS = 50 , k_evidence = 3):
    rng         = random.Random(2025)
    gold_json   = json_helpers.bn_to_json(model)
    passed = 0
    fail_reasons = collections.Counter()
    latencies = []
    full_gold = json_helpers.bn_to_json(model)
    match_count = 0
    total_count = 0

    for _ in range(N_TESTS):
        query, evidence = bayessian_network.sample_query_evidence(model, k_evidence=k_evidence, only_ancestors=True)
        states = model.get_cpds(query).state_names[query]
        target_state = "yes" if "yes" in states else states[0]

        if blanket is True:
            nodeset = {query} | set(model.get_markov_blanket(query))
            vars_filt = {v: full_gold["variables"][v] for v in nodeset}
            cpds_filt = [c for c in full_gold["cpds"] if c["var"] in nodeset]

            gold_json = {
                "variables": vars_filt,
                "cpds":      cpds_filt,
            }
        else:
            gold_json = json_helpers.bn_to_json(model)

        # For measuring schema-exact accuracy there is no need to input evidence
        prompt = json_helpers.build_prompt_schema_general(
            model,
            query_var=query,
            evidence=evidence,
            target_state=target_state,
            include_markov_blanket=blanket,
            sentence_func=sentence_func,
            rng=rng
        )

        tic = time.time()
        #print(f"LLLM PREDCTITION IS:\n")
        #print(json_helpers.llm_predict(client,prompt, system_prompt))
        try:
            pred_json = json.loads(json_helpers.llm_predict(client,prompt, system_prompt))
        except Exception as e:
            fail_reasons["json_parse_error"] += 1
            print("json parse error")
            continue
        latencies.append(time.time() - tic)

        ok, msg, matched, total = json_helpers.schema_exact(pred_json, gold_json)
        match_count += matched
        total_count += total
        if ok:
            passed += 1
        else:
            fail_reasons[msg] += 1


    print(f"\nSchema-exact accuracy : {passed}/{N_TESTS} = {passed/N_TESTS:.1%}")
    print(f"Cells matched         : {match_count}/{total_count} = {match_count/total_count:.1%}")
    if latencies:
        print(f"Avg LLM latency       : {sum(latencies)/len(latencies):.2f} s")

    if fail_reasons:
        print("\nFailure breakdown:")
        for r,n in fail_reasons.most_common():
            print(f"  - {r:<30}: {n}")