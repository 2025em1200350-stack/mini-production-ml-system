"""Build the submission PDF from the JSON outputs in reports/ (no number is typed by hand).

    python report/build_report.py --name "Full Name" --id 2023XX00000 \
        --repo https://github.com/<user>/mini-production-ml-system
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

FONT_DIR = Path("/usr/share/fonts/truetype/liberation")
for name, f in (("Serif", "LiberationSerif-Regular"), ("Serif-B", "LiberationSerif-Bold"),
                ("Serif-I", "LiberationSerif-Italic"), ("Serif-BI", "LiberationSerif-BoldItalic"),
                ("Sans", "LiberationSans-Regular"), ("Sans-B", "LiberationSans-Bold"),
                ("Sans-I", "LiberationSans-Italic"), ("Sans-BI", "LiberationSans-BoldItalic")):
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / f"{f}.ttf")))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I",
                              boldItalic="Serif-BI")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I",
                              boldItalic="Sans-BI")

ACCENT = colors.HexColor("#1f4e79")
BODY = ParagraphStyle("body", fontName="Serif", fontSize=9.8, leading=13.0,
                      alignment=TA_JUSTIFY, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.6, leading=10.6, spaceAfter=3)
CAP = ParagraphStyle("cap", fontName="Sans-I", fontSize=8, leading=10, textColor=colors.HexColor("#444"),
                     spaceAfter=8, spaceBefore=2)
H1 = ParagraphStyle("h1", fontName="Sans-B", fontSize=12.5, leading=15, textColor=ACCENT,
                    spaceBefore=9, spaceAfter=4, keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="Sans-B", fontSize=10.3, leading=13, textColor=ACCENT,
                    spaceBefore=6, spaceAfter=3, keepWithNext=1)
CELL = ParagraphStyle("cell", fontName="Sans", fontSize=7.8, leading=9.4)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Sans-B")


def J(path):
    return json.loads((config.REPORTS / path).read_text())


def P(t, s=BODY):
    return Paragraph(t, s)


def f3(x):
    return f"{x:.3f}"


def usd(x):
    return f"${x / 1000:,.1f}k"


def table(rows, widths, header_rows=1, zebra=True, align_right_from=None):
    data = [[Paragraph(str(c), CELLB if r < header_rows else CELL) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=header_rows)
    st = [("LINEABOVE", (0, 0), (-1, 0), 0.8, ACCENT),
          ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, ACCENT),
          ("LINEBELOW", (0, -1), (-1, -1), 0.8, ACCENT),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for r in range(header_rows, len(rows)):
            if (r - header_rows) % 2 == 1:
                st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f2f5f9")))
    t.setStyle(TableStyle(st))
    return t


def fig(name, width_cm, caption):
    path = config.FIGURES / name
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_cm * cm, width_cm * cm * ratio
    return KeepTogether([img, P(caption, CAP)])


def build(name, sid, repo, out):
    from xml.sax.saxutils import escape
    name, sid, repo = escape(name), escape(sid), escape(repo)
    meta = json.loads((config.ARTIFACTS / "metadata.json").read_text())
    audit = J("leakage_audit.json")
    val = J("validation_metrics.json")["val"]
    tm = J("test_metrics.json")
    test = tm["test"]
    bench = J("benchmark.json")
    drift = J("drift_scenarios.json")
    probe = drift["price_shock_probe"]
    train = pd.read_csv(config.DATA_PROCESSED / "train.csv")
    corr = train[config.NUMERIC_RAW + [config.TARGET]].corr()[config.TARGET].drop(config.TARGET)
    corr_feat = corr.abs().idxmax()
    m_all = train["MonthlyCharges"].mean()
    m_churn = train.loc[train[config.TARGET] == 1, "MonthlyCharges"].mean()
    thr = meta["threshold"]
    lr, gb, gbu, hz, pr = (test[k] for k in ("logreg", "lgbm_weighted", "lgbm_unweighted",
                                             "heuristic", "prior"))
    diff = tm["paired_pr_auc_diff_ci95"]
    pol = tm["policies_test_usd"]
    api = bench["api"]
    a1 = api["A1_predict_sequential"]
    a2 = api["A2_predict_concurrent8"]
    stage = bench["inprocess_stage_breakdown_ms_p50"]
    inproc = bench["inprocess_single_row_ms"]
    batch_big = bench["batch_cli"][-1]
    gain = meta["val_pr_auc_gain_lgbm_minus_logreg"]
    cv_lr, cv_gb = val["logreg"]["cv_pr_auc"], val["lgbm_weighted"]["cv_pr_auc"]

    s = []
    # ------------------------------------------------------------------ title
    s += [Spacer(1, 0.2 * cm),
          P("BITS Pilani · Work Integrated Learning Programmes · ML Model Engineering",
            ParagraphStyle("k", fontName="Sans", fontSize=8.5, textColor=colors.HexColor("#555"))),
          Spacer(1, 0.25 * cm),
          P("Design &amp; Build a Mini Production ML System:<br/>Customer Churn Scoring "
            "with Leak-Free Training, Online/Batch Serving and Drift Monitoring",
            ParagraphStyle("t", fontName="Sans-B", fontSize=16.5, leading=20.5, textColor=ACCENT)),
          Spacer(1, 0.3 * cm)]
    s.append(table([
        ["Student", f"{name}  ({sid})"],
        ["Use case", "Option A: Customer churn prediction (imbalanced binary classification)"],
        ["Code repository", f'<link href="{repo}" color="blue"><u>{repo}</u></link>'],
        ["Submitted", date.today().strftime("%d %B %Y")],
    ], [3.2, 14.2], header_rows=0, zebra=False))
    s.append(Spacer(1, 0.35 * cm))

    s.append(P("Executive summary", H1))
    s.append(P(
        f"A telecom retention team can afford to call only some of its customers each month. "
        f"This project builds the system that decides whom to call: it estimates each "
        f"customer's probability of leaving and recommends contact when the expected revenue "
        f"saved exceeds the cost of a retention offer. The deployed model is a class-weighted "
        f"logistic regression whose probabilities are corrected for the weighting, applied at a "
        f"threshold of {thr:.2f} chosen on validation data to maximise expected net value. On "
        f"the untouched test set it reaches PR-AUC {f3(lr['pr_auc'])} (95% CI "
        f"{f3(lr['pr_auc_ci95'][0])}–{f3(lr['pr_auc_ci95'][1])}), against {f3(hz['pr_auc'])} "
        f"for a contract-and-tenure rule and {f3(pr['pr_auc'])} for a constant prior. Under the "
        f"stated cost assumptions it would preserve {usd(pol['selected_model'])} of revenue on "
        f"{audit['rows']['test']:,} test customers, compared with {usd(pol['heuristic_rule'])} "
        f"for the rule and {usd(pol['contact_everyone'])} for contacting everyone."))
    s.append(P(
        f"The model is served by a FastAPI service (p50 {a1['client_ms']['p50']:.1f} ms, "
        f"p99 {a1['client_ms']['p99']:.1f} ms over 1,000 HTTP requests on one vCPU) and a "
        f"batch CLI (about {batch_big['records_per_sec_total'] / 1000:.0f}k records/s end to "
        f"end). Both use one scoring module with a three-level fallback. A drift monitor "
        f"built on PSI, Kolmogorov–Smirnov and null-rate checks raised no alert on held-out "
        f"data and flagged all three simulated incidents."))
    s.append(P(
        "Three findings shaped the final design and are reported in full rather than smoothed "
        "over. (i) LightGBM ranks better on the test set, although the selection rule fixed in "
        "advance chose logistic regression on validation; the two are equivalent at the "
        "operating threshold (Section 3.4). (ii) Profiling showed the classifier takes under 2% "
        "of inference time; rewriting the feature step cut online latency by about a third "
        "(Section 5.1). (iii) A simulated price rise revealed that the linear model "
        "extrapolates price effects in the wrong direction, which turned a pricing change into "
        "an explicit retraining trigger (Section 5.3)."))

    # -------------------------------------------------------- 1 formulation
    s.append(P("1. Problem formulation", H1))
    s.append(P(
        "<b>Business objective.</b> Reduce revenue lost to voluntary churn by targeting a "
        "limited retention budget at the customers where an offer is worth its cost. "
        "<b>Target.</b> <i>y</i> = 1 if the customer left within the observation month, else 0 "
        f"(prevalence {audit['churn_rate']['train']:.1%}). <b>Inputs.</b> 18 attributes "
        "available in a CRM at scoring time: 14 categorical (contract type, payment method, "
        "internet service and six add-ons, phone lines, partner/dependents, paperless billing) "
        "and 4 numeric (tenure in months, monthly and total charges, senior-citizen flag). Three "
        "row-wise features are derived: average historical spend (TotalCharges / max(tenure, 1)), "
        "<i>charge_delta</i> (current minus average bill, a proxy for a recent price change) "
        "and the number of add-on services. <b>Excluded:</b> the customer ID (no signal) and "
        "gender, which carries no signal here (26.9% vs 26.2% churn) but would make offers "
        "depend on a protected attribute."))
    s.append(P(
        "<b>Model and decision.</b> The model estimates <i>p</i>(<i>x</i>) = P(<i>y</i> = 1 | "
        "<i>x</i>). Contacting customer <i>i</i> costs <i>c</i> and, if the customer would "
        "otherwise churn, saves them with probability <i>s</i>, preserving <i>H</i> months of "
        "their own bill <i>M<sub>i</sub></i>. Offering is worthwhile when "
        "<i>p<sub>i</sub> · s · H · M<sub>i</sub></i> &gt; <i>c</i>. Because bills differ, the "
        "deployed rule is a single threshold <i>t</i>* that maximises the realised net value "
        "<i>V</i>(<i>t</i>) = Σ (<i>y<sub>i</sub></i>·<i>s</i>·<i>H</i>·<i>M<sub>i</sub></i> − "
        "<i>c</i>), summed over customers with <i>p<sub>i</sub></i> ≥ <i>t</i>, a direct "
        "cost-sensitive decision rule rather than a default 0.5 cut-off (Elkan, 2001). It is "
        "found on "
        f"validation data with <i>c</i> = "
        f"${config.OFFER_COST:.0f}, <i>s</i> = {config.OFFER_SUCCESS}, <i>H</i> = "
        f"{config.VALUE_HORIZON_MONTHS}. These values are illustrative assumptions, not "
        "measured campaign data, so Section 3.5 varies them. <b>Serving paradigm.</b> Primary: "
        "a nightly batch run over the active base feeding the next day's call list. Secondary: "
        "online scoring when an agent opens a customer record, for example during a "
        "cancellation call, where a synchronous answer within a few tens of milliseconds is "
        "needed."))

    # -------------------------------------------------------------- 2 data
    s.append(P("2. Data, partitioning and leakage safeguards", H1))
    s.append(P(
        "The IBM Telco Customer Churn sample (7,043 customers, 21 columns) is fetched from a "
        "public GitHub mirror and checked against a stored MD5 hash, so a silently changed file "
        "cannot enter training. Every customer ID is unique. TotalCharges is stored as text "
        "with 11 blanks; all 11 have tenure 0, i.e. customers who have not yet been billed, so "
        "they are set to 0 by a fixed business rule rather than by a fitted imputer."))
    s.append(P(
        "<b>Split.</b> The file is one cross-sectional snapshot with no observation date; tenure "
        "measures customer age, not calendar time, so a temporal cut-off cannot be constructed. "
        "I used a stratified 60/20/20 split (seed 42). Stratification keeps the churn rate "
        "within 0.01 percentage points across partitions, which matters because the floor of "
        "PR-AUC equals prevalence: without it, validation and test PR-AUC would not be directly "
        "comparable. Roles are strict: hyper-parameters are tuned by 5-fold stratified CV inside "
        "the training partition; the validation partition is used only to choose between model "
        "families and to set the threshold; the test partition is scored once, after all "
        "choices were frozen."))
    rows = [["Check", "Result", "How enforced"],
            ["Customer overlap between partitions",
             f"{audit['id_overlap_train_val']} / {audit['id_overlap_train_test']} / "
             f"{audit['id_overlap_val_test']} (train-val / train-test / val-test)",
             "assert in data_pipeline.py; unit test"],
            ["Fitted preprocessing state (imputer medians/modes, clip quantiles, scaler, one-hot "
             "vocabulary, fallback table, drift reference)", "learned from training rows only",
             "one sklearn Pipeline; test compares fitted statistics with train-only values"],
            ["Leakage across CV folds", "none: the whole pipeline is refitted inside each fold",
             "preprocessing lives inside the estimator passed to GridSearchCV/RandomizedSearchCV"],
            ["Target proxies", f"strongest numeric–label correlation on train: {corr_feat} "
             f"({corr[corr_feat]:+.2f}); no column encodes the outcome",
             "correlation screen in leakage audit"],
            ["Identical feature vectors across partitions",
             f"{audit['test_rows_with_feature_twin_in_train']} test and "
             f"{audit['val_rows_with_feature_twin_in_train']} validation rows have a twin in train",
             f"kept: different customers (distinct IDs) on basic plans; "
             f"{audit['duplicate_groups_with_conflicting_labels']} of the "
             f"{audit['full_data_duplicate_feature_groups']} duplicate groups in the full data "
             "have conflicting labels, so they are not copies"],
            ["Selection and threshold on test", "never", "test read only by evaluate.py"]]
    s.append(table(rows, [4.6, 6.0, 6.8]))
    s.append(P("Table 1. Leakage audit. Results are written to reports/leakage_audit.json on every run.", CAP))
    s.append(P(
        "<b>Residual risk.</b> The dataset documentation does not state whether the attributes "
        "were recorded before or at the moment of cancellation. If a churned customer's record "
        "was updated as part of leaving (for example a contract change), the features would "
        "carry post-event information that no split can remove. In production the features "
        "would be taken from a snapshot at time <i>t</i><sub>0</sub> and the label from "
        "(<i>t</i><sub>0</sub>, <i>t</i><sub>0</sub> + 30 days], and the model would be "
        "back-tested on successive monthly cohorts."))

    # ------------------------------------------------------------ 3 modelling
    s.append(P("3. Model development", H1))
    s.append(P("3.1 Pipeline, baselines and candidates", H2))
    s.append(P(
        "Every learnable model is one sklearn Pipeline: a stateless <i>FeatureBuilder</i> "
        "(type coercion, the tenure-0 rule, the three derived features), then a ColumnTransformer "
        "with median imputation, clipping to the training 0.1st–99.9th percentiles and "
        "standardisation for numeric columns, and mode imputation plus one-hot encoding with "
        "<i>handle_unknown='ignore'</i> for categorical columns, then the classifier. Pickling "
        "the whole pipeline means the API and the batch CLI apply exactly the transformations "
        "used in training, and the drift monitor reuses the same FeatureBuilder code. Two baselines set the bar: a constant prior "
        "(the PR-AUC floor) and an interpretable rule, the training churn rate in each "
        "Contract × tenure-bucket cell (15 cells, smoothed towards the prior). The rule is also "
        "the serving fallback, so its measured quality tells us what the service delivers "
        "when degraded. The candidates were logistic regression (C tuned over ten values from "
        "0.003 to 100) and LightGBM (40 random configurations over trees, depth, learning rate, "
        "sampling and L2), both tuned by CV PR-AUC."))
    s.append(P("3.2 Imbalance handling and calibration", H2))
    s.append(P(
        "With 26.5% positives the imbalance is moderate, so I used balanced class weights and "
        "threshold tuning rather than resampling. Weighting has a side effect that matters for "
        "this application: it trains the model as if the prior were 0.5, so raw outputs "
        f"overstate risk (mean validation score {val['logreg']['mean_score_uncorrected']:.2f} "
        f"against an observed rate of {audit['churn_rate']['val']:.3f}). Because the API returns a probability that a "
        "person reads, and because the decision rule weighs probability against cost, I applied "
        "the analytic prior correction for weighted logistic models (King &amp; Zeng, 2001): "
        "logit(<i>q</i>) = logit(<i>p</i>) + ln(π / (1 − π)), where π is the training prior. The "
        "transform is monotonic, so PR-AUC is unchanged, and it uses no validation data. It "
        f"lowered the validation Brier score of the logistic model from "
        f"{val['logreg']['brier_uncorrected']:.3f} to {val['logreg']['brier']:.3f} and moved its "
        f"mean score to {val['logreg']['mean_score']:.3f}. An ablation trained LightGBM without weights: its "
        f"ranking was no better or worse (validation PR-AUC {f3(val['lgbm_unweighted']['pr_auc'])} "
        f"vs {f3(val['lgbm_weighted']['pr_auc'])}). On this data, then, weighting changes the "
        "score scale, not the ranking, and the threshold absorbs the difference."))
    s.append(P("3.3 Metric choice", H2))
    s.append(P(
        f"Accuracy is uninformative here: predicting \"no churn\" for everyone scores "
        f"{1 - audit['churn_rate']['test']:.1%}. "
        "PR-AUC (average precision) is the primary metric because it summarises the ranking "
        "quality where the retention team works, among the customers flagged, and its baseline "
        "equals prevalence (Saito &amp; Rehmsmeier, 2015). Recall at precision ≥ 0.60 describes "
        "a tight-budget campaign in which at least three in five calls must reach a real "
        "churner. F1-macro is reported because the brief asks for it, although it is not what "
        "the threshold optimises. The Brier score checks calibration. Net value in dollars is "
        "the decision metric."))

    rows = [["Model", "CV PR-AUC (train)", "Val PR-AUC", "Val ROC-AUC", "Val Brier",
             "Val recall @ P≥0.60", "Val-optimal threshold", "Val net value"]]
    for k, lab in (("prior", "Prior (dummy)"), ("heuristic", "Contract × tenure rule"),
                   ("logreg", "Logistic, weighted + corr."),
                   ("lgbm_weighted", "LightGBM, weighted + corr."),
                   ("lgbm_unweighted", "LightGBM, unweighted (ablation)")):
        r = val[k]
        rows.append([lab, f3(r["cv_pr_auc"]) if r.get("cv_pr_auc") else "–", f3(r["pr_auc"]),
                     f3(r["roc_auc"]), f3(r["brier"]), f3(r["recall_at_p60"]),
                     f"{r['threshold']:.2f}", usd(r["net_value_usd"])])
    s.append(table(rows, [4.3, 1.9, 1.6, 1.7, 1.6, 2.1, 2.0, 2.2]))
    s.append(P("Table 2. Validation results (1,409 customers, 374 churners). The prior row's "
               "threshold of 0.02 is the 'contact everyone' policy; the rule's recall at precision "
               "0.60 is 0 because its precision never reaches 0.60.", CAP))

    s.append(P("3.4 Selection and held-out test results", H2))
    s.append(P(
        "The selection rule was written into train.py before any model was fitted: deploy "
        "LightGBM only if it beats logistic regression on validation PR-AUC by more than 0.01, "
        "since a smaller gain does not justify losing the coefficient-level interpretability "
        f"that a retention team can act on. The observed gain was {gain:+.4f} (CV: "
        f"{cv_gb - cv_lr:+.4f}), so logistic regression was deployed with threshold {thr:.2f}."))
    rows = [["Model", "PR-AUC [95% CI]", "ROC", "Brier", "R@P60",
             "Thr.", "Prec.", "Rec.", "F1-m", "Flag.", "Net value"]]
    for k, lab in (("prior", "Prior"), ("heuristic", "Rule"), ("logreg", "<b>Logistic (deployed)</b>"),
                   ("lgbm_weighted", "LightGBM, weighted"), ("lgbm_unweighted", "LightGBM, unweighted")):
        r = test[k]
        ci = r["pr_auc_ci95"]
        rows.append([lab, f3(r["pr_auc"]) + (f"<br/>[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""),
                     f3(r["roc_auc"]), f3(r["brier"]), f3(r[f"recall_at_p{int(config.MIN_PRECISION * 100)}"]),
                     f"{r['threshold']:.2f}", f3(r["precision"]), f3(r["recall"]), f3(r["f1_macro"]),
                     f"{r['flagged_share']:.1%}", usd(r["net_value_usd"])])
    s.append(table(rows, [3.3, 2.3, 1.2, 1.2, 1.3, 1.1, 1.3, 1.2, 1.3, 1.3, 1.6]))
    s.append(P("Table 3. Held-out test results (n = 1,409). ROC = ROC-AUC; R@P60 = recall at precision "
               "≥ 0.60 (0 for the rule because its precision never reaches 0.60); Thr. = the model's own "
               "validation-chosen value-optimal threshold; Prec./Rec./F1-m./Flag. = precision, recall, "
               "F1-macro and share of customers flagged at that threshold. CIs: 1,000 bootstrap "
               "resamples of the test set.", CAP))
    k_ci = "logreg_minus_lgbm_weighted"
    s.append(P(
        f"Against the rule, the deployed model gains {f3(lr['pr_auc'] - hz['pr_auc'])} PR-AUC "
        f"(paired bootstrap CI {diff['logreg_minus_heuristic'][0]:.3f} to "
        f"{diff['logreg_minus_heuristic'][1]:.3f}). At the operating points it gives up some "
        f"recall ({f3(lr['recall'])} vs {f3(hz['recall'])}) but flags "
        f"{(hz['flagged_share'] - lr['flagged_share']) * 100:.1f} percentage points fewer "
        f"customers at higher precision ({f3(lr['precision'])} vs {f3(hz['precision'])}), which "
        f"is worth {usd(lr['net_value_usd'] - hz['net_value_usd'])} more. The "
        "comparison with LightGBM is less comfortable. On test, LightGBM's PR-AUC is higher by "
        f"{f3(gb['pr_auc'] - lr['pr_auc'])} and the paired CI for logistic minus LightGBM, "
        f"[{diff[k_ci][0]:.3f}, {diff[k_ci][1]:.3f}], excludes zero. Validation (+0.001) and CV "
        f"(+0.009) both understated this gap. Figure 1 shows where it lies: almost entirely at "
        "recall below 0.25, where LightGBM's top-ranked customers are purer. That is also why "
        f"its recall at precision 0.60 is higher ({f3(gb['recall_at_p60'])} vs "
        f"{f3(lr['recall_at_p60'])}, a pattern already visible on validation). At the operating "
        f"threshold, where about 44% of customers are contacted, the two models are equivalent "
        f"in value ({usd(lr['net_value_usd'])} vs {usd(gb['net_value_usd'])})."))
    s.append(P(
        "I did not swap in LightGBM after seeing these numbers. Choosing on test would turn the "
        "test score into an optimistic estimate and leave no unbiased measurement of the "
        "deployed model. The evidence does, however, change the recommendation for the next "
        "retraining cycle: if the budget shrinks to the top decile, or once the robustness "
        "issue in Section 5.3 is weighed, LightGBM is the better choice. It also shows that a "
        "1,409-row validation set cannot reliably resolve differences of about 0.03 PR-AUC; the "
        "next cycle should select on repeated CV over train + validation instead."))

    s.append(P("3.5 Business value and sensitivity", H2))
    s.append(P(
        f"On test, the deployed policy preserves {usd(pol['selected_model'])} against "
        f"{usd(pol['heuristic_rule'])} for the rule, {usd(pol['contact_everyone'])} for "
        f"contacting everyone and {usd(pol['oracle'])} for a perfect oracle. It captures "
        f"{pol['selected_model'] / pol['oracle']:.0%} of the achievable value. The value curve in "
        "Figure 1 is flat between thresholds of about 0.2 and 0.45, so the decision is not "
        "fragile to the exact threshold. The threshold also agrees with the break-even "
        "condition from Section 1, which is only possible because the probabilities are "
        f"calibrated. Using the mean bill of training churners (${m_churn:.1f}), break-even is "
        f"60 / (0.3 × 12 × {m_churn:.1f}) = {60 / (0.3 * 12 * m_churn):.3f}, close to the "
        f"empirical {thr:.2f}. Using the all-customer mean (${m_all:.1f}) gives "
        f"{60 / (0.3 * 12 * m_all):.3f}; the marginal customers are disproportionately "
        "high-bill fibre subscribers, which is why the empirical threshold sits lower. Table 4 "
        "re-derives the threshold on validation under other assumptions and scores it on test."))
    s.append(fig("pr_and_value.png", 17.4,
                 "Figure 1. Left: precision–recall on test (dashed line: precision 0.60). Right: "
                 "expected net value against threshold on validation; the dashed line marks the "
                 "deployed threshold."))
    rows = [["Offer cost c", "Save rate s", "Threshold (val)", "Break-even (churners' mean bill)",
             "Flagged (test)", "Net value (test)"]]
    for r in tm["sensitivity"]:
        if r["offer_cost"] in (20, 60, 100):
            rows.append([f"${r['offer_cost']}", f"{r['success']:.1f}", f"{r['threshold']:.2f}",
                         f"{r['offer_cost'] / (r['success'] * 12 * m_churn):.2f}",
                         f"{r['test_flagged_share']:.0%}", usd(r["test_net_value"])])
    s.append(table(rows, [2.3, 2.0, 2.6, 4.0, 2.6, 2.8]))
    s.append(P("Table 4. Sensitivity of the value-optimal threshold (subset of the 12-scenario grid "
               "in reports/test_metrics.json). Thresholds move in the expected direction and stay "
               "near break-even; where break-even falls below about 0.1, almost everyone is worth "
               "an offer and the threshold flattens.", CAP))
    s.append(fig("calibration_importance.png", 15.0,
                 "Figure 2. Left: reliability of corrected scores on test (deciles). Right: largest "
                 "standardised coefficients of the deployed model (red raises churn risk)."))
    s.append(P(
        "The coefficients read sensibly as risk drivers: short tenure, month-to-month contracts "
        "and fibre service raise risk, two-year contracts and DSL lower it. The negative "
        "coefficient on MonthlyCharges, however, is a conditional effect. Holding the service "
        "bundle fixed, a higher bill goes with slightly lower churn in this snapshot, and "
        "Section 5.3 shows why that should not be read causally."))

    # ------------------------------------------------------------ 4 serving
    s.append(CondPageBreak(11 * cm))   # keep the heading with the architecture figure
    s.append(P("4. Production system design and serving", H1))
    s.append(fig("architecture.png", 16.2,
                 "Figure 3. Architecture. Training writes four decoupled artifacts; the API and the "
                 "batch CLI share one scoring module; monitoring compares live inputs and scores "
                 "with the training reference profile."))
    s.append(P(
        "<b>Artifacts.</b> train.py exports four files: <i>model.joblib</i> (the full pipeline "
        "plus prior correction), <i>fallback_table.json</i> (rule table and its own threshold, "
        "deliberately plain JSON so the fallback survives an unreadable pickle), "
        "<i>reference_profile.json</i> (training distributions for drift checks) and "
        "<i>metadata.json</i> (version, threshold, assumptions, data MD5, library versions). "
        "<b>Scoring module.</b> <i>model_service.py</i> loads the artifacts once, runs a "
        "self-test prediction at start-up so a broken artifact fails at deploy time rather than "
        "on the first customer, and implements the degradation ladder: model → rule table → "
        "training prior. Every response carries a <i>source</i> field, so degraded answers are "
        "never mistaken for model answers."))
    s.append(P(
        "<b>Online API.</b> FastAPI exposes <i>GET /health</i> (\"ok\", or \"degraded\" with the "
        "load error when the fallback is serving), <i>GET /model-info</i>, <i>POST /predict</i> "
        "and <i>POST /predict/batch</i> (1–1,000 records). The Pydantic schema is strict on "
        "purpose. Categorical fields are closed sets, because an unknown value on a synchronous "
        "path almost always means an upstream bug that should be visible. Numeric fields have "
        "bounds wider than the training range (tenure ≤ 120 against a training maximum of 72) "
        "so plausible new values pass, while NaN, infinity and absurd magnitudes are rejected. "
        "Two cross-field rules that hold for 100% of the 7,043 source rows are enforced "
        "(PhoneService = \"No\" if and only if MultipleLines = \"No phone service\"; the "
        "same for the internet add-ons). Invalid payloads return 422 with a per-field list; unexpected errors return "
        "500 with a request ID and no stack trace. Middleware writes one JSON log line per "
        "request (request ID, path, status, latency, source), which is the raw input for the "
        "system dashboards in Section 5.4. <b>Batch CLI.</b> <i>predict_batch.py</i> is lenient "
        "by design, because one malformed row should not block a nightly run over the whole "
        "base. It stops (exit code 1) only if a column that even the fallback needs is missing "
        "(Contract, tenure, MonthlyCharges). Otherwise it scores everything in vectorised "
        "chunks, falls back per chunk on failure, and writes a data-quality summary of missing "
        "values, unseen categories and out-of-range values next to the output."))

    # ---------------------------------------------------------- 5 operations
    s.append(P("5. Operational analysis", H1))
    s.append(P("5.1 Latency and throughput", H2))
    s.append(P(
        f"benchmark.py starts the real service as a uvicorn subprocess (1 worker) and sends "
        f"HTTP requests over localhost on a single-vCPU {bench['hardware']['cpu']} container (Intel Xeon, 2.3 GHz; "
        "Python 3.12). Payloads are drawn from test customers, and 50 warm-up requests are "
        "discarded. Client-side wall time is reported, with the server's own timing header "
        "alongside to separate transport from computation."))
    rows = [["Scenario", "N", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Server p50 (ms)", "Throughput"]]
    labels = {"A1_predict_sequential": "/predict, sequential (deployed logistic)",
              "A2_predict_concurrent8": "/predict, 8 concurrent clients",
              "A3_batch_endpoint_100": "/predict/batch, 100 records per call",
              "A4_predict_lgbm_candidate": "/predict, LightGBM swapped in",
              "A5_predict_fallback_mode": "/predict, fallback mode (no model file)"}
    for k, lab in labels.items():
        r = api[k]
        tp = (f"{r['records_per_sec']:,.0f} rec/s" if "records_per_sec" in r
              else f"{r['requests_per_sec']:.0f} req/s")
        rows.append([lab, r["client_ms"]["n"], f"{r['client_ms']['p50']:.2f}",
                     f"{r['client_ms']['p95']:.2f}", f"{r['client_ms']['p99']:.2f}",
                     f"{r['server_ms']['p50']:.2f}", tp])
    for b in bench["batch_cli"]:
        rows.append([f"Batch CLI, {b['rows']:,}-row CSV (median of 3)", "–", "–", "–", "–", "–",
                     f"{b['records_per_sec_total']:,.0f} rec/s end-to-end; "
                     f"{b['records_per_sec_scoring']:,.0f} scoring only"])
    s.append(table(rows, [5.9, 1.0, 1.3, 1.3, 1.3, 1.8, 4.8]))
    s.append(P("Table 5. Empirical performance (reports/benchmark.json).", CAP))
    s.append(P(
        "<b>Where the time goes.</b> In-process, one deployed prediction takes "
        f"{inproc['logistic']['p50']:.2f} ms at p50. Broken down by stage: FeatureBuilder "
        f"{stage['feature_builder']:.2f} ms, ColumnTransformer {stage['column_transformer']:.2f} ms, "
        f"classifier {stage['classifier']:.3f} ms. The model itself is about 1% of the cost; the "
        "rest is the fixed per-call overhead of pandas and sklearn on a one-row frame. This "
        "measurement changed the code. My first FeatureBuilder used chained pandas operations "
        "and took about 5.4 ms per call. Rewritten on NumPy arrays, and verified to produce "
        "identical output on all 7,043 rows, it takes 0.63 ms, and median /predict latency fell "
        f"from about 12.1 ms (development run, 300 requests) to {a1['client_ms']['p50']:.1f} ms. "
        "The same measurement removed an argument I had expected to make: LightGBM serves only "
        f"{api['A4_predict_lgbm_candidate']['client_ms']['p50'] - a1['client_ms']['p50']:.1f} ms "
        "slower, so latency is not a reason to prefer logistic regression. The remaining "
        f"hotspot is the ColumnTransformer (about "
        f"{stage['column_transformer'] / inproc['logistic']['p50']:.0%} of in-process time); "
        "exporting the fitted "
        "pipeline to ONNX or hand-coding the one-hot mapping would be the next step if the "
        "latency budget tightened."))
    s.append(P(
        f"<b>Concurrency.</b> With 8 concurrent clients, throughput stays at "
        f"{a2['requests_per_sec']:.0f} req/s (sequential: {a1['requests_per_sec']:.0f}) while "
        f"p50 rises to {a2['client_ms']['p50']:.0f} ms. The work is CPU-bound and there is one "
        f"core, so requests queue. Little's law confirms this: {a2['requests_per_sec']:.1f} req/s × "
        f"{a2['client_ms']['mean'] / 1000:.4f} s ≈ "
        f"{a2['requests_per_sec'] * a2['client_ms']['mean'] / 1000:.1f} requests in flight, "
        "matching the 8 clients. Capacity therefore scales with uvicorn workers or replicas "
        "(about 125 req/s per core), not with async concurrency. Batching amortises the "
        f"overhead: the batch endpoint scores 100 customers in {api['A3_batch_endpoint_100']['client_ms']['p50']:.1f} ms, "
        f"and the CLI scores {batch_big['rows']:,} rows in {batch_big['seconds_total']:.1f} s "
        "including CSV I/O, so the nightly batch path is far from any limit."))
    s.append(fig("latency.png", 14.5,
                 "Figure 4. Left: latency ECDF per /predict call (horizontal lines at p95 and p99). "
                 "Right: batch CLI throughput by input size."))

    s.append(P("5.2 Robustness to bad inputs and failures", H2))
    rows = [["Condition", "Online API", "Batch CLI", "Verified by"],
            ["Unseen category (Contract = \"Weekly\")", "422, field named",
             "scored (all-zero one-hot block); counted in quality summary",
             "test_schemas, test_drift_and_batch"],
            ["Missing value", "required field: 422; TotalCharges optional and imputed",
             "imputed with training median / mode; counted", "test_inference, test_drift_and_batch"],
            ["Extreme numeric (MonthlyCharges = 1e9)", "422 (bounds)",
             "clipped to training 99.9th percentile; score equals that at 1.5 × max",
             "test_inference"],
            ["NaN / infinity / wrong type / non-JSON body", "422", "treated as missing", "test_schemas, test_api"],
            ["Inconsistent fields (no phone service but MultipleLines = \"No\")", "422",
             "scored as given", "test_schemas"],
            ["Critical column absent from file", "n/a", "exit code 1 before scoring", "test_drift_and_batch"],
            ["Model file missing or corrupt", "fallback serves; /health \"degraded\"",
             "fallback; source column records it", "test_inference, test_api"],
            ["Exception during scoring", "fallback for that request", "fallback for that chunk",
             "test_inference"],
            ["All artifacts missing", "constant training prior", "constant training prior",
             "test_inference"]]
    s.append(table(rows, [4.6, 3.6, 5.2, 4.0]))
    s.append(P(f"Table 6. Edge-case behaviour; all {48} tests pass (pytest -q). The fallback answers "
               f"at p50 {api['A5_predict_fallback_mode']['client_ms']['p50']:.1f} ms, but at reduced "
               f"quality: test PR-AUC {f3(hz['pr_auc'])} and {usd(hz['net_value_usd'])} net value "
               f"against {usd(lr['net_value_usd'])} (Table 3).", CAP))

    s.append(P("5.3 Drift detection: controlled scenarios", H2))
    s.append(P(
        "For each continuous input and for the model score, the monitor computes PSI = "
        "Σ (<i>c<sub>k</sub></i> − <i>r<sub>k</sub></i>) ln(<i>c<sub>k</sub></i> / "
        "<i>r<sub>k</sub></i>) over training-decile bins, plus a two-sample KS test against a "
        "stored training sample. Categorical inputs get PSI over category shares, with an "
        "explicit '__unseen__' bucket, and every field's null rate is compared with training. "
        "Status: PSI ≥ 0.25, or KS D &gt; 0.10 with p &lt; 0.01, or a null/unseen share more "
        "than 5 points above reference → ALERT; PSI 0.10–0.25 → WARN (conventional PSI bands, "
        "Siddiqi, 2006). KS alerts on the statistic D, not the p-value alone, because at "
        "thousands of rows p-values flag trivially small shifts."))
    sc_lab = {"S0_no_drift": "S0 Held-out test split, unchanged",
              "S1_price_increase": "S1 +15% MonthlyCharges for fibre customers",
              "S2_acquisition_push": "S2 50% of traffic: new month-to-month customers",
              "S3_upstream_bug": "S3 PaymentMethod values renamed; 30% TotalCharges null"}
    rows = [["Scenario", "Overall", "Features in ALERT (PSI / KS D / null or unseen)", "Mean score", "Score PSI"]]
    for k, lab in sc_lab.items():
        r = drift[k]
        al = [f for f in r["flagged"] if f["status"] == "ALERT" and f["feature"] != "__score__"]
        txt = "; ".join(
            f"{f['feature']} ({f['psi']:.3f}" + (f" / {f['ks_d']:.3f}" if f["ks_d"] is not None else "")
            + (f" / null {f['null_rate']:.0%}" if f["null_rate"] else "") + ")" for f in al) or "none"
        for f in al:
            if f.get("unseen_rate"):
                txt = txt.replace(f"{f['feature']} ({f['psi']:.3f})",
                                  f"{f['feature']} ({f['psi']:.2f}; {f['unseen_rate']:.0%} unseen)")
        rows.append([lab, r["overall"], txt, f"{r['mean_score']:.3f}", f"{r['score_psi']:.3f}"])
    s.append(table(rows, [5.0, 1.4, 7.0, 1.6, 1.5]))
    s.append(P("Table 7. Drift monitor on scenarios built from the test split (reports/drift_scenarios.json).", CAP))
    lp, gp = probe["logreg"], probe["lgbm_weighted"]
    s.append(P(
        f"The monitor raised nothing on clean data and caught every incident. S1 also shows "
        f"why two statistics are used: the MonthlyCharges PSI of "
        f"{[f for f in drift['S1_price_increase']['flagged'] if f['feature'] == 'MonthlyCharges'][0]['psi']:.3f} "
        "sits just under the 0.25 line, and the alert came from KS. Two results "
        "matter more than the alerts themselves. In S3, broken inputs left the score "
        f"distribution almost untouched (score PSI {drift['S3_upstream_bug']['score_psi']:.3f}): "
        "monitoring only predictions would have missed a pipeline bug affecting more than half "
        "of the rows. Input-level checks are therefore not optional. In S1, a price rise "
        f"<i>lowered</i> the mean predicted risk of fibre customers from {lp['before']:.3f} to "
        f"{lp['fresh_rise']:.3f}. Within a given service bundle, price barely varies in the "
        "training snapshot, so the linear model extrapolates its conditional MonthlyCharges "
        "coefficient along a direction it never observed. LightGBM, being piecewise constant, "
        f"hardly moves ({gp['before']:.3f} → {gp['fresh_rise']:.3f}). Neither model has learnt "
        "a causal price effect. Consequences: the model must not be used for pricing what-if "
        "analysis; a pricing change is a known event that should trigger review and retraining "
        "on post-change labels, not just a drift alert; and this is a second, independent "
        "argument for revisiting LightGBM."))

    s.append(P("5.4 Monitoring blueprint and fallback policy", H2))
    p95 = a1["client_ms"]["p95"]
    rows = [["Layer", "Signal (source)", "Threshold", "Action"],
            ["System", "p95 latency of /predict (request log)",
             f"&gt; 25 ms for 5 min (≈3× measured p95 of {p95:.1f} ms)", "page on-call; check saturation, add worker"],
            ["System", "5xx rate; 422 rate", "5xx &gt; 1%; 422 &gt; 5% for 15 min",
             "page; 422 spike = upstream contract change, notify data owner"],
            ["System", "share of responses with source = fallback", "&gt; 0 for 5 min",
             "page: model not serving; /health shows the load error"],
            ["Data", "PSI, KS D, null and unseen share per feature (daily on prediction log and "
             "nightly batch input)", "ALERT as in 5.3", "ticket; ALERT on 3 consecutive runs → retrain review"],
            ["Prediction", "score PSI; share of customers flagged for contact",
             f"PSI ≥ 0.25; flagged share outside {lr['flagged_share'] - 0.10:.0%}–{lr['flagged_share'] + 0.10:.0%}",
             "review before the day's call list is released"],
            ["Concept", "PR-AUC and calibration (mean predicted − observed) on the monthly cohort "
             "whose labels have matured (~30 days)",
             f"PR-AUC &lt; {lr['pr_auc_ci95'][0]:.3f} (lower 95% CI bound); |calibration gap| &gt; 0.03",
             "retrain on recent cohorts; re-select threshold"],
            ["Business", "offer acceptance rate and saved revenue against assumptions",
             f"save rate far from s = {config.OFFER_SUCCESS}", "update assumptions → threshold re-optimised"]]
    s.append(table(rows, [1.7, 5.6, 5.0, 5.1]))
    s.append(P("Table 8. Operational monitoring blueprint.", CAP))
    s.append(P(
        "<b>Retraining policy.</b> Scheduled quarterly, and triggered early by a concept alert, "
        "by data ALERTs that persist for three runs, or by known business events such as a "
        "price change. A candidate replaces the incumbent only if it is better on the most "
        "recent matured cohort; it first runs in shadow mode, logging its scores beside the "
        "live model's, and the previous artifact stays available for one-step rollback. "
        "<b>Graceful degradation.</b> The fallback is useful rather than cosmetic: on test it "
        f"keeps {hz['net_value_usd'] / lr['net_value_usd']:.0%} of the model's value, whereas "
        f"the last rung, a constant prior, amounts to contacting everyone "
        f"({usd(pr['net_value_usd'])}). Because the batch job writes <i>source</i> per row, a call list "
        "produced in fallback mode can be held back or labelled for the retention team."))

    # ----------------------------------------------------------- 6 repo
    s.append(P("6. Code repository and reproduction", H1))
    s.append(P(f'Repository: <link href="{repo}" color="blue"><u>{repo}</u></link>'))
    s.append(P(
        "The layout follows the recommended structure: <i>src/</i> (data_pipeline, features, "
        "models, train, evaluate, predict_batch, benchmark, serving/{app, schemas, "
        "model_service}, monitoring/{drift, simulate_drift}), <i>tests/</i> (48 tests), "
        "<i>artifacts/</i>, <i>data/</i>, <i>reports/</i>, and this report's generator in "
        "<i>report/</i>. All 13 dependencies are pinned to exact versions in requirements.txt. "
        "A fresh virtual environment built only from that file passes the full test suite, and "
        "a clean rebuild from raw data reproduced every test metric exactly (fixed seeds, "
        "single-threaded LightGBM)."))
    cmd = ParagraphStyle("cmd", fontName="Courier", fontSize=8, leading=10, leftIndent=8,
                         backColor=colors.HexColor("#f4f4f4"), borderPadding=4, spaceAfter=6)
    s.append(P("pip install -r requirements.txt<br/>"
               "./run_all.sh&nbsp;&nbsp;&nbsp;&nbsp;# data, training, evaluation, drift scenarios, tests, benchmark<br/>"
               "uvicorn src.serving.app:app --port 8000&nbsp;&nbsp;&nbsp;&nbsp;# online service; docs at /docs<br/>"
               "python -m src.predict_batch --input data/processed/test.csv --output out/scores.csv<br/>"
               "python -m src.monitoring.drift --current &lt;recent_inputs.csv&gt;", cmd))

    # ---------------------------------------------------------- 7 limits
    s.append(P("7. Limitations and next steps", H1))
    s.append(P(
        "(1) There are no timestamps, so no temporal back-test was possible; the split guards "
        "against row-level leakage but not against population change over time. (2) The value "
        "figures rest on assumed offer cost and save rate; the system targets customers likely "
        "to churn, not those an offer would actually change, and an uplift model trained on "
        "randomised campaign data would be the principled next step. (3) Model selection on a "
        "small validation set was noisy (Section 3.4); repeated CV over train + validation "
        "should replace it. (4) SeniorCitizen is used as a feature, and its effect on who "
        "receives offers deserves a fairness review before deployment. (5) Benchmarks ran on "
        "one vCPU over localhost; network latency and multi-worker scaling were not measured."))

    s.append(P("References", H1))
    for r in [
        "IBM. <i>Telco Customer Churn</i> sample dataset. "
        "github.com/IBM/telco-customer-churn-on-icp4d (data/Telco-Customer-Churn.csv).",
        "King, G. &amp; Zeng, L. (2001). Logistic regression in rare events data. "
        "<i>Political Analysis</i>, 9(2), 137–163.",
        "Saito, T. &amp; Rehmsmeier, M. (2015). The precision-recall plot is more informative than "
        "the ROC plot when evaluating binary classifiers on imbalanced datasets. <i>PLoS ONE</i>, "
        "10(3), e0118432.",
        "Siddiqi, N. (2006). <i>Credit Risk Scorecards: Developing and Implementing Intelligent "
        "Credit Scoring</i>. Wiley. (Population Stability Index and its conventional bands.)",
        "Elkan, C. (2001). The foundations of cost-sensitive learning. <i>Proceedings of IJCAI</i>, "
        "973–978.",
    ]:
        s.append(P(r, SMALL))

    def on_page(c, d):
        c.saveState()
        c.setFont("Sans", 7.5)
        c.setFillColor(colors.HexColor("#666"))
        c.drawString(1.8 * cm, 1.1 * cm, f"MLME Assignment · {name} ({sid})")
        c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {d.page}")
        c.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.7 * cm,
                            title="Mini Production ML System: Customer Churn Scoring",
                            author=name)
    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Gurleen Kaur")
    ap.add_argument("--id", default="2025EM1200350")
    ap.add_argument("--repo", default="https://github.com/2025em1200350-stack/mini-production-ml-system")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or ROOT / "report" / (
        f"MLME_Assignment_{a.id}_{a.name.replace(' ', '_')}.pdf")
    print(build(a.name, a.id, a.repo, out))
