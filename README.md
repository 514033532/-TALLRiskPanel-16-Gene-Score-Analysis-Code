# TALLRiskPanel — 16-Gene Score Analysis Code

Analysis code, model parameters, and figure-generation scripts for:

**"A 16-Gene Score from Single-Cell Stem-like/Immature States: Internal Discrimination and Cross-Platform Construct Evaluation in Public Datasets"**

All analyses use public data only (TARGET / GEO / SCPCP). Environment: Python 3.13, Scanpy 1.12.4, scikit-learn 1.9.1, SciPy 1.18.1 (versions as stated in the manuscript Methods).

## Data access (download before running)

| Dataset | Access |
|---|---|
| TARGET-ALL-P2 (FPKM-UQ + clinical) | GDC Data Portal / dbGaP phs000218 |
| GSE26713 | GEO (series matrix + RAW tar) |
| GSE161895 / GSE161896 | GEO (htseq-count files / matrices) |
| GSE248287 | GEO |
| GSE227122 | GEO |
| GSE132509 | GEO |
| SCPCP000003 | Single-Cell Pediatric Cancer Atlas (Alex's Lemonade Stand Foundation) |
| GSE272023 | GEO (series matrix + supplementary VST matrix) |

## Pipeline (script order)

### 01_discovery — single-cell state discovery (GSE161895)
1. `01_build_matrix.py` — build Smart-seq2 count matrix from htseq-count files
2. `02_qc_annotate.py` — QC (≥800/≤10000 genes, ≥50000 counts), log2(CPM+1), signature-based malignant annotation
3. `03_states_deg.py` — stem/mature program scoring, top/bottom 35% states, Wilcoxon DEG, avoidance filtering
4. `04_fig_sc.py` — Figure 1 (state scatter / program bars / patient composition) and Figure 2a (16-gene log2FC lollipop)

### 02_model — panel selection and training (TARGET-ALL-P2)
5. `01_select_panel.py` — 20 candidates → 16 direction-consistent genes (`panel_genes.json`)
6. `02_train_model.py` — HGB + nearest-centroid linear engine, thresholds, locked parameters (`tall_model_params.json`)
7. `05_batch_sim.py` — cohort-drift simulation (10 repeats × shift strengths 0.5–3.0)
8. `06b_gse26713_final.py` — GSE26713 scoring (stored scores; r9 below is the canonical version used in the manuscript)

### 03_cross_platform — public single-cell scoring
9. `gse161896/01_score_etp.py` — ETP vs non-ETP PDX (Figure 3b, left)
10. `scpcp/01_export_rds.R`, `02_export_sce.R`, `03_score_panel.py` — SCPCP000003 sample-level ETP comparison (Figure 3b, right)
11. `gse248287/02_validate_panel.py`, `03_fig_validation.py` — malignant vs normal-donor T cells; Dx→Remission pairs
12. `gse132509/01_score_normal.py` — healthy pediatric marrow T/NK controls (Figure 3c)
13. `gse227122/01_score_panel.py` — Dx→EOI paired dynamics (Figure 3d)

### 04_reanalysis — locked-model reanalysis (manuscript numbers)
14. `reanalysis_locked_model.py` — locked TARGET-parameter scoring pipeline
15. `r4_annotation_sensitivity.py` — NK-signature annotation robustness (Supplementary Table S4)
16. `r6_nested_cv.py` — nested cross-validation with in-fold direction filtering (AUC 0.754/0.762)
17. `r7_event_analysis.py` — event analysis, Harrell C-index (0.52, bootstrap 1000)
18. `r9_gse26713_gene_table.py` — canonical GSE26713 per-gene direction table (Supplementary Table S2)
19. `r10_head_to_head.py` / `r11_irf5_head_to_head.py` — BMP17 / IRF5 head-to-head (Supplementary Table S3)
20. `gse272023_cimp_score.py` + `gse272023_cimp_labels.json` — GSE272023 CIMP construct check (labels from GEO series matrix)
21. `export_for_figures.py` — exports nested OOF scores for Figure 2b

### 05_figures
22. `make_revised_figures.py` — composite Figure 3 (cross-platform 4-panel)
23. `generate_supplementary.py` — Supplementary Fig S1 (NK sensitivity) + Supplementary Table S4

### 06_audit
24. `audit_verify.py` — reproduces every manuscript number from source files (74 assertions; all pass)

## Locked model parameters

`02_model/tall_model_params.json` — 16 gene weights, intercept, thresholds, TARGET reference means/SDs (identical to Supplementary Table S1/S1b).

## Reproduction notes

- The TARGET linear-score correlation (r=0.479, P=1.2e-16) is reproduced by scoring `target_tall_fpkm_uq.csv` with the locked parameters (see `06_audit/audit_verify.py` section B).
- GSE272023 scoring uses cohort-internal z-standardization with the locked panel weights and omits the intercept (a constant shift under re-standardization); see script comments.
- ETP vs non-ETP comparisons are one-sided (prespecified direction); all other tests are two-sided (Methods 2.4).
