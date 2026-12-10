# OrigoAb-ddG manuscript results

These tables give the aggregate results for OrigoAb-ddG and its ablations at the precision reported in the revised manuscript. Binding ΔΔG is the mutant minus wild-type binding free energy. Negative values indicate stronger binding.

| Manuscript exhibit | Population |
| --- | --- |
| [Table 1. Ordinary five-fold evaluation](table1_ordinary_ab645_s1131.csv) | 645 AB645 records and 1,130 model-valid S1131 records |
| [Table 2. Ordinary five-fold evaluation](table2_ordinary_ab1101.csv) | All 1,100 AB1101 records |
| [Table 3. Shared single substitutions](table3_shared_645.csv) | The same 645 AB1101 single substitutions under all three partitions |
| [Table 4. Ablations](table4_ablations.csv) | Full model and 12 ablations on each of the three datasets |
| [Table 5. Low-homology evaluation](table5_lh30.csv) | Five folds per dataset under the 30% sequence-identity restriction |
| [Table 6. Within-complex top-decile precision](table6_top_decile.csv) | 27 AB1101 complexes with at least ten test candidates each after restricting to candidates shared by the compared methods |
| [Generalization to held-out complexes](ab1101_complex_holdout.csv) | All 1,100 AB1101 records across 32 parent complexes |
| [Figure 2. Mutation-depth evaluation](figure2_mutation_depth.csv) | The same 455 annotated multiple-substitution records for both tests |
| [Figure 3. Structural cases](../../data/cases/case_predictions.csv) | Three held-out combinations from complexes represented during single-substitution training |
| [Figures 4 and 5. Interpretability](interpretation_summary.csv) | Within-site ranking, WT contact stratification and antigen masking |

The five-fold benchmark metrics pool held-out predictions within each seed and average the three seed-specific values. RMSE and MAE are in kcal mol⁻¹. Table 6 gives each eligible complex equal weight and includes ties at the cutoff. Figures 4 and 5 use complex-level resampling for the reported confidence intervals.
