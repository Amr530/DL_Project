# Qwen2.5-0.5B: LoRA Fine-Tuning for Emotion Classification

## Results, evaluation and discussion

### 1. Experimental setup

This study applies the three-factor design proposed by Lyu et al. (2025) to a six-class English emotion classification task using the decoder-only model `Qwen/Qwen2.5-0.5B`. The eight strategies vary projection space (label-space or vocabulary-space), input paradigm (direct or instructional), and gold-label context during training (excluded or included). This is an adaptation of the reference methodology to a different dataset, not a numerical replication of the original benchmarks.

| Setting | Value |
|---|---|
| Training / validation / test samples | 15,923 / 2,000 / 2,000 |
| Labels | sadness, joy, love, anger, fear, surprise |
| Random seed | 42 |
| Maximum sequence length | 128 tokens |
| Epochs / training batch size / evaluation batch size | 10 / 8 / 16 |
| LoRA rank / alpha / dropout | 8 / 32 / 0.1 |
| LoRA target modules | `q_proj`, `v_proj` |
| Optimizer / learning rate / weight decay | AdamW / 1e-4 / 0.01 |
| Learning-rate schedule | Linear decay, zero warmup |
| Selection criterion | Highest validation macro-F1, including mid-epoch checkpoints |
| Evaluation | Test split without the example-specific gold label in input IDs |
| Software | Transformers 4.46.2, PEFT 0.13.2, Accelerate 1.1.1, Datasets 3.1.0 |

The eight runs use the same fixed hyperparameters and seed. The training pipeline records 1,991 batches per epoch, 10 completed epochs and 20 intermediate checkpoint metric records per configuration. Label-space classification uses `AutoModelForSequenceClassification` and trains its task-specific classification head along with LoRA parameters; vocabulary-space classification uses `AutoModelForCausalLM`, scores the six candidate label tokens and takes their argmax for prediction. The native vocabulary-wide causal cross-entropy is used for training and evaluation loss in the latter case, rather than the six-class restricted softmax formalized by Equations 7 and 13 in the paper. Loss values must therefore be interpreted within each projection type.

### 2. Final test results

The table reports the validation-selected adapters evaluated on all 2,000 test examples. Scores are in percent; loss is unscaled. The selected batch is recovered from the maximum saved checkpoint macro-F1. All eight saved maxima agree with the best-model metadata.

| Exp. | Strategy | Best epoch / batch | Best val. macro-F1 | Test accuracy | Test macro-F1 | Test micro-F1 | Test loss |
|---|---|---:|---:|---:|---:|---:|---:|
| 01 | Lab / Dir / Excl | 5 / 1991 | 91.71 | 92.90 | 88.30 | 92.90 | 0.335489 |
| 02 | Lab / Dir / Incl | 4 / 996 | 10.39 | 16.15 | 9.70 | 16.15 | 7.201906 |
| 03 | Lab / Inst / Excl | 9 / 996 | 92.38 | 92.75 | 88.18 | 92.75 | 0.424930 |
| 04 | Lab / Inst / Incl | 8 / 996 | 6.18 | 8.75 | 4.56 | 8.75 | 8.610625 |
| 05 | Voc / Dir / Excl | 5 / 1991 | 92.34 | 93.00 | 88.62 | 93.00 | 0.243876 |
| 06 | Voc / Dir / Incl | 5 / 1991 | 92.34 | 93.00 | 88.62 | 93.00 | 0.243876 |
| 07 | Voc / Inst / Excl | 5 / 996 | 91.75 | 93.00 | 88.20 | 93.00 | 0.245740 |
| 08 | Voc / Inst / Incl | 5 / 996 | 91.75 | 93.00 | 88.20 | 93.00 | 0.245740 |

![Test accuracy and macro-F1](qwen_analysis/figures/01_test_accuracy_macro_f1.png)

Figure 1. Final test scores. Macro-F1 gives equal weight to each emotion class; in single-label multiclass classification, micro-F1 equals accuracy. All metrics were recomputed from the saved confusion matrices and checked against the reported values.

### 3. Effects of the three design choices

**Projection space.** Under label exclusion, the mean test macro-F1 across the two input paradigms was 88.24% for label space and 88.41% for vocabulary space, a difference of approximately 0.17 percentage points. For the direct-input comparison, experiments 01 and 05 differed by only 0.33 points using unrounded scores. These are descriptive similarities, consistent with the reference paper's findings, but do not establish statistical equivalence from a single seed.

**Task instructions.** Adding the instructional prefix changed macro-F1 from 88.30% to 88.18% in label-space exclusion and from 88.62% to 88.20% in vocabulary-space exclusion. Instructional prompting did not improve the test scores in these comparisons. The label-included classification-head experiments were both poor; their difference should not be interpreted as a general effect of instructions.

**Label context.** With label-space projection, including the gold label during training reduced mean macro-F1 from 88.24% to 7.13%, a decrease of about 81.11 percentage points. By contrast, the two vocabulary-space pairs produced identical scores: 88.62% for both direct runs and 88.20% for both instructional runs.

![Effect of label inclusion](qwen_analysis/figures/08_label_inclusion_effect.png)

Figure 2. Descriptive means over the direct and instructional configurations; these are not averages across random seeds.

### 4. Mechanistic interpretation and exact pairwise agreement

In experiments 02 and 04, the example-specific gold label is appended to the training text. The decoder sequence-classification head pools the final non-padding token, making the appended answer directly available to the classifier. At validation and test time that answer is removed. The resulting input mismatch encourages positional shortcut learning: the training loss falls to almost zero without corresponding generalization.

In experiments 05–08, `src/data/decoder_dataset.py` uses a common prompt, followed by either the neutral prediction-slot token or, for inclusion during training, the single-token gold label. In both conditions the target tensor contains the gold token ID at the final slot and `-100` at preceding positions. The causal LM shifts targets by one position. `src/models/decoder.py` likewise selects class logits from `target_positions - 1`. Consequently, the supervised prediction is computed before the final slot and cannot attend to its contents. The two conditions present the same effective causal context and target. With the same random seed, equal training traces are therefore plausible in this implementation.

The uploaded review archive confirms that each pair (05/06 and 07/08) has identical epoch histories, all 20 saved checkpoint metrics, best-validation metrics, and full test metrics including confusion matrices. Their recorded adapter file sizes and CRC32 values also match within each pair. The actual weight tensors are excluded from the archive, so byte-level identity and inference were not independently verified. The included `scripts/verify_local_adapters.py` can compare SHA-256 hashes of the original ZIP's weight files without extracting them.

This behavior is consistent with the mechanism described in Section 4.6 and Figure 11 of the reference paper. It does not demonstrate improved semantic reasoning or in-context learning due to label inclusion. It also does not imply that all decoder label-inclusion settings are safe: the reference paper's perturbation cases demonstrate sensitivity to the position of the label and supervision alignment. The current work does not reproduce those additional perturbation experiments.

### 5. Convergence and generalization

![Validation macro-F1](qwen_analysis/figures/02_validation_macro_f1.png)

![Checkpoint-level validation macro-F1](qwen_analysis/figures/03_checkpoint_macro_f1.png)

Figures 3–4. End-of-epoch and intermediate-checkpoint validation results. Mid-epoch selection matters: experiments 02, 03, 04, 07 and 08 selected a checkpoint at batch 996 rather than the end of an epoch.

![Training loss](qwen_analysis/figures/04_training_loss.png)

![Validation loss](qwen_analysis/figures/05_validation_loss.png)

Figures 5–6. Training and validation loss trajectories, separated by loss normalization. The excluded label-space runs and vocabulary-space runs show decreasing training loss but a rise in validation loss after their early minimum, consistent with overfitting. For example, experiment 01's training loss decreased from 0.685921 to 0.003085, while its validation loss reached a minimum of 0.202300 at epoch 3 and increased to 0.350417 by epoch 10. Selecting the best validation macro-F1 checkpoint avoids automatically adopting the final training weights. In experiments 02 and 04, the nearly zero training loss accompanied by very high validation and test losses is more specifically consistent with exploitation of the provided answer, not successful learning of the desired task.

### 6. Error analysis and class imbalance

| Emotion | Train support | Validation support | Test support | Exp. 05 test F1 (%) |
|---|---:|---:|---:|---:|
| sadness | 4,661 | 550 | 581 | 96.74 |
| joy | 5,340 | 704 | 695 | 94.72 |
| love | 1,283 | 178 | 159 | 83.19 |
| anger | 2,152 | 275 | 275 | 93.21 |
| fear | 1,923 | 212 | 224 | 90.71 |
| surprise | 564 | 81 | 66 | 73.17 |

The majority class (joy) accounts for 34.75% of the test set; an always-joy predictor would achieve 34.75% accuracy and roughly 8.60% macro-F1 across six classes. The strongest vocabulary-space runs achieve 1,860 correct classifications (93.00%). In experiment 05, 39 true joy examples were predicted as love, 17 true love examples as joy and 16 true surprise examples as fear. Surprise has the lowest F1 among the six classes in that configuration, and its small support is one plausible contributor. The analysis does not establish class imbalance as the sole cause of those errors.

![Per-class F1](qwen_analysis/figures/07_per_class_f1.png)

![All test confusion matrices](qwen_analysis/figures/06_confusion_matrices_all.png)

Figures 7–8. Per-class F1 and all eight test confusion matrices. Rows are true classes and columns are predicted classes; cell color represents the fraction of the true class, with the raw count and row percentage annotated. Experiments 02 and 04 exhibit prediction collapse: experiment 02 predicts love 1,153 times and never predicts joy; experiment 04 predicts love for 1,802 of 2,000 test examples (90.10%). These observations support the shortcut-learning interpretation, without proving it in isolation.

### 7. Comparison with the reference paper

The reference paper's Table 4 (p. 16) reports Qwen macro-F1 on AG's News of 94.8, 18.4, 94.6, 10.8, 94.3, 94.2, 94.3 and 94.1% in strategies 01–08, respectively. Our emotion-classification results follow the same qualitative pattern: strong label-excluded runs, degraded label-included sequence classifiers, and robust causal vocabulary-space runs. Absolute score comparisons are inappropriate because the datasets and training protocols differ.

The reference paper also compares BERT and other architectures. The present report covers the Qwen component only; it does not present new encoder-model results or claim that these runs alone establish an encoder–decoder contrast.

### 8. Limitations and reproducibility

- The reference paper uses multiple datasets, a hyperparameter grid and five random seeds. Our eight runs use one dataset and seed 42, with fixed hyperparameters. No variance estimate, paired t-test, or claim of statistical equivalence is justified.
- Dataset audit: the supplied processed CSVs contain no exact whitespace-normalized overlap between training and either evaluation split. However, three texts are shared by validation and test, and all three have inconsistent labels across those splits. Validation also contains two duplicate texts, both with conflicting labels. These are genuine evaluation-quality limitations. The reported scores preserve the original split and should not be described as a fully independent clean test evaluation. For a stronger final study, resolve conflicts, create disjoint splits, freeze the dataset, and repeat training and validation selection consistently across all configurations. A separate sensitivity evaluation on a deduplicated test subset may be useful, but does not fix validation selection retroactively. Do not silently change the current scores.
- Experiments 01–02 were run on Colab and 03–08 on Kaggle, with different observed PyTorch versions (2.14.1+cu130 and 2.11.0+cu130 in the user-provided logs). The saved metadata does not include complete environment versions, GPU timings, memory measurements, model revision hashes, or exact RNG state. Do not claim performance equivalence across hardware or reproducible timing/VRAM results.
- The logs contain a learning-rate scheduler warning. The code steps the scheduler even when mixed-precision GradScaler may skip an optimizer update. This can advance the learning-rate schedule before a successful update; it was not independently quantified. Future runs should gate scheduler stepping on successful optimizer updates, record skipped steps, and apply that change consistently to all configurations. The existing training code and results are preserved here.
- Vocabulary-space training uses native full-vocabulary cross-entropy, not restricted six-label cross-entropy. Comparisons of absolute loss magnitudes across projection spaces are not meaningful.
- The review archive contains adapter inventory entries and configurations, not actual weights or saved tokenizers. It supports an offline audit and plotting, but not fresh model inference. The intermediate weights and last adapters were not retained in the local backup policy, although intermediate metric JSONs remain. No optimizer/scheduler resume state is available.

### 9. Conclusion

All eight Qwen LoRA configurations completed ten epochs and have saved final test evaluation files. The results illustrate that exposing the gold label is harmful when it is directly available to the classification head but can have no effective impact on the supervised causal vocabulary prediction when the label is placed after the prediction position. Vocabulary-space direct input (experiments 05/06) yielded the highest observed macro-F1, but label-space direct exclusion (experiment 01) remained close and avoids the vocabulary-wide output cost. For deployment, label exclusion is the safer default; this is a design recommendation rather than a demonstrated memory or speed advantage in the current runs.

### Reference

Lyu, J., Xue, J., Meng, W., Han, W., Chen, J., & Liu, Z. (2025). *Systematic Design Choices for Fine-Tuning Text-Classification Models: Projection Space, Task Instructions, and Label Encoding*. Preprint submitted to Applied Soft Computing, November 14, 2025. Supplied manuscript: ASOC-D-25-07347, especially Sections 3.2–3.3, 4.1.3, 4.2.1, 4.6, Table 4 and Figure 11.

**Source of local results:** `results/qwen/exp*/seed_42/` in the uploaded `DL_Project-review.zip`. The derived tables and plots can be regenerated using `python scripts/plot_results.py`.
