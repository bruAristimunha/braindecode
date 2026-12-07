# Emotiv EEG-X in Braindecode

This directory accompanies the Braindecode reproduction of Emotiv EEG-X.
The two [STEW](release/stew-checkpoint-replay.csv) and
[Crowdsourced](release/crowd-original-fit.csv) prediction tables can be scored
with the short [NumPy and scikit-learn example](#reproduce-locally).
The raw-data commands below write their outputs to a separate working directory.
Running `crowd_mechanisms.py` there also reconstructs the OSF recording filenames
needed by the native Crowdsourced replay. The published marker summaries use the
public integer subject IDs.

## Why the reproduction scores changed

**STEW.** The archived EEG-X checkpoint reproduced **80.3217%** from raw EEG. It classified 4,294 of 5,346 windows correctly. The original evaluator, Braindecode's `EEGClassifier` running the historical module, and NeuralBench's Lightning test loop agreed on every decision. The public MONSTER filter scored **61.09%** and the earlier 0.5–45 Hz FIR scored **69.25%** on these same nine participants. [Per-window replay](release/stew-checkpoint-replay.csv) · [Original evaluator](release/stew-checkpoint-replay.json) · [Framework comparison](release/stew-seed42-neuralbench.json) · [Paired filters](release/stew-archive-search.json)

One model detail matters when loading these weights across Emotiv's revisions. Using the November model with its own electrode table gave **64.57%**. Restoring the checkpoint's October table recovered **80.3217%** on the same inputs. Fresh fine-tuning from the available pretraining snapshot reached **79.72%** when the training windows followed the authors' preparation shuffle. [Cross-revision model check](release/stew-pretraining-source-november.json) · [Ten-epoch refit](release/stew-seed42-finetune-writer.json)

Emotiv's October transfer code scored **87.01% balanced accuracy** on the public EEG2Rep Crowdsourced split on a Linux x86-64 CPU. Table 3 reports **86.89%**. The script's ordinary accuracy was 87.00% and its AUROC was 94.92%, against the paper's 93.51% AUROC. I ran the original encoder, data loaders and classifier with PyTorch 1.9.1 and scikit-learn 1.5.2, redirecting CUDA device transfers to CPU. The exported encoder with the historical scikit-learn settings gave 86.90% balanced accuracy. Each number above comes from a single fit. The authors' seed-level predictions and run-linked weights would allow a comparison with their reported means. [Paper v2, Table 3](https://arxiv.org/pdf/2511.08861v2#page=9) · [Original-code CPU run](release/crowd-upstream-cpu.json) · [Exported features with scikit-learn 1.5.2](release/crowd-legacy-readout.json) · [Original experiment](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/LinearProb.py)

On Crowdsourced, the same readout trained on eight participants scored **86.58%** on the reference pair and **55.99%** on the bundled triple. Changing preprocessing moved both scores, and each raw-data control retained a large difference between these groups. [Fixed classifier on the public EEG2Rep arrays](release/crowd-matched.json) · [Emotiv's raw data pipeline](release/crowd-source-filter.json) · [Test-only spatial reference control](release/crowd-rate-pure-crossed.json)

### Replaying the archived STEW checkpoint

The October 2026 reader loads the original whitespace-delimited STEW files and takes the low/high workload condition from the filename. I used the November 2025 `emotiv_clean` function on each continuous 14-channel recording in µV. It limits each channel's sample-to-sample change to ±30 µV, applies the published causal high-pass, then subtracts the mean of the middle eight electrode values at each sample. Its optional 1–40 Hz bandpass is commented out. I used the upstream window function with length 256 and stride 64 at 128 Hz. Each person contributes 297 windows per condition. ICA-cleaned signals serve as pretraining targets in the historical loader. The classifier consumes the filtered inputs. [Raw reader](https://github.com/Emotiv/EEG-X/blob/be72d069/datasets/data_preparation/STEW.py) · [Filter implementation](https://github.com/Emotiv/EEG-X/blob/7d00629/datasets/data_preparation/filtering.py) · [Windowing and split](https://github.com/Emotiv/EEG-X/blob/7d00629/datasets/data_preparation/STEW.py) · [Archive loader](https://github.com/Emotiv/EEG-X/blob/be72d069/datasets/data_loader.py)

I compared 15 preparations against the logged confusion matrix, loss, AUROC and trapezoidal AUPRC, allowing an absolute metric difference of 0.00002. Of all 1,677,106,640 possible nine-person groups per preparation, exactly one combination matched all four checks. It used Emotiv's published filter and subjects **5, 13, 20, 25, 27, 28, 38, 41 and 44**. A NumPy `RandomState(42)` shuffle of the sorted IDs gives the same nine. The November writer hardcodes 1234 and yields a different group and 85.97%. The model config also uses 1234 for training. These seeds govern separate operations. The test membership was inferred using the archived metrics, so this is a reconstruction of a past evaluation. [Exhaustive comparison](release/stew-archive-search.json) · [Rebuilt input digest and split](release/stew-seed42.json) · [Training config](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/STEW/EEG-X/configuration.json)

| Preparation on the recovered nine | Balanced accuracy | Decisions changed from Emotiv |
|---|---:|---:|
| Public EEG2Rep / MONSTER signals | 61.09% | 1,558 |
| Native 0.5–45 Hz FIR | 69.25% | 1,316 |
| Same FIR with Emotiv's spatial reference | 78.73% | 595 |
| Emotiv filter with spatial reference omitted | 68.39% | 1,206 |
| Emotiv filter with high-pass omitted | 50.21% | 3,148 |
| Emotiv filter with extra 1–40 Hz bandpass | 70.73% | 1,055 |
| Emotiv filter as published | **80.32%** | **0** |

Tightening the slew limit from 30 to 15 µV per sample gave 80.62%, but changed 176 decisions and missed the archived class counts. On the 29 people outside both the November and MONSTER test cohorts, the published filter scored highest of eight prespecified adjustable candidates. That comparison chose the filter before the historical cohort was inferred. Three of those 29 people (13, 25 and 38) also belong to the subsequently recovered cohort. On the 26 people outside all three test cohorts, the 30 and 60 µV limits scored 91.23% and 91.25%, respectively. Both beat the best FIR candidate at 74.78%. The recovered nine all improved over the public signals and the FIR with the published 30 µV limit. [All filter settings, cohorts and matrices](release/stew-source-filters.json) · [Results on the recovered subjects](release/stew-archive-search.json)

The original February-run log gives **[[1901, 772], [280, 2393]]** for true low/high workload by predicted low/high workload. Running Emotiv's October evaluator on the rebuilt inputs recovered all four counts, accuracy, precision and positive-class AUROC. Loss differed by 6.9 × 10⁻⁸ and AUPRC by 4.6 × 10⁻⁹. The earlier EEG-X checkpoint, whose scores played no part in finding the participants, also reproduced its own matrix and **79.44%**. EEG2Rep reproduced its class counts and **76.71%**. Its loss differed by 0.00017. The MAEEG and Biot controls gave different class counts from their logs. [Outputs from all five checkpoints](release/stew-checkpoint-replay.json) · [Archived EEG-X log](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/STEW/EEG-X/EEG-X%20(STEW).txt)

The historical checkpoint takes signals in the original EPOC order and retains the positional table in the authors' CSV row order. Reordering just the positional rows by physical electrode name reduced accuracy from 80.32% to 59.26% on the recovered subjects and changed 1,822 decisions. On the November seed-1234 cohort it reduced accuracy from 85.97% to 54.25%. Reordering both the input and positional rows together preserved the checked logits. On the recovered cohort, Braindecode using the original row order differed from upstream by at most 0.00000173 in class probability. NeuralBench agreed at batch sizes 47 and 256. This comparison uses the 16-wide historical encoder. The separate 64-wide architecture in v2 has a different tokenizer and weights. [Recovered cohort position control](release/stew-checkpoint-replay.json) · [November cohort position control](release/stew-original-evaluator.json) · [Layer and runtime comparisons](release/stew-seed42-neuralbench.json) · [Paper v2](https://arxiv.org/pdf/2511.08861v2)

I also ran Emotiv's other archived STEW classifier, `STEW_64`, on those same 5,346 windows. It scored **74.41%**, with 1,024 decisions differing from the 16-wide checkpoint. Both archives have four encoder layers and 128-sample spectral patches. The wider checkpoint comes from a separate training run, so the score difference measures the two fitted classifiers together with their training histories. The v2 paper specifies eight layers and 32-sample patches. The per-window file includes both archived classifiers' decisions and the 16-wide model's original float32 positive-class probabilities, which preserve ties when recomputing its precision–recall curve. [Replayed weights and matrices](release/stew-checkpoint-replay.json) · [Per-window results](release/stew-checkpoint-replay.csv) · [Wide checkpoint config](https://github.com/Emotiv/EEG-X/blob/be72d069/Checkpoints/STEW_64/configuration.json) · [v2 architecture](https://arxiv.org/pdf/2511.08861v2#page=21)

An independent run with Emotiv's November 2025 model identified the missing model input. I selected its FFT tokenizer and zero Transformer layers in the reconstruction decoder, then mapped the checkpoint's three numbered attention projections to query, key and value by name. All **194 state entries** loaded strictly. With that revision's own EPOC positional table, the fine-tuned checkpoint gave **64.57%**. Replacing only the table with the October table recovered **80.3217%**, the archived matrix and every October decision. The maximum absolute logit difference was **2.09 × 10⁻⁶**. The tables are ordinary tensor attributes reconstructed from CSV at initialization, so strict checkpoint loading cannot verify them. This is the model-side requirement for using these weights in Braindecode. [Two-revision experiment](release/stew-pretraining-source-november.json) · [November attention](https://github.com/Emotiv/EEG-X/blob/7d00629/Models/Attention.py#L248) · [November positions](https://github.com/Emotiv/EEG-X/blob/7d00629/Models/position_embedding.py#L73) · [October positions](https://github.com/Emotiv/EEG-X/blob/be72d069/Models/position_embedding.py#L72)

#### Replaying fine-tuning

I first ran the released ten-epoch supervised loop twice per split from the epoch-192 STEW pretraining checkpoint. Each pair used the same windows, random seed, batch order and validation-loss selection. One optimizer followed Emotiv's parameter groups. The other also updated the classifier weight and bias. The stock head's two tensors remained bit-identical to their initial values. The alternative updated both. The archived best classifier had been selected at epoch 4. [Training harness](stew_finetune_cpu.py) · [Archived optimizer setup](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/EEGX_Pretraining.py#L48)

| Test group | Frozen encoder plus scikit-learn probe | Fine-tune with published optimizer groups | Fine-tune with head added | Selected epoch, both refits |
|---|---:|---:|---:|---:|
| Recovered nine, subject shuffle 42 | 78.28% | 78.92% | 78.71% | 2 |
| November default nine, subject shuffle 1234 | 74.56% | 75.91% | 75.16% | 3 |

On the recovered subjects, the pretraining probe's confusion matrix was **[[1760, 913], [248, 2425]]**, versus **[[1762, 911], [248, 2425]]** in the archive. That probe used the 35 training participants implied by continuing the seed-42 shuffle and reserving the next four for validation. Fine-tuning with the published parameter groups finished **1.40 points** below the archived checkpoint. Including the head reduced accuracy by 0.21 points on this run. The split-1234 refits are a sensitivity check because seven of their nine test participants fall outside the recovered historical test set. [Recovered split, published groups](release/stew-seed42-finetune.json) · [Recovered split, head updated](release/stew-seed42-finetune-head.json) · [Default split, published groups](release/stew-finetune-original.json) · [Default split, head updated](release/stew-finetune-head.json)

The historical STEW writer first shuffles the complete window catalog with NumPy seed 1234 and then partitions it by subject. Applying that shuffle to the training rows raised the validation-selected refit from **78.92% to 79.72%**, leaving **0.60 points** to the archive. The subject and condition sort before the shuffle, PyTorch shuffle seed, dropout seed, filters and train/validation/test memberships stayed fixed. The two runs selected epoch 2 and produced the same frozen-probe confusion matrix. I verified the reconstructed index permutation against the original writer on all 28,512 window IDs. The file enumeration and random-generator state used in February remain unknown. [Writer order and test predictions aggregated by class](release/stew-seed42-finetune-writer.json) · [Original writer](https://github.com/Emotiv/EEG-X/blob/7d00629/datasets/data_preparation/STEW.py#L104)

Emotiv's trainer clears gradients through the optimizer and then clips gradients on the entire model to a norm of 4. The optimizer excludes two LayerNorm modules (`Norm` and `Norm2`) and the classifier head. I traced all 82 batches of the first supervised epoch. Gradients retained on those six weight and bias tensors pushed 40 batches above the clipping threshold. The current batch's gradients alone stayed below 4 on all 82 along that trajectory. Clearing gradients on the entire model while retaining the published optimizer groups gave **78.81%** after validation selection, against **78.92%** with upstream gradient handling on the same training rows. That change affected the updates and moved accuracy by only 0.11 points in this paired run. [Per-batch gradient norms](release/stew-clipping.json) · [Whole-model gradient clearing](release/stew-seed42-finetune-zero-model.json) · [Original training loop](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/Supervise.py#L67)

There is a concrete limit on reconstructing the training trajectory. The published pretraining snapshot contains weights and RAdam moments at epoch 192, step **17,472**. The original pipeline runs 200 pretraining epochs, then reloads its best weights with `resume=False`, which keeps the in-memory optimizer at its final pretraining step. The archived epoch-4 fine-tuned optimizer contains states at **18,200** and **18,528**, exactly 4 × 82 supervised batches apart. The paired fits restored the available step-17,472 moments. The final pretraining moments for the parameters updated during fine-tuning, the historical batch ordering and the RNG position at the transition remain unverified. This affects fresh training. Scoring the released fine-tuned weights requires none of those states. [Checkpoint inspection](release/stew-checkpoint-replay.json) · [Model reload](https://github.com/Emotiv/EEG-X/blob/be72d069/Models/utils.py#L132) · [Training sequence](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/EEGX_Pretraining.py#L58)

I also checked which released pretraining loop could produce the February log. The archived file contains 40 rows with the epoch, probe accuracy and four loss terms. The November 2025 code computes alignment, variance, covariance and reconstruction losses and writes those six columns. The October 2026 code optimizes a dictionary reconstruction loss and still tries to log the earlier four variable names. None of the four is assigned in its training loop. In the Torch 1.9.1/Python 3.9 environment the October dictionary module initially failed to import on its `int | None` annotation. After postponing that annotation, the pretrainer raised `KeyError('k')` with the archived STEW configuration. The observed inference agreement therefore validates the October evaluator, while the older source gives a closer reference for the training objective. [Archived training log](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/STEW/EEG-X/linear_result.txt) · [November objective](https://github.com/Emotiv/EEG-X/blob/7d00629/experiments/EEGX_Pretraining.py#L185) · [October objective](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/EEGX_Pretraining.py#L150) · [Archived configuration](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/STEW/EEG-X/configuration.json)

I exercised that older objective on eight nonoverlapping windows from training participant 1, starting at step 17,472. The original preparation produced identical ICA targets on two runs using the public cap file, MNE 1.13.2 and mne-icalabel 0.10.0. The historical configuration's requirements list MNE 1.5.1 and a different ICLabel revision. In the November trainer, one update produced all four finite loss terms, advanced RAdam by one step and wrote a six-column log entry. Its weights-only reload followed by `optimizer.zero_grad()` preserved nonzero gradients on the mask token and normalization parameters outside its optimizer. Those buffers are also absent from a state-dict checkpoint. This demonstrates another difference between continuing in memory and restarting from the saved weights. The one-batch run used the November model's own positional table and served only to inspect the training path. [Per-term losses and surviving gradients](release/stew-pretraining-source-november.json) · [Runnable check](stew_pretraining_step.py) · [ICA preparation](https://github.com/Emotiv/EEG-X/blob/7d00629/datasets/data_preparation/mne_ICA.py#L39) · [Archived environment](https://github.com/Emotiv/EEG-X/blob/be72d069/requirements.txt#L160)

### Crowdsourced participants and preprocessing

On the public EEG2Rep split, I kept the scikit-learn scaler and logistic coefficients from Emotiv's own fitted probe and passed them to NeuralBench with the exported encoder. All **1,893 decisions** agreed with upstream. The largest difference in positive-class probability was 0.00000403. Replacing only the TUAB checkpoint in Emotiv's transfer script gave the results below. The two pretraining checkpoints classified exactly 1,647 windows correctly each. Their class recalls and AUROCs differ. The authors' run-to-checkpoint mapping for Table 3 remains unavailable. [Original decisions and per-window probabilities](release/crowd-original-fit.csv) · [NeuralBench output](release/crowd-neuralbench-original-readout.json) · [Original transfer entry point](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/LinearProb.py)

| TUAB weights, same 1,893 test windows | Balanced accuracy | AUROC | Correct closed / 947 | Correct open / 946 |
|---|---:|---:|---:|---:|
| `TUAB_Axon.pth`, epoch 100, loaded by the transfer script | 87.01% | 94.92% | 778 | 869 |
| `TUABmodel_last.pth`, epoch 49, pretraining | 87.01% | 93.54% | 814 | 833 |
| `TUAB_model_last.pth`, epoch 4 | 76.29% | 83.93% | 613 | 831 |
| `TUAB_model.pth`, epoch 9 | 73.06% | 82.24% | 701 | 682 |
| Paper v2, Table 3 | 86.89% | 93.51% | — | — |

The epoch-49 checkpoint comes within 0.03 points of the published AUROC while retaining a 0.12-point balanced-accuracy difference. I refit both pretraining readouts on their original ordered features under the authors' NumPy 2.0.2, SciPy 1.13.1 and scikit-learn 1.5.2 versions. Each matrix and AUROC matched the NumPy 1.26.4 run. For the code-as-released comparison I used the epoch-100 checkpoint that `Linear_Prob` actually opens. [Epoch 100](release/crowd-original-fit.json) · [Epoch 49](release/crowd-control-TUABmodel_last.json) · [Epoch 4](release/crowd-control-TUAB_model_last.json) · [Epoch 9](release/crowd-control-TUAB_model.json) · [Pinned scientific Python readouts](release/crowd-original-numpy2.json) · [Table 3](https://arxiv.org/pdf/2511.08861v2#page=9)

I also ran the historical Emotiv marker reader, filter, windowing function and transfer classifier on the original OSF recordings. These comparisons use the same eight training participants, 0, 2, 3, 4, 5, 6, 7 and 8. Within each row, the fitted scaler and classifier had the same parameter digest for both test groups. Participants 1 and 12 are the EEG2Rep reference pair. Participants 9, 10 and 11 are the MONSTER bundled test group. [Raw recording manifest](https://osf.io/9bvgh/) · [Historical preparation](https://github.com/Emotiv/EEG-X/blob/7d00629/datasets/data_preparation/Crowdsourced.py) · [Replay code](crowd_source_filter.py)

| Native preparation with epoch-100 weights | All windows | Reference pair | Bundled triple |
|---|---:|---:|---:|
| Emotiv's November pipeline as written | 13,363 | 86.38% | 53.42% |
| Convert the single 256 Hz recording to 128 Hz | 12,400 | 88.48% | 56.61% |
| Also exclude windows spanning both eye states | 12,296 | 88.64% | 56.84% |
| Same 12,296 windows, omit the spatial reference from the filter | 12,296 | 80.30% | 53.59% |

I then switched the spatial reference on the test windows alone. The eight-person training set, encoder, labels, scaler and classifier coefficients stayed fixed within each comparison. For the classifier trained with spatial referencing, removing it at test reduced the reference pair from **88.64% to 76.38%** and the bundled triple from **56.84% to 53.22%**. For the classifier trained without referencing, adding it at test moved the same cohorts from **80.30% to 91.23%** and from **53.59% to 54.57%**. Referencing improved both cohorts in both comparisons. Even its largest gain on the bundled triple was 3.62 points. [Matched train and test preparation](release/crowd-rate-pure.json) · [Switched test preparation and fitted-parameter digests](release/crowd-rate-pure-crossed.json)

Participant 3 was recorded at 256 Hz and is in the training set. Emotiv's November reader leaves its downsampling call commented out. Keeping even EEG counters corrects the sample rate and removes 963 windows. The November writer concatenates the marked intervals and assigns a majority label to windows crossing the transition. Dropping eight such windows per person removes another 104. This accounts for the paper's total window count. Exact waveform hashes matched **zero** EEG2Rep windows, and subject 2's two condition counts differ by one in each direction. This native reconstruction still has a **31.80-point** participant gap. On the public EEG2Rep waveforms, the corresponding fixed-classifier gap was **30.60 points**. [As-written run](release/crowd-source-filter.json) · [Rate control](release/crowd-rate-all.json) · [Single-condition windows](release/crowd-rate-pure.json) · [Window identity](release/crowd-window-identity.json) · [Public EEG2Rep cohorts](release/crowd-matched.json)

The table crosses each publicly identifiable test cohort with both signal releases. Every cell uses the October TUAB checkpoint and a training-only feature scaler, then refits the same logistic regression on all participants outside that column's test cohort. Values are balanced accuracy on Linux with scikit-learn 1.9.1. The integer identifiers refer to the MONSTER release. [All six fits, test counts, AUROCs and confusion matrices](release/crowd-matched.json)

| Signal release | EEG2Rep test subjects 1, 12 | MONSTER fold 0 subjects 1, 5, 10 | MONSTER bundled subjects 9, 10, 11 |
|---|---:|---:|---:|
| EEG2Rep, 12,296 windows | 86.95% | 73.72% | 56.69% |
| MONSTER, 12,289 windows | 88.84% | 77.34% | 56.74% |

Holding the signal release fixed, moving from the EEG2Rep cohort to the MONSTER bundled cohort costs **30.26** or **32.10** percentage points. Holding the cohort fixed, switching releases moves the score by **0.05 to 3.63** points. The cohort change affects both the test participants and which participants are available to fit the readout. Each cohort has only two or three held-out people. [Recording matches and subject splits](release/crowd-matched.json)

I then trained the scaler and classifier **once per signal release**, on the eight participants shared by the two training sets. On EEG2Rep, that same classifier scored **86.58%** on subjects 1 and 12 and **55.99%** on subjects 9, 10 and 11, a **30.60-point** difference. On MONSTER the respective scores were 88.68% and 56.74%. Holding out each of the 13 people in turn and reporting the unweighted mean of their balanced accuracies gave **64.93%** on EEG2Rep and **65.47%** on MONSTER. [Fixed classifiers, all subjects and confusion matrices](release/crowd-matched.json)

On EEG2Rep, subject 9 had a within-subject AUROC of 97.86%, and the common decision threshold classified 351 of their 474 class-1 windows as class 0. For subject 11, AUROC was 55.29% and balanced accuracy was 47.87%. In this participant the scores also showed weak separation between the two conditions. A separate score using only 8–12 Hz power at O1/O2, with its direction set on training participants, gave pooled AUROCs of 95.93% and 66.67% on the two cohorts. The group difference also appears in a direct EEG measure of the eyes-open/closed task. [Participant-level diagnostics](release/crowd-matched.json) · [Electrode order and native markers](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/adapters/crowdsourced.py)

The EEG2Rep bundle omits subject IDs. I recovered its 26 recording sequences by matching the exact 224-sample overlaps between successive 256-sample windows. I identified each recording in MONSTER from waveform correlations at three disjoint four-second intervals, using four channels to find the time alignment. The other ten channels independently selected the same recording in all 26 cases. The lowest median correlation on these ten channels was 0.880. Labels agreed for all matched recordings, and matching used neither labels nor model outputs. The float32 windows themselves have zero exact matches between releases. [Matching code](crowd_subjects.py) · [EEG2Rep release](https://github.com/Navidfoumani/EEG2Rep#datasets) · [MONSTER release](https://huggingface.co/datasets/monster-monash/CrowdSourced/tree/18ab93f65e4151fe467ec87439b28cbeabeac77c)

**How unusual is the Crowdsourced reference split?** I refit the scaler and readout for every possible two-person holdout, always excluding both people from training. On EEG2Rep, subjects 1 and 12 gave the **highest balanced accuracy of all 78 pairs**, 86.95%. The median was **64.72%** and the 95th percentile was 80.96%. The same pair ranked second on MONSTER. Across all 286 three-person holdouts on EEG2Rep, the median was 63.69%. The bundled triple scored 56.69%, with 55 triples scoring at or below it. These ranks describe the public cohorts. The reason the release authors chose each group is undocumented. [Every-pair and every-triple comparison](release/crowd-mechanisms.json)

**What changes between participants?** I downloaded the 13 original EPOC recordings and their timestamped eyes-open/closed markers from the study's OSF deposit. I matched each of the 26 condition recordings to the MONSTER waveform independently of its label. Four channels determined the match and ten confirmed it. All 26 matched the recorded condition. Subjects 1, 9 and 12 used EPOC+, and subjects 10 and 11 used EPOC X. Device and person covary here. Subject 9 used the same device family as the reference pair and still showed a large score shift. On EEG2Rep, selecting only nonoverlapping two-second windows gave 85.42% on the reference pair and 54.52% on the bundled triple with the common classifier. [Native source and markers](https://osf.io/9bvgh/) · [Match quality and nonoverlapping controls](release/crowd-mechanisms.json)

I used the first 30 seconds of **each labelled condition** to estimate a subject-specific cutoff halfway between the two median model scores. The encoder and classifier coefficients stayed fixed. Evaluation began 32 seconds into each condition so calibration and evaluation shared no EEG samples. The eyes-closed minus eyes-open alpha column below is the difference in median 8–12 Hz power at O1/O2 in decibels on the full recording. [Calibration and power calculations](crowd_mechanisms.py)

| EEG2Rep participant | Posterior alpha change | Default balanced accuracy on later windows | After cutoff calibration |
|---|---:|---:|---:|
| 1 | 8.44 dB | 82.90% | 82.46% |
| 12 | 7.99 dB | 89.44% | 88.41% |
| 9 | 11.69 dB | 61.42% | 92.03% |
| 10 | 2.94 dB | 55.53% | 60.50% |
| 11 | 0.63 dB | 47.66% | 53.85% |

Subject 9's early median classifier scores were −4.43 for eyes closed and −0.22 for eyes open. The default zero cutoff put both medians in the eyes-closed class. A threshold learned from that subject recovered a 30.61-point difference on later windows. Subject 11 had much weaker alpha modulation and a model AUROC of 54.08% on later windows. Across subjects 9, 10 and 11, calibration raised balanced accuracy from **54.87% to 68.82%** on the same later EEG2Rep windows and from **55.95% to 67.86%** on MONSTER. The EEG2Rep reference pair moved from 86.17% to 85.44% under the same procedure. These calibrated scores require labelled data from the new participant. [Paired confusion matrices and participant results](release/crowd-mechanisms.json)

I checked whether subject 11's weak eye-state signal came from the choice of alpha band or a recorded electrode fault. In the original OSF recording, O1 and O2 had a contact-quality code of 4 on all 30,740 marked samples, with zero samples flagged as interpolated. On 44 later, nonoverlapping two-second windows per condition, 8–12 Hz power separated eyes open from eyes closed with **59.50% AUROC**. Choosing a two-Hz band on the first 30 labelled seconds of each condition selected 8.5–10.5 Hz and gave **65.75%** on those later windows. The corresponding 8–12 Hz AUROCs for subjects 1, 9 and 12 were **88.95%, 96.49% and 99.69%**. Subject 11's weaker signal is visible in the native recording even with a personalized band. The contact flags cover electrode contact and interpolation only. [Native spectra, contact counts and calibration windows for all 13 people](release/crowd-mechanisms.json)

**Does recording-level normalization close the Crowdsourced gap?** I rebuilt all 12,305 windows from OSF with the December adapter's native filter, resampler, per-channel standardization and clipping. Training one readout on the same eight people as before gave **79.77%** on subjects 1 and 12 and **53.56%** on 9, 10 and 11. The difference persisted at **26.21 points** on this preparation. I then used the December manifest's nine training subjects and held out 0, 1 and 6 as specified. The historical frozen encoder scored **58.73%** on exactly the manifest's 2,840 test windows. The validation participant was excluded from the fit. NeuralBench reproduced all three native results at both batch sizes. [Native probe and confusion matrices](release/crowd-protocol.json) · [Native scoring code](crowd_protocol.py) · [December participant manifest](https://github.com/Emotiv/EEG-X/blob/435d5c89/data/manifest.json)

### STEW and DREAMER inputs

**STEW.** I aligned 24 native recordings to the distributed windows by subject, condition and sample. The lowest recording-level median correlation between first differences across electrodes was 0.949. With the checkpoint, 12 people, 7,128 windows and condition labels fixed, the distributed inputs gave **69.07%** balanced accuracy. Applying a 0.5–45 Hz MNE filter to the original microvolt recordings gave **77.95%** and improved 11 of 12 participants. Applying the same filter to the distributed signals gave **68.98%**. The original recordings straight from the device gave 50.00%, with every prediction in class 0. Recording-level channel standardization and clipping after the native filter gave 74.65%. [Paired conditions and subject scores](release/stew-inputs.json) · [Pinned native recordings](https://github.com/g-a-varun/EEG-Mental-Workload-Analysis/tree/429df416032c925c5a5f53d225677031b442d082/Dataset)

Across the 72 training recordings, the median released-to-native amplitude ratio was 1.0003 from 1 to 35 Hz, 0.144 below 0.5 Hz, and 0.285 from 40 to 45 Hz. I then exchanged frequency components between aligned copies of each **held-out** recording. Starting from the distributed EEG, replacing the components below 1 Hz with their filtered native values gave **75.01%**. Replacing the components at or above 35 Hz gave **73.54%**. Replacing both bands together gave **78.02%**, within 0.07 percentage points of the fully filtered native input. Replacing just the intervening frequencies gave **69.09%**. The low and high ends of the spectrum account for essentially the full 8.88-point difference on these windows. The hybrid waveforms are a diagnostic requiring both versions of the recording. [Training spectra and paired test results](release/stew-inputs.json) · [Recording and window reconstruction](input_checks.py)

**Reconstructing the STEW release from the original recordings.** The near-zero phase shift, passband and stopband attenuation on training participants identified a forward-and-backward Chebyshev type II bandpass. One equivalent SciPy design uses passband edges of 0.5 and 40 Hz, 1 dB passband loss and 40 dB stopband attenuation per pass. `cheb2ord` returns order 6 and critical frequencies of 0.32665 and 47.23069 Hz. I applied the same second-order sections to each continuous 128 Hz recording with `sosfiltfilt` and its default odd padding. Across **all 96 recordings**, 99.971% of the 25,804,800 channel samples matched the distributed float32 values exactly. The largest absolute difference was 0.000245 µV or less. The rebuilt EEG produced **identical decisions on all 28,512 windows**. This identifies an equivalent operation for the public release. The February archive is reproduced above using the historical Emotiv filter on native recordings. [Filter, coefficients and calibration code](stew_filter.py) · [Per-recording errors and classification results](release/stew-filter.json)

| Same 12 test participants | Low-workload recall | High-workload recall | Balanced accuracy |
|---|---:|---:|---:|
| Distributed EEG, checkpoint decision | 41.11% | 97.03% | 69.07% |
| Distributed EEG, cutoff selected on the other 36 participants | 72.19% | 80.47% | 76.33% |
| Native 0.5–45 Hz FIR, checkpoint decision | 71.63% | 84.26% | 77.95% |
| Native 0.5–45 Hz FIR, cutoff selected on the other 36 participants | 78.76% | 76.91% | 77.83% |

The median high-minus-low logit among **low-workload** windows moved from −2.09 with the native FIR to +1.12 with the public release filter. Positive logit differences predict high workload. The release filter moved the center of the low-workload scores across the checkpoint's zero cutoff. I selected one cutoff per preparation by maximizing balanced accuracy on the 36 comparison-training subjects and applied it unchanged to the other 12. The 8.88-point difference at the default cutoff fell to **1.50 points** after this calibration. Default accuracies on windows wholly within the middle 130 seconds of each recording were 69.58% and 78.36%, so the effect persists after discarding the first and last ten seconds. [Margins, confusion matrices and cutoffs](release/stew-filter.json)

The paper reports 80.32%. The corresponding archived run contains 5,346 windows. Applying the manuscript's stated rating threshold above four to the 7,128 distributed test windows changed 594 labels and yielded 66.09% balanced accuracy. The two public prepared releases agree on all 28,512 waveform/condition-label pairs. With these labels and the released checkpoint, even the nine subjects with the fewest class-1 true positives contribute 2,419, above the archived 2,393. Recovering the historical matrix requires more than choosing nine complete subjects from these arrays. [Label control](release/stew-inputs.json) · [Per-subject counts](release/stew-release.json) · [Archived matrix](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/STEW/EEG-X/EEG-X%20(STEW).txt) · [Original STEW study](https://doi.org/10.1109/TNSRE.2018.2872924)

I counted every set of nine of the 48 public subjects using the fixed checkpoint and the two condition labels. Every subject contributes 297 windows per class. Of 1,677,106,640 groups, **0.00695%** reach the archived number of correct predictions on the distributed inputs. With the native FIR preparation, **1.50%** do. These fractions describe possible subject sets for these inputs. The filter and cohort identified above recover the archived class counts and score-based metrics. [Exact distribution of nine-person scores](release/stew-filter.json)

**Window spacing and the December test set.** Each native STEW recording has 19,200 samples at 128 Hz. A 256-sample window at strides of 64 and 32 samples gives 297 and 593 windows per recording. Across all 96 recordings this accounts exactly for the public bundles' 28,512 windows and Table 1's 56,928. I scored the same checkpoint at both strides on both named test cohorts. Every second window of the denser series reproduced the corresponding public window exactly on the released signals. All values below use recording-condition labels. [Paired results and window counts](release/stew-protocol.json) · [December stride](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/dataset/catalog.py) · [Paper Table 1](https://arxiv.org/pdf/2511.08861v2#page=8)

| Test participants | Stride | Windows | Release filter | Native FIR in µV | Native FIR, standardized and clipped |
|---|---:|---:|---:|---:|---:|
| MONSTER fold 0, 12 | 64 samples | 7,128 | 69.07% | 77.95% | 74.65% |
| Same 12 | 32 samples | 14,232 | 69.15% | 78.00% | 74.70% |
| December manifest, 10 | 64 samples | 5,940 | 61.99% | 71.80% | 71.13% |
| Same 10 | 32 samples | 11,860 | 62.18% | 71.98% | 70.99% |

At fixed filter and cohort, changing stride moved accuracy by at most 0.19 points. At the December stride, changing only the participants moved the released-filter score from 69.15% to 62.18%. On the December subjects and standardized EEG, the October checkpoint gave 70.99% through both standalone inference and NeuralBench. The newer implementation's published exploratory run scored 73.45% on this cohort. Among the nine of these ten people with self-ratings, the historical checkpoint scored 70.79% against recording condition and 62.99% against the rating threshold on the same 10,674 standardized windows. [Paired protocol runs](release/stew-protocol.json) · [December reference run](https://github.com/Emotiv/EEG-X/blob/435d5c89/data/protocol.json)

**Can the ratings recover the archived matrix?** The ratings file omits subjects 5, 24 and 42. Of the other 45, subject 22 rated both recordings high, subjects 25, 27 and 35 rated both low, and the other 41 rated one low and one high. The archive has 2,673 windows in each class. Under the paper's rating rule, a balanced nine-person group must therefore contain either nine of the 41 or seven plus one both-high and one both-low subject. On the public signals, the first type yields at least 2,422 true positives (archive 2,393). The second yields at least 881 false positives (archive 772). This rules out the full matrix for every nine-person group with known ratings as well. The February run configuration and loader name the missing evaluation input `datasets/ICA_STEW/ICA_STEW_Filtered.npy`. Rebuilding the inputs from native recordings with the historical filter gives the archived matrix, including a participant missing from the ratings file. [Bounds and code](stew_protocol.py) · [Rating file](https://github.com/g-a-varun/EEG-Mental-Workload-Analysis/blob/429df416032c925c5a5f53d225677031b442d082/Dataset/ratings.txt) · [February configuration](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/STEW/EEG-X/configuration.json) · [Historical loader](https://github.com/Emotiv/EEG-X/blob/be72d069/datasets/data_loader.py#L11)

**DREAMER.** On the historical EEG2Rep release the fine-tuned head called all 18,550 test windows class 0, giving **50.00%** balanced accuracy. The median temporal standard deviation per window/channel in sampled training rows was **0.0181** for EEG2Rep and **7.4243** for MONSTER. Centering each EEG2Rep window/channel retained the all-zero decisions. After centering, applying the single 411-fold gain estimated from training inputs produced both classes, with **47.15%** balanced accuracy. Matching amplitude restored variation in the predictions without recovering the paper's accuracy. On MONSTER fold 0, changing only the evaluation label from arousal to valence raised balanced accuracy from **51.33% to 59.92%**. These runs use different releases, class prevalences and test sizes. [Amplitude controls](release/dreamer-inputs.json) · [Paired rating targets](dreamer-results.json) · [Dataset card and threshold](https://huggingface.co/datasets/monster-monash/DREAMERA)

### Frozen-encoder readout in NeuralBench

I held the patient-independent or participant-independent split, input EEG, frozen weights and scikit-learn recipe fixed. The historical readout averages all contextual tokens into 16 features. The diagnostic readout averages time patches separately for each electrode, then flattens those features. Both use a linear classifier with the same regularization parameter. The second readout can learn different coefficients for different electrodes. Its larger feature dimension is part of this intervention. The export checks that averaging its electrode vectors recovers the historical feature vector. [Controlled graph exports](export_legacy.py) · [Native NeuralBench experiment](transfer_probe.py)

| Test task | Global average | Per-electrode average | Change | Paper v2 |
|---|---:|---:|---:|---:|
| BCI IV-2a, four seconds, 1,152 trials | 25.43% | 34.90% | +9.46 pp | 37.58% |
| PhysioNetMI, four movements, 2,002 trials | 28.14% | 36.54% | +8.40 pp | 51.89% |
| Kalunga SSVEP, four classes, 128 trials | 32.81% | 29.69% | −3.12 pp | 32.97% |

The readout accounts for a measurable loss on both motor-imagery splits. The eight-layer model described in v2 differs from the four-layer historical checkpoint tested here. These results support offering a per-electrode probe as a distinct benchmark condition. The historical global average belongs in the reproduction. [BCI scores and shuffled control](pooling/bci-results.json) · [PhysioNet scores and shuffled control](pooling/physio-results.json) · [Kalunga scores and shuffled control](pooling/kalunga-results.json)

I also tested whether the STEW amplitude effect applied to the native NeuralBench tasks. After the same filter and resampling, I passed microvolts to the frozen global-average encoder and retained train-only feature scaling for the classifier. The test label hashes and subject IDs matched the standardized runs. BCI IV-2a moved from 25.43% to **25.52%**, PhysioNetMI stayed at **28.14%** to two decimals and Kalunga stayed at **32.81%**. Retaining physical amplitudes makes at most a 0.09-point difference on these three splits. [BCI](bci-microvolts-results.json) · [PhysioNetMI](physio-microvolts-results.json) · [Kalunga](kalunga-microvolts-results.json)

**The 57.17% to 32.97% change on Kalunga is in the two paper sources.** On the December manifest split, the historical encoder with an eight-electrode position table produced 32.81% with a training-only probe and 28.12% when validation participants also trained the probe. I then fit the probe on all remaining participants for every valid two- and three-participant test group. Subjects 3 and 7 share EEG windows and stayed together. Across all **46 pairs and 130 triples**, the highest score was **39.06%**. Participant selection within this protocol cannot recover 57.17%. The NeuralBench co-spectral baseline scored 63.28% on the same split. The authors' December protocol identifies seed 241 as a fallback because reference scores were unavailable for Kalunga. The cause of their 24.20-point revision remains unresolved. [December split rule](https://github.com/Emotiv/EEG-X/blob/435d5c89/data/protocol.json#L42) · [All holdouts](pooling/kalunga-splits.json) · [Baseline on identical test trials](kalunga-results.json) · [v1 Table 3](https://arxiv.org/pdf/2511.08861v1#page=9) · [v2 Table 3](https://arxiv.org/pdf/2511.08861v2#page=9)

### Independent runtime and scoring

The second machine was a Linux x86-64 CPU server. It exported the models from the authors' pinned October source and ran classifiers on original EEG2Rep arrays inside and outside NeuralBench. The NeuralBench checks used its Lightning test loop at batch sizes 47 and 256. The motor-imagery and Kalunga controls used full native NeuralBench experiments on the original Mac. Across the three Linux release tests, scikit-learn and NeuralBench agreed on accuracy and balanced accuracy. For binary AUROC the original evaluator uses the positive-class probability, while NeuralBench averages one-vs-rest AUROC over both classes. Float32 rounding creates different ties between the two columns of saturated DREAMER predictions. The audit now checks each convention against the corresponding scikit-learn calculation on the actual batch outputs. [Crowdsourced test loop](release/crowd-neuralbench.json) · [STEW test loop](release/stew-neuralbench.json) · [DREAMER test loop](release/dreamer-neuralbench.json) · [Metric comparison](replay_scores.py)

Both NeuralBench batch sizes also reproduced the fixed-classifier Crowdsourced comparisons and all three paired STEW controls (public filter, native FIR and replacement of both spectral edges). Repeated executions of Emotiv's original Crowdsourced entry point with seed 1234 produced the same metrics and matrix. The fitted scaler and coefficients also reproduced every decision in NeuralBench. [Crowdsourced comparisons](release/crowd-matched.json) · [STEW comparisons](release/stew-inputs.json) · [Historical CPU output](release/crowd-upstream-cpu.json)

## Model revisions

For a comparison with trained weights, start with Emotiv's October implementation at `be72d069`. It includes weights, configs, test logs and the code that loads them. I verified six checkpoints with strict loading and ran their classifiers on CPU. For experiments with the December implementation at `435d5c89`, the local adapter exposes the authors' encoder and head to Braindecode. The two revisions implement different models. [October source and weights](https://github.com/Emotiv/EEG-X/tree/be72d06914aeeba846ac2b47e0ab102b25acd89c) · [December encoder](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/model/eegx.py#L37) · [Braindecode issue](https://github.com/braindecode/braindecode/issues/1201)

## Which reference a port would reproduce

| Detail | Archived STEW, DREAMER and TUH checkpoints tested | December source | Paper v2 |
|---|---|---|---|
| Encoder | 4 layers, width 16. A separate STEW checkpoint has width 64. | 8 layers, width 64, 8 heads. I counted 402,192 trainable encoder parameters and 402,386 with a binary head. | Appendix C.1 specifies depth 8 and width 64. Table 9 reports 0.40M encoder parameters at this width. |
| One 256-sample channel | 5 patches. Rectangular 128-sample STFT, hop 32, 65 magnitudes per patch. Spectral projection only. | 8 patches. Periodic Hann window, 32 samples, hop 32, orthonormal FFT. Add projections of 32 raw values and 17 magnitudes. | Eq. 2 concatenates raw and spectral projections. Appendix C.1 specifies length 32 and overlap 8, giving 10 patches. |
| Channel identity | Fixed 2D tables selected by channel count (14, 19 or 22). The table rows follow the authors' filtered CSV order. | Fixed 3D features indexed by electrode identity. All 400 positions determine the center and radius. Four aliases map to existing IDs. The table has 1,024 slots. | Eq. 3 describes two projected coordinates and a base-1000 sinusoidal encoding. |
| Readout | Mean contextual token, linear head. The archived configs are task-specific. | Mean contextual token, RMSNorm, dropout, linear head. A separate linear-probe path fits a scaler on training features. | Table 2 fine-tunes the encoder in-domain. Table 3 freezes the TUAB-pretrained encoder and fits a linear classifier. |

The old STEW tokenizer projects 65 values to 16 features. The current tokenizer has two projections and eight encoder layers. Even the width-64 STEW file fails strict loading into the current encoder. I found no matching trained weights in the current Git tree, GitHub releases or the public Hub search. The October weights remain accessible on the authors' `eegx-reproducible-training` branch. [October tokenizer](https://github.com/Emotiv/EEG-X/blob/be72d069/Models/EEG_X.py#L274) · [October positions](https://github.com/Emotiv/EEG-X/blob/be72d069/Models/position_embedding.py#L72) · [December model](https://github.com/Emotiv/EEG-X/blob/435d5c89/docs/model.md#architecture) · [Archived branch](https://github.com/Emotiv/EEG-X/tree/43cf1473/Checkpoints) · [Authors' Hub discussion](https://github.com/Emotiv/EEG-X/issues/9) · [Paper v2](https://arxiv.org/pdf/2511.08861v2)

## Reference results

Both arXiv versions define binary `Acc` as the mean of the two class recalls. The archived evaluator divides the number of correct predictions by the total number of windows. Its caller records the result under `accuracy`. Each archived text file first prints a frozen linear probe (`Test_acc`), then prints the confusion matrix and summary for the fine-tuned classifier. The latter is the comparison for Table 2. [v1, p. 8](https://arxiv.org/pdf/2511.08861v1#page=8) · [v2, p. 8](https://arxiv.org/pdf/2511.08861v2#page=8) · [Probe and fine-tuning code](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/EEGX_Pretraining.py#L69) · [Evaluator](https://github.com/Emotiv/EEG-X/blob/be72d069/Models/analysis.py#L456) · [Logged metric](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/Supervise.py#L118)

| Dataset | Table 2 `Acc`, both versions (%) | Archived probe accuracy (%) | Fine-tuned accuracy (%) | Fine-tuned balanced accuracy (%) | Archived test windows |
|---|---:|---:|---:|---:|---:|
| STEW | 80.32 ± 1.21 | 78.32 | 80.32 | 80.32 | 5,346 |
| DREAMER | 58.14 ± 1.35 | 56.78 | 58.14 | 56.93 | 29,608 |
| TUEV binary | 91.15 ± 1.41 | 90.18 | 91.15 | 89.45 | 26,888 |
| TUAB | 81.02 ± 1.48 | — | — | — | — |

On TUEV, 24,509 of 26,888 windows are correct (91.15%). The recalls are 18,298 / 19,646 (93.14%) and 6,211 / 7,242 (85.76%). Giving each class equal weight yields 89.45%. This accounts for **1.70 percentage points on the very same decisions**. On STEW, the two classes have 2,673 windows each, so the metrics agree by construction. All three ordinary accuracies round to the corresponding paper values. The archived AUROCs round to 88.38, 57.65 and 96.18 for STEW, DREAMER and TUEV respectively. Table 2 prints 88.37, 57.64 and 96.18. [STEW log](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/STEW/EEG-X/EEG-X%20(STEW).txt) · [DREAMER log](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/DREAMER/EEG-X/EEG-X%20(DREAMER).txt) · [TUEV log](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/TUEV/EEG-X/EEG-X%20(TUEV).txt)

### What changed between the manuscript sources

I downloaded both arXiv source archives and compared the numeric cells in the active LaTeX tables against the PDFs. Both archives store the table values directly in the manuscript and contain no run-level outputs. [v1 source archive](https://arxiv.org/src/2511.08861v1) · [v2 source archive](https://arxiv.org/src/2511.08861v2) · [arXiv version history](https://arxiv.org/abs/2511.08861)

- **Table 2.** V1 says five runs and v2 says three. Every accuracy, AUROC and corresponding ± value is numerically identical for all seven methods appearing in both tables (56 pairs). V2 Appendix C.3 describes three matched runs for its significance tests. The three archived EEG-X dataset configs accompanying the table above each record seed 1234. Checking how the published means and dispersion were calculated requires the scores for the individual runs and their metric definitions. [v1 Table 2](https://arxiv.org/pdf/2511.08861v1#page=8) · [v2 Table 2](https://arxiv.org/pdf/2511.08861v2#page=8) · [TUEV config](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/TUEV/EEG-X/configuration.json#L37)
- **Training.** V1 specifies width 16, a spectral projection, patches of 128 samples with 32 samples of overlap, ICA-cleaned targets, batch size 256 and 300 pretraining epochs. V2 specifies width 64, concatenated raw and spectral projections, patches of 32 with eight samples of overlap, rASR targets, batch size 64 and 100 pretraining epochs. Both specify ten fine-tuning epochs. The archived TUEV config uses width 16, batch size 256, 300 epochs and a **stride** of 32 samples. The December source adds the two projections and uses non-overlapping patches. A historical score alone cannot validate a change to the current architecture. [v1 setup](https://arxiv.org/pdf/2511.08861v1#page=18) · [v2 setup](https://arxiv.org/pdf/2511.08861v2#page=21) · [Archive config](https://github.com/Emotiv/EEG-X/blob/be72d069/Results_for_Paper/in-domain/TUEV/EEG-X/configuration.json) · [Current model](https://github.com/Emotiv/EEG-X/blob/435d5c89/docs/model.md#architecture)
- **TUEV labels.** A comment on line 466 of the v1 TeX describes epileptiform activity versus background. The published v2 appendix groups artifact with background and puts all remaining categories, including eye movements, in the other class. The December adapter drops eye movements and artifacts, classes 4 and 5, and compares classes 1–3 against background (6). A match in total window count cannot identify which rule produced the published result. [v1 source archive, Main.tex line 466](https://arxiv.org/src/2511.08861v1) · [v2 appendix, p. 23](https://arxiv.org/pdf/2511.08861v2#page=23) · [Current TUEV map](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/adapters/tuev.py#L59)
- **DREAMER and STEW labels.** DREAMER changes from arousal and 77,910 windows in v1 to valence and 170,246 in v2. Both print 58.14 ± 1.35. The December release has 170,246 windows and labels arousal above 3. For STEW, both papers threshold subjective ratings above 4. Both the October preparation script and the December raw loader take the high/low recording condition from the filename. The December split-selection record gives individual exploratory balanced accuracies of 73.45% on 11,860 STEW windows and 55.15% on 37,010 DREAMER arousal windows. Its authors identify the split choices as test-informed. [v1 appendix](https://arxiv.org/pdf/2511.08861v1#page=19) · [v2 appendix](https://arxiv.org/pdf/2511.08861v2#page=22) · [DREAMER adapter](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/adapters/dreamer.py#L36) · [October STEW labels](https://github.com/Emotiv/EEG-X/blob/be72d069/datasets/data_preparation/STEW.py#L39) · [December STEW labels](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/adapters/stew.py#L53) · [Split results](https://github.com/Emotiv/EEG-X/blob/435d5c89/data/split-selection-evidence.json#L126) · [Split rules](https://github.com/Emotiv/EEG-X/blob/435d5c89/README.md#L238)
- **Cross-domain transfer.** On Kalunga SSVEP, Table 3 changes EEG-X balanced accuracy from **57.17 ± 1.42** to **32.97 ± 1.42** and weighted F1 from **55.05 ± 1.33** to **28.15 ± 1.33**. Table 4 repeats each version's balanced accuracy. All five shared methods change their SSVEP means while keeping their respective ± values. Both manuscripts describe 960 two-second windows and four classes. Neither source identifies the cause of the revision. Both give BCI IV-2a 37.58 ± 1.19 and Crowdsourced 86.89 ± 1.28. V2 adds PhysioNetMI at 51.89 ± 1.20. The paper freezes a self-supervised TUAB encoder for these tasks. The TUAB directory config says supervised. The optimizer inside the specific transfer checkpoint matches the October self-supervised training recipe, as verified below. [v1 Table 3](https://arxiv.org/pdf/2511.08861v1#page=9) · [v2 Table 3](https://arxiv.org/pdf/2511.08861v2#page=9) · [TUAB config](https://github.com/Emotiv/EEG-X/blob/be72d069/Checkpoints/TUAB/TUAB_configuration.json) · [Released transfer entry point](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/LinearProb.py#L18)

## Independent EEG and NeuralBench experiments

The released classifiers run in plain PyTorch after a one-time export from the October checkout. On public EEG, standalone inference and NeuralBench's Lightning test loop gave the same class decision for every STEW and DREAMER window at batch sizes 47 and 256. On archived confusion matrices, scikit-learn and NeuralBench also agreed at batch sizes 31 and 256. The ordinary-versus-balanced accuracy discrepancy on TUEV and DREAMER is reproducible without any EEG, using the integer counts above. AUROC on the public EEG uses the actual model scores. The archive supplies only a logged AUROC and a confusion matrix. [Export](export_legacy.py) · [Metric replay](replay_scores.py) · [NeuralBench metric definitions](https://github.com/facebookresearch/neuroai/blob/b1e4be06d8de920a043bd84a7428e2016f8a80c0/neuralbench-repo/neuralbench/metric_configs.py)

### Fine-tuned checkpoints on public MONSTER windows

| Test on MONSTER fold 0 | Subjects | Windows | Accuracy (%) | Balanced accuracy (%) | AUROC (%) | Paper Table 2 `Acc` (%) |
|---|---:|---:|---:|---:|---:|---:|
| STEW | 12 | 7,128 | 69.07 | 69.07 | 84.46 | 80.32 |
| DREAMER arousal | 4 | 29,608 | 48.92 | 51.33 | 52.15 | 58.14 (v1) |
| DREAMER valence | 4 | 29,608 | 61.45 | 59.92 | 62.67 | 58.14 (v2) |

STEW's archived log has 5,346 windows. MONSTER fold 0 has 3,564 per class. Its participants are distinct from the other participants in the MONSTER array. Some public test folds overlap each other, so I selected fold 0 before scoring. Only four of the twelve MONSTER participants belong to the recovered historical STEW test group. The DREAMER training IDs remain unknown. These scores describe the specified windows. [STEW results and held-out IDs](replay-results.json) · [STEW release](https://huggingface.co/datasets/monster-monash/STEW/tree/923edf62979de38b907b2c2ad684e3b734126bee)

The October fine-tuning entry point reuses the pretraining optimizer, whose parameter groups omit the classifier. I compared the pretraining, fine-tuning and best-validation state dictionaries for STEW, DREAMER and TUEV. In each dataset exactly 74 tensors changed during fine-tuning, two in the tokenizer and 72 in the context encoder. The classifier weight and bias are bit-identical across stages. The best-validation checkpoint matches the fine-tuned checkpoint for every tensor at epoch 4 (STEW), 1 (DREAMER) and 3 (TUEV). V2 Appendix C.2 describes jointly optimizing the tokenizer, encoder and head. The paired ten-epoch STEW refits above quantify this recipe difference. [October optimizer and fine-tuning entry point](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/EEGX_Pretraining.py#L48) · [Checkpoint comparison](verify_legacy.py) · [v2 training description](https://arxiv.org/pdf/2511.08861v2#page=21)

Both DREAMER releases publish the same EEG file digest (`5581d6e7…01df34f5`) and the same five index files. I verified the downloaded EEG digest and used subjects 3, 5, 9 and 21 in both evaluations. Switching only the target changed 15,089 of 29,608 labels and raised balanced accuracy by **8.59 points**. The fold's class counts were 11,649 / 17,959 for arousal and 17,206 / 12,402 for valence. The archived counts were 15,505 / 14,103. The MONSTER cards assign a rating of 3 to the upper group. The December raw adapter uses arousal strictly above 3. I kept the distributed labels and window values. [Paired results](dreamer-results.json) · [Arousal release](https://huggingface.co/datasets/monster-monash/DREAMERA/tree/7a55408d8bbf01e8cdc437f73020a05ad6eff277) · [Valence release](https://huggingface.co/datasets/monster-monash/DREAMERV/tree/2bfd78c651ec808ebbb45c626677e741c8cc7d18) · [Current target definition](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/adapters/dreamer.py)

I also checked whether an unpublished choice of four MONSTER participants could recover the historical DREAMER log. Each of the 23 participants contributes exactly 7,402 windows. Of all 8,855 four-participant combinations, zero arousal groups and three valence groups match the archived class counts with the supplied polarity. None of the three reproduces the fine-tuned confusion matrix. Reversing the binary labels gives two arousal candidates and one valence candidate, again with zero matrix matches. This rules out the subject choice alone for these arrays and this checkpoint. The candidate groups were selected solely by class counts, then checked against the whole matrix. [Candidate groups and confusion matrices](dreamer-results.json) · [Check](replay_scores.py)

### Frozen TUAB encoder across datasets

The released transfer script points to `Checkpoints/TUAB/TUAB_Axon.pth` (SHA-256 `48b3bd9821267fbb607f59c53d069f2c2075be72eebd6fe7dbb43f7c6994abf2`). The adjacent config says `Supervise_training`. Inside this file the epoch is 100 and the optimizer records 145,600 updates on all 112 parameter tensors in the same order and shapes as the historical self-supervised recipe. Both optimizer moments are nonzero on the tokenizer (2 tensors), encoder (72), predictor (36) and reconstruction decoder (2). The teacher's 72 tensors have a separate zero-learning-rate group and no optimizer state. This identifies the historical pretraining optimizer. The file has four encoder layers of width 16. V2 describes eight layers of width 64. I could verify the identity of the file used by the released transfer code. Establishing that the paper used particular weights requires its run-linked checkpoint. [Checkpoint and config](https://github.com/Emotiv/EEG-X/tree/be72d069/Checkpoints/TUAB) · [Historical pretraining optimizer](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/EEGX_Pretraining.py#L48) · [Transfer loader](https://github.com/Emotiv/EEG-X/blob/be72d069/experiments/LinearProb.py#L18) · [Optimizer check](verify_legacy.py)

All entries below use this same frozen encoder. The probe standardizes the pooled features and fits scikit-learn one-vs-rest logistic regression on training participants. Each shuffled control permutes only the training window labels once, with seed 241. These controls provide a diagnostic on the fixed split. Each real-data score represents one fit. Paper values are the reported means.

| Transfer task and split | Test windows | EEG-X balanced accuracy (%) | Shuffled labels (%) | Second metric (%) | Paper v2 balanced accuracy / second metric (%) |
|---|---:|---:|---:|---|---|
| Crowdsourced, MONSTER fold 0 | 2,833 | 77.38 | 52.84 | 83.86 AUROC | 86.89 / 93.51 |
| Crowdsourced, MONSTER bundled split | 2,834 | 56.63 | 60.76 | 66.76 AUROC | 86.89 / 93.51 |
| Kalunga SSVEP, 2 s | 128 | 32.81 | 17.97 | 25.30 weighted F1 | 32.97 / 28.15 |
| BCI IV-2a, 4 s (paper) | 1,152 | 25.43 | 25.43 | 17.77 weighted F1 | 37.58 / 35.32 |
| BCI IV-2a, 2 s (December loader) | 1,152 | 27.26 | 22.48 | 22.95 weighted F1 | 37.58 / 35.32 (4 s) |
| PhysioNetMI, four imagery classes | 2,002 | 28.14 | 24.48 | 27.82 weighted F1 | 51.89 / 62.31 |
| PhysioNetMI, four imagery classes + rest | 3,872 | 20.33 | 20.00 | 32.16 weighted F1 | 51.89 / 62.31 (paper describes four movements) |

**Crowdsourced.** The paper names MONSTER as an alternative data source. The MONSTER array has 12,289 windows, the paper lists 12,296, and the December manifest sums to 12,305. I used the 14 channels in their distributed order. In fold 0, subjects 1, 5 and 10 form the test set. The separate `CrowdSourced.npy` bundled split holds out 9, 10 and 11. I matched every bundled test waveform and label to the flat public arrays and checked that its 9,455 `All_train` windows come from the other ten participants. Both fits use all non-test subjects, following the archive's `All_train` convention. Switching the held-out group changed the result by **20.75 points** using unrounded scores. Each split has only three test participants. Scikit-learn probabilities agreed with the NeuralBench test loop in both experiments. [Scores](crowd-results.json) · [Public arrays, splits and bundled file](https://huggingface.co/datasets/monster-monash/CrowdSourced/tree/18ab93f65e4151fe467ec87439b28cbeabeac77c) · [December manifest](https://github.com/Emotiv/EEG-X/blob/435d5c89/data/manifest.json#L38)

**Native NeuralBench tasks.** Kalunga, BCI IV-2a and PhysioNetMI ran through a full NeuralBench `Experiment`, starting from the study recordings. I used the December manifest's participants, a 0.5–45 Hz MNE filter, 128 Hz sampling, per-recording per-channel `StandardScaler`, clipping at ±15, and electrode-name alignment. The public MONSTER arrays above retain their distributed values. The native experiments fit the readout on the training split alone. NeuralBench's built-in fit-once baselines normally concatenate train and validation, as does the October transfer code for datasets exposing `All_train`. The local experiment supplies only the training loader and reuses NeuralBench's single-device test trainer for CPU execution. Scikit-learn independently recomputed balanced accuracy and weighted F1 from the saved predictions. The test subject IDs and hashes of the target and decision arrays are in each result file. [Runner](transfer_probe.py) · [NeuralBench fit-once behavior](https://github.com/facebookresearch/neuroai/blob/b1e4be06d8de920a043bd84a7428e2016f8a80c0/neuralbench-repo/neuralbench/model_factory.py) · [Signal preprocessing](https://github.com/facebookresearch/neuroai/blob/b1e4be06d8de920a043bd84a7428e2016f8a80c0/neuralset-repo/neuralset/extractors/neuro.py) · [Subject manifest](https://github.com/Emotiv/EEG-X/blob/435d5c89/data/manifest.json)

- **Kalunga.** The train / validation / test counts were 704 / 128 / 128. Test subjects were 2 and 8. The historical encoder raises `UnboundLocalError` on eight channels. I generated the eight rows from the archived coordinates with the authors' base-5 sinusoidal formula, after verifying the existing 22-channel table exactly. EEG-X classified 42 of 128 balanced trials correctly. One trial moves the score by 0.78 points, larger than the 0.16-point difference from Table 3 v2. NeuralBench's standard co-spectral logistic baseline scored **63.28%** on the same trials. V1 reported **57.17%** for EEG-X. Validating the v2 mean would require the paper's checkpoint, split and per-run scores. [Run and control](kalunga-results.json) · [Native preset](https://github.com/facebookresearch/neuroai/blob/b1e4be06d8de920a043bd84a7428e2016f8a80c0/neuralbench-repo/neuralbench/tasks/eeg/ssvep/datasets/kalunga2016.yaml) · [Coordinate selection](https://github.com/Emotiv/EEG-X/blob/be72d069/Models/position_embedding.py#L90)
- **BCI IV-2a.** The train / validation / test counts were 3,456 / 576 / 1,152. Test subjects were 2 and 8. On the same test trials, reducing the window from four seconds to two added **1.82 points**, leaving **10.32 points** to the paper value. The four-second shuffled fit produced different decisions but exactly the same balanced accuracy. NeuralBench's standard covariance/tangent-space logistic baseline scored **35.68%** at four seconds and **39.32%** at two. This verifies decodable signal in these held-out trials. I verified on the recordings that both BCI and Kalunga MOABB annotations are already two seconds after the native trigger, so their NeuralBench windows start at annotation offset zero. [4 s results](bci-results.json) · [2 s results](bci2s-results.json) · [Current BCI crop](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/adapters/bciciv.py#L37) · [Current Kalunga crop](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/adapters/kalunga.py)
- **PhysioNetMI.** I checked the 654 imagery EDFs against the PhysioNet SHA-256 manifest. Six runs per participant cover all 109 participants. The archived coordinate CSV lacks T9 and T10. Emotiv's notebook uses `eeg_positions.get_elec_coords`. That function reproduced every coordinate in the CSV exactly and supplied the two missing electrodes for the 64-channel graph. I retained the December manifest's 22 test subjects and the native annotation starts after sample zero. The four movement classes give **9,838** windows (6,846 / 990 / 2,002). Including task rest gives **19,022** (13,236 / 1,914 / 3,872), exactly the size in the paper and the December manifest. With rest included, the fitted probe predicts rest on 3,810 of 3,872 test windows. Ordinary accuracy reaches **48.24%** while balanced accuracy is **20.33%**. Thus 19,022 identifies the five-class catalog under the checked windowing rules. The paper's Table 3 labels its score as balanced accuracy and its appendix lists four movements. The exact scoring labels for that table remain unverified. [Four-class run](physio-results.json) · [Five-class run](physio_rest-results.json) · [Source EDFs](https://physionet.org/content/eegmmidb/1.0.0/) · [December event mapping](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/adapters/physionet.py) · [Historical coordinate notebook](https://github.com/Emotiv/EEG-X/blob/be72d069/notebooks/plot_positions.ipynb)

**Clinical datasets.** NeuralBench has TUEV and TUAB studies. The raw Temple corpus requires approved access and the evaluation files were unavailable here. The default NeuralBench TUEV task uses six labels and three-second windows. EEG-X uses a binary target, with different class rules in the paper and December source. The TUEV result above checks archived decisions. On TUAB I verified checkpoint loading and transfer inference. The paper's **81.02%** in-domain TUAB result still needs an independent run on its evaluation split. [TUH access and loaders](https://github.com/facebookresearch/neuroai/blob/b1e4be06d8de920a043bd84a7428e2016f8a80c0/neuralfetch-repo/neuralfetch/studies/tuh_eeg.py) · [Clinical event task](https://github.com/facebookresearch/neuroai/blob/b1e4be06d8de920a043bd84a7428e2016f8a80c0/neuralbench-repo/neuralbench/tasks/eeg/clinical_event/config.yaml)

## What to reuse

- **For historical weights**, the October model already accepts a `(batch, channels, samples)` tensor and returns logits. `load_legacy` in the attached verifier loads it for local CPU research. An initialized Braindecode `EEGClassifier` consumed the STEW model directly. The original constructor sends three fixed coordinate tables to CUDA. The verifier redirects only those transfers during construction. Preserve the archived channel order when using those weights. [Loader and verification](verify_legacy.py) · [October forward](https://github.com/Emotiv/EEG-X/blob/be72d069/Models/EEG_X.py#L115)
- **For current-source experiments**, the attached adapter resolves `chs_info` names once, stores the IDs as a device-aware buffer, and delegates logits and pooled features to Emotiv. A study can use standard `EEGClassifier.fit` with preprocessed float32 arrays. For raw recordings the upstream pipeline takes volts, retains the native reference, filters at 0.5–45 Hz, resamples to 128 Hz, applies scikit-learn's `StandardScaler` separately to each channel over the recording and clips to ±15. Processed-release inputs preserve the supplied values. Pass dimensionless standardized arrays directly to the estimator. Braindecode's direct MNE Epochs input path converts EEG to microvolts. [Adapter](adapter.py) · [Upstream preprocessing](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/data/preprocessing.py) · [Braindecode data handling](https://github.com/braindecode/braindecode/blob/13c643c1/braindecode/eegneuralnet.py#L355)
- **For a native current-source port**, Braindecode's `PatchTokenizer` with `output_order="patch_channel"` and `on_non_divisible="error"` reproduces the patch order. Its `sinusoidal_positional_encoding` reproduces the temporal features. The shared `MultiHeadAttention` works with parameter-free per-head Q/K RMSNorm at epsilon `1e-6`. `FeedForwardBlock` matches with hidden dropout 0 and output dropout 0.1. Keep EEG-X's scalar gains initialized at `1e-8`, its residual dropout and its post-residual RMSNorm. The source computes RMSNorm in FP32. The fixed XYZ encoding needs the full vocabulary frame. A default MNE 10-05 montage covers 144 of the 400 canonical names. A downstream classifier only needs the encoder and head. [Component checks](test_adapter.py) · [Shared attention](https://github.com/braindecode/braindecode/blob/13c643c1/braindecode/modules/attention.py#L999) · [Reference residual](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/model/attention.py#L114) · [Physical coordinates](https://github.com/Emotiv/EEG-X/blob/435d5c89/eegx/model/position.py#L21)

A first native PR could contain one `EEGX(EEGModuleMixin, nn.Module)` for the selected revision. Its constructor would take the ordered montage, and its forward path would expose pooled features and classification logits. The integration points are the model export, registry test cases, summary row, API entry and model contract tests. The local study can already use the adapter with the existing estimator, optimizer and scoring code. [Model registry](https://github.com/braindecode/braindecode/blob/13c643c1/braindecode/models/util.py) · [Model exports](https://github.com/braindecode/braindecode/blob/13c643c1/braindecode/models/__init__.py) · [Model contract](https://github.com/braindecode/braindecode/blob/13c643c1/test/unit_tests/models/test_model_contract.py)

For a training run with the December source, supply `X_train` as preprocessed `(window, channel, sample)` float32 arrays. The channel order in `info` must match the arrays.

```python
from adapter import EEGX
from braindecode import EEGClassifier

net = EEGClassifier(EEGX, module__chs_info=info["chs"], module__sfreq=128)
net.fit(X_train, y_train)
```

## What ran

- **Historical weights.** Six checkpoints each loaded all 194 state entries strictly. On seeded synthetic input, batching the original per-electrode STFT as `unfold` plus a single `torch.fft.rfft` gave a maximum absolute logit difference of `5.96e-7`. Across the input and all 80 active parameter gradients, the maximum difference was `2.21e-6`. On the first two windows of the public MONSTER STEW release, the archived STEW classifier gave logit and input-gradient differences of `4.77e-7` and `9.31e-9`. These windows exercised inference. Each MONSTER test fold has 7,128 windows, while the archived STEW log has 5,346. The raw-recording replay above recovers the 5,346-window score with the historical checkpoint. [Verifier](verify_legacy.py) · [STEW data](https://huggingface.co/datasets/monster-monash/STEW/tree/923edf62979de38b907b2c2ad684e3b734126bee)
- **Timing.** On one Apple M4 Pro CPU thread, with 16 × 14 × 256 float32 inputs, the legacy tokenizer's median fell from 0.338 to 0.172 ms. Whole-model inference took 7.281 and 7.101 ms respectively. The measurements used `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=1)` in inference mode.
- **Current source.** All ten local checks passed on PyTorch 2.6.0, 2.10.0 and 2.15.0. With shared seeded random weights the adapter reproduced pooled features, logits, input gradients and every trainable parameter gradient exactly at 32, 256, 512 and 1,280 samples. The component tests also checked the full XYZ table, electrode reordering and aliases, partial-patch rejection and isolated attention/MLP gradients in training and evaluation modes. One epoch through Braindecode completed two optimizer batches and returned probabilities. The selected upstream CPU tests passed 44 cases on 2.10.0. Ten CUDA/Triton cases were excluded on this machine. [Tests](test_adapter.py)

## Reproduce locally

The two CSV files contain the test labels, decisions and positive-class probabilities. Score them from this directory with NumPy and scikit-learn. STEW uses the historical in-domain classifier. Crowdsourced uses the fitted TUAB transfer classifier on the public EEG2Rep split.

```python
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

for name in ("stew-checkpoint-replay", "crowd-original-fit"):
    rows = np.genfromtxt(Path("release") / f"{name}.csv", names=True, delimiter=",")
    y, pred, p = (rows[key] for key in ("y", "prediction", "probability"))
    print(
        name,
        confusion_matrix(y, pred).tolist(),
        f"balanced accuracy {balanced_accuracy_score(y, pred):.4%}",
        f"AUROC {roc_auc_score(y, p):.4%}",
    )
```

### Independent score comparisons

The Linux release replay used PyTorch 2.10.0 on CPU. The native NeuralBench runs on macOS used PyTorch 2.15.0. Both used Python 3.12, Lightning 2.6.6, torchmetrics 1.9.0, MNE 1.13.2 and scikit-learn 1.9.1. Run the following from the directory containing this report. The work directory stores downloads, exported graphs, NeuralBench caches and results. The classifiers load the exported graphs. The STEW input check also imports the December preprocessing function to verify the native filter and scaler.

```bash
audit_dir="$PWD"
export EEGX_RUN_DIR="$(mktemp -d)"
work="$EEGX_RUN_DIR"
git clone --filter=blob:none https://github.com/facebookresearch/neuroai.git "$work/neuroai"
git -C "$work/neuroai" switch --detach b1e4be06d8de920a043bd84a7428e2016f8a80c0
git init -q "$work/eegx-legacy"
git -C "$work/eegx-legacy" remote add origin https://github.com/Emotiv/EEG-X.git
git -C "$work/eegx-legacy" fetch --depth=1 origin be72d06914aeeba846ac2b47e0ab102b25acd89c
git -C "$work/eegx-legacy" switch --detach FETCH_HEAD
uv venv --python 3.12 "$work/venv"
source "$work/venv/bin/activate"
if [ "$(uname -s)" = Linux ]; then
    uv pip install --index-url https://download.pytorch.org/whl/cpu \
        'torch==2.10.0' 'torchaudio==2.10.0' 'torchvision==0.25.0'
else
    uv pip install 'torch==2.15.0'
fi
uv pip install "$work/neuroai"/{neuralfetch,neuralset,neuraltrain,neuralbench}-repo \
    'lightning==2.6.6' 'torchmetrics==1.9.0' 'mne==1.13.2' \
    'scikit-learn==1.9.1' 'moabb==1.7.2' 'eeg-positions==2.1.2' huggingface_hub gdown
mkdir -p "$work"/{results,data,cache,save,mne-config}
export NEURALBENCH_CONFIG="$work/config.json" _MNE_FAKE_HOME_DIR="$work/mne-config"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python - <<'PY'
import json, os
from pathlib import Path
work = Path(os.environ["EEGX_RUN_DIR"])
config = dict(USER="local", ENTITY_NAME="local", PROJECT_NAME="eegx", CLUSTER=None)
config.update({key.upper() + "_DIR": str(work / key) for key in ("data", "cache", "save")})
Path(os.environ["NEURALBENCH_CONFIG"]).write_text(json.dumps(config))
PY
(
    cd "$work/eegx-legacy"
    PYTHONPATH="$PWD" python "$audit_dir/verify_legacy.py"
    for task in stew dreamer crowd bci bci2s kalunga physio; do
        PYTHONPATH="$PWD" python "$audit_dir/export_legacy.py" "$task" "$work/$task.pt" || exit 1
    done
)
```

Download the pinned MONSTER releases and replay the public classifiers. The arousal release supplies the EEG for both DREAMER targets. The public Crowdsourced arrays contain both evaluated splits, which the runner selects by participant ID.

```bash
hf download monster-monash/STEW STEW_X.npy STEW_y.npy STEW_subject_id.csv test_indices_fold_0.txt \
    --repo-type dataset --revision 923edf62979de38b907b2c2ad684e3b734126bee --local-dir "$work/MONSTER-STEW"
hf download monster-monash/DREAMERA DREAMERA_X.npy DREAMERA_y.npy DREAMERA_metadata.npy test_indices_fold_0.txt \
    --repo-type dataset --revision 7a55408d8bbf01e8cdc437f73020a05ad6eff277 --local-dir "$work/MONSTER-DREAMERA"
hf download monster-monash/DREAMERV DREAMERV_y.npy test_indices_fold_0.txt \
    --repo-type dataset --revision 2bfd78c651ec808ebbb45c626677e741c8cc7d18 --local-dir "$work/MONSTER-DREAMERV"
hf download monster-monash/CrowdSourced CrowdSourced_X.npy CrowdSourced_y.npy CrowdSourced_subject_id.csv test_indices_fold_0.txt \
    --repo-type dataset --revision 18ab93f65e4151fe467ec87439b28cbeabeac77c --local-dir "$work/MONSTER-Crowd"
python "$audit_dir/replay_scores.py" "$work/stew.pt" "$work/MONSTER-STEW" "$work/results/replay-results.json"
python "$audit_dir/replay_scores.py" "$work/dreamer.pt" "$work/MONSTER-DREAMERA" \
    "$work/results/dreamer-results.json" --valence-dir "$work/MONSTER-DREAMERV"
python "$audit_dir/replay_scores.py" "$work/crowd.pt" "$work/MONSTER-Crowd" "$work/results/crowd-results.json"
```

The following commands repeat the Linux split, scoring and preprocessing controls. The release runner checks all three file digests before loading the arrays. The Crowdsourced script infers recording identities from the waveforms. The STEW script uses the published subject IDs and computes reference spectra on the 36 participants outside fold 0. [EEG2Rep download page](https://github.com/Navidfoumani/EEG2Rep#datasets)

```bash
gdown 'https://drive.google.com/uc?id=1F1hJ1tIiUzJ3mMXI9XZAR0CD0hrKAkOI' -O "$work/eeg2rep-Crowdsource.npy"
gdown 'https://drive.google.com/uc?id=1c86C1HynqDmkOA_80b2ERy-8Pofevm-O' -O "$work/eeg2rep-STEW.npy"
gdown 'https://drive.google.com/uc?id=1QaOojX7bcrWIS71mfUzgF0q2vIuXBmM-' -O "$work/eeg2rep-DREAMER.npy"
for task in crowd stew dreamer; do
    python "$audit_dir/release_replay.py" "$task" "$work" "$work/results" || exit 1
    python "$audit_dir/release_replay.py" "$task" "$work" "$work/results" --neuralbench || exit 1
done
python "$audit_dir/crowd_subjects.py" "$work" "$work/results/crowd-matched.json" --neuralbench
python "$audit_dir/input_checks.py" dreamer "$work/dreamer.pt" "$work" "$work/results/dreamer-inputs.json"
git clone --quiet https://github.com/g-a-varun/EEG-Mental-Workload-Analysis.git "$work/stew-native"
git -C "$work/stew-native" switch --detach 429df416032c925c5a5f53d225677031b442d082
git -C "$work/eegx-legacy" fetch --depth=1 origin 435d5c89b62d54ecff48e341fabcea0dcd5114c5
git -C "$work/eegx-legacy" worktree add --detach "$work/eegx-december" FETCH_HEAD
PYTHONPATH="$work/eegx-december" python "$audit_dir/input_checks.py" stew "$work/stew.pt" \
    "$work/MONSTER-STEW" "$work/results/stew-inputs.json" --raw-stew "$work/stew-native/Dataset" --stew-neuralbench
python "$audit_dir/stew_filter.py" "$work" "$work/stew-native/Dataset" "$work/results/stew-filter.json"
PYTHONPATH="$work/eegx-december" python "$audit_dir/stew_protocol.py" "$work" "$work/stew-native/Dataset" \
    "$work/eegx-december/data/manifest.json" "$work/results" "$work/results/stew-protocol.json"
PYTHONPATH="$work/eegx-december" python "$audit_dir/crowd_mechanisms.py" "$work" "$work/results/crowd-matched.json" \
    "$work/crowd-native" "$work/results/crowd-mechanisms.json"
PYTHONPATH="$work/eegx-december" python "$audit_dir/crowd_protocol.py" "$work" "$work/crowd-native" \
    "$work/eegx-december/data/manifest.json" "$work/results" "$work/results/crowd-protocol.json"
```

The historical entry point uses a separate Linux x86-64 environment. This run used the authors' Torch and scikit-learn versions with CPU kernels and NumPy 1.26.4. The archived requirements list NumPy 2.0.2. The shim redirects device transfers and captures the upstream confusion matrix. [CPU entry point](legacy_probe_cpu.py) · [Output with versions](release/crowd-upstream-cpu.json)

```bash
uv venv --python 3.9 "$work/legacy-cpu"
uv pip install --python "$work/legacy-cpu/bin/python" -f https://download.pytorch.org/whl/torch_stable.html \
    'torch==1.9.1+cpu' 'numpy==1.26.4' 'scipy==1.13.1' 'scikit-learn==1.5.2' \
    'pandas==1.4.2' 'linear-attention-transformer==0.19.1' 'local-attention==1.8.6'
(
    cd "$work/eegx-legacy"
    PYTHONPATH="$PWD" "$work/legacy-cpu/bin/python" "$audit_dir/legacy_probe_cpu.py" \
        "$work" "$work/results/crowd-upstream-cpu.json"
)
```

#### Rebuild the archived STEW result from raw EEG

The following commands use the same `work`, `audit_dir`, downloaded STEW recordings, exported graph and two Python environments as above. The 2025 preparation module imports `mne_icalabel` at import time. The October reader accepts the native whitespace-delimited files. The final step verifies the class probabilities through Braindecode and runs NeuralBench at two batch sizes.

```bash
git -C "$work/eegx-legacy" fetch --depth=1 origin 7d00629d9c1cc7652a669788c952ac1bd368c5b5
git -C "$work/eegx-legacy" worktree add --detach "$work/eegx-november" FETCH_HEAD
prep="$work/eegx-november/datasets/data_preparation"
stew_cache="$work/stew-audit-cache"
source_py="$work/legacy-cpu/bin/python"
bench_py="$work/venv/bin/python"
uv pip install --python "$bench_py" 'mne-icalabel==0.10.0' 'braindecode==2.1.0'
uv pip install --python "$source_py" 'tensorboard==2.11.2' 'protobuf==3.19.6' \
    'matplotlib==3.9.2' 'tabulate==0.8.9' 'tqdm==4.67.1' 'setuptools==80.10.2'
(
    cd "$work/eegx-legacy"
    export PYTHONPATH="$prep:$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
    "$bench_py" "$audit_dir/stew_checkpoint_replay.py" prepare "$stew_cache" \
        "$work/results/stew-seed42.json" --native "$work/stew-native/Dataset"
    "$source_py" "$audit_dir/stew_checkpoint_replay.py" upstream "$stew_cache" \
        "$work/results/stew-checkpoint-replay.json"
    "$bench_py" "$audit_dir/stew_checkpoint_replay.py" benchmark "$stew_cache" \
        "$work/results/stew-seed42-neuralbench.json" --graph "$work/stew.pt"
)
```

The filter comparison builds all 48 participants' windows. The search compares both class counts, loss and ranking metrics for every nine-person subset. The training controls use the same seed-42 subject partition, training RNG seed 1234, epoch-192 pretraining weights and saved RAdam state. Each full fit runs for ten epochs and selects the checkpoint with the lowest validation loss.

```bash
PYTHONPATH="$prep" "$bench_py" "$audit_dir/stew_source_filters.py" "$work" \
    "$work/stew-native/Dataset" "$stew_cache" "$work/results/stew-source-filters.json"
log="$work/eegx-legacy/Results_for_Paper/in-domain/STEW/EEG-X/EEG-X (STEW).txt"
"$bench_py" "$audit_dir/stew_archive_search.py" "$stew_cache" \
    "$work/results/stew-source-filters.json" "$log" "$work/results/stew-archive-search.json"
(
    cd "$work/eegx-legacy"
    export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
    "$source_py" "$audit_dir/stew_finetune_cpu.py" "$stew_cache" \
        "$work/results/stew-seed42.json" "$work/results/stew-seed42-finetune.json"
    "$source_py" "$audit_dir/stew_finetune_cpu.py" "$stew_cache" \
        "$work/results/stew-seed42.json" "$work/results/stew-seed42-finetune-head.json" --update-head
    "$source_py" "$audit_dir/stew_finetune_cpu.py" "$stew_cache" \
        "$work/results/stew-seed42.json" "$work/results/stew-seed42-finetune-writer.json" --writer-order
    "$source_py" "$audit_dir/stew_finetune_cpu.py" "$stew_cache" \
        "$work/results/stew-seed42.json" "$work/results/stew-seed42-finetune-zero-model.json" --clear-all-grads
    "$source_py" "$audit_dir/stew_finetune_cpu.py" "$stew_cache" \
        "$work/results/stew-seed42.json" "$work/results/stew-clipping.json" --trace-clipping
)
```

To repeat the one-batch November pretraining check, use the public EPOC cap file to build ICA targets on the complete low and high recordings for training subject 1. The check uses four windows from each recording. The historical CPU environment runs the model, and the preparation environment runs MNE and ICLabel.

```bash
archive="$work/eegx-legacy/Results_for_Paper/in-domain/STEW/EEG-X"
PYTHONPATH="$prep" "$bench_py" "$audit_dir/stew_pretraining_step.py" prepare \
    "$work/stew-native/Dataset" "$work/eegx-legacy/notebooks/Cap_locations/Standard-10-20-Cap14.locs" \
    "$stew_cache/pretraining-steps-sub01.npz"
(
    cd "$work/eegx-november"
    PYTHONPATH="$PWD" "$source_py" "$audit_dir/stew_pretraining_step.py" check \
        "$archive" "$stew_cache" "$work/results/stew-pretraining-source-november.json"
)
```

#### Reuse Emotiv's fitted Crowdsourced readout in NeuralBench

```bash
(
    cd "$work/eegx-legacy"
    export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
    "$source_py" "$audit_dir/legacy_probe_cpu.py" "$work" "$work/results/crowd-original-fit.json" \
        --readout "$work/results/crowd-original-fit.npz"
    "$bench_py" "$audit_dir/release_replay.py" crowd "$work" "$work/results" --neuralbench \
        --original-readout "$work/results/crowd-original-fit.npz"
    "$source_py" "$audit_dir/legacy_probe_cpu.py" "$work" "$work/results/crowd-control-TUABmodel_last.json" \
        --checkpoint Checkpoints/TUAB/TUABmodel_last.pth
    PYTHONPATH="$prep" "$bench_py" "$audit_dir/crowd_source_filter.py" prepare \
        "$work/crowd-native" "$work/results/crowd-mechanisms.json" "$work/crowd-rate-cache" --sampling-128
    "$source_py" "$audit_dir/crowd_source_filter.py" replay "$work/crowd-rate-cache" \
        "$work/results/crowd-matched.json" "$work/results/crowd-rate-pure.json" --pure
    "$source_py" "$audit_dir/crowd_source_filter.py" replay "$work/crowd-rate-cache" \
        "$work/results/crowd-matched.json" "$work/results/crowd-rate-pure-crossed.json" --pure --swap-test-reference
)
```

To score STEW in a standalone Python process with only PyTorch, NumPy and scikit-learn, use the same graph and public test indices.

```python
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

work = Path(os.environ["EEGX_RUN_DIR"])
data = work / "MONSTER-STEW"
index = np.loadtxt(data / "test_indices_fold_0.txt", dtype=int)
samples = np.load(data / "STEW_X.npy", mmap_mode="r")
labels = np.load(data / "STEW_y.npy")[index]
model = torch.jit.load(str(work / "stew.pt")).eval()
with torch.inference_mode():
    logits = torch.cat(
        [model(batch) for batch in torch.from_numpy(samples[index]).split(64)]
    )
print(f"{balanced_accuracy_score(labels, logits.argmax(1)):.2%}")  # 69.07%
```

For the native experiments, download BCI and Kalunga through NeuralBench. The Schalk study reads the six imagery EDFs per subject from the original PhysioNet ZIP. The transfer runner uses its pinned subject manifest for every task. The two PhysioNet label definitions use the same graph.

```bash
neuralbench eeg motor_imagery --dataset tangermann2012 --download
neuralbench eeg ssvep --dataset kalunga2016 --download
curl -fL --retry 2 https://physionet.org/static/published-projects/eegmmidb/eeg-motor-movementimagery-dataset-1.0.0.zip -o "$work/physionet.zip"
unzip -q "$work/physionet.zip" 'files/S???/S???R0[468].edf' 'files/S???/S???R1[024].edf' -d "$work"
mkdir -p "$work/data/Schalk2004Bci2000"
mv "$work/files" "$work/data/Schalk2004Bci2000/download"
curl -fsSL https://raw.githubusercontent.com/Emotiv/EEG-X/435d5c89b62d54ecff48e341fabcea0dcd5114c5/data/manifest.json -o "$work/manifest.json"
for task in kalunga bci bci2s physio physio_rest; do
    graph="${task%_rest}"
    python "$audit_dir/transfer_probe.py" "$task" "$work/$graph.pt" "$work/results" \
        --manifest "$work/manifest.json" || exit 1
done
for task in kalunga bci physio; do
    python "$audit_dir/transfer_probe.py" "$task" "$work/$task.pt" "$work/results" \
        --manifest "$work/manifest.json" --microvolts || exit 1
done
```

The pooling control uses the same checkpoint and train/test runner. The held-out-participant sweep uses the standardized Kalunga trial configuration saved by NeuralBench.

```bash
mkdir -p "$work/results/pooling"
for task in kalunga bci physio; do
    (cd "$work/eegx-legacy" && PYTHONPATH="$PWD" python "$audit_dir/export_legacy.py" \
        "$task" "$work/$task-electrodes.pt" --per-electrode) || exit 1
    python "$audit_dir/transfer_probe.py" "$task" "$work/$task-electrodes.pt" \
        "$work/results/pooling" --manifest "$work/manifest.json" || exit 1
done
kalunga_config=$(python - <<'PY'
import os
from pathlib import Path
import yaml
work = Path(os.environ["EEGX_RUN_DIR"])
for path in sorted((work / "save").rglob("config.yaml")):
    config = yaml.safe_load(path.read_text())
    model = config.get("brain_model_config", {})
    if (model.get("graph_path") == str(work / "kalunga.pt")
            and not model["permute_training_labels"]
            and config["data"]["neuro"]["scaler"] == "StandardScaler"):
        print(path)
        break
else:
    raise RuntimeError("Run the standardized Kalunga experiment first")
PY
)
python "$audit_dir/kalunga_splits.py" "$kalunga_config" "$work/kalunga.pt" "$work/results/pooling/kalunga-splits.json"
```

### Braindecode adapter and historical tokenizer checks

Use Python 3.12 with PyTorch and torchaudio 2.10.0, Braindecode at `13c643c1`, and the scientific Python dependencies from the two projects. The checks here used MNE 1.13.2 and scikit-learn 1.9.1. These commands start in the directory containing this report and its Python files.

```bash
audit_dir="$PWD"
git clone --filter=blob:none https://github.com/Emotiv/EEG-X.git eegx-reference
git -C eegx-reference switch --detach 435d5c89b62d54ecff48e341fabcea0dcd5114c5
git -C eegx-reference worktree add --detach ../eegx-legacy be72d06914aeeba846ac2b47e0ab102b25acd89c
PYTHONPATH="$audit_dir/eegx-reference" python -m pytest -c /dev/null -p no:cacheprovider -q test_adapter.py
(
    cd eegx-reference
    python -m pytest -q tests/test/{models,channels,position,normalization}.py \
        tests/test/pipeline/preprocessing.py \
        -k 'not unsupported_cuda_shapes and not cuda_rms and not cuda_fused'
)
(
    cd eegx-legacy
    PYTHONPATH="$PWD" python "$audit_dir/verify_legacy.py"
)
```

The local adapter imports the authors' checkout. Emotiv restricts code and pretrained models to research and academic use, and issue #1201 asks maintainers to settle restrictive terms before copying source or redistributing weights. A public Braindecode port should identify its reference revision and the rights attached to any redistributed assets. [Terms](https://github.com/Emotiv/EEG-X/blob/435d5c89/README.md#license-and-use) · [Issue requirements](https://github.com/braindecode/braindecode/issues/1201)
