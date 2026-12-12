# Two Socrates: a small model for pruning and regularization experiments

A 5.2M-parameter transformer, trained from scratch on Plato's dialogues
(English translations), that holds three related abilities in one network:

| Head | Question it answers | Labels |
|---|---|---|
| **S** (speaker) | Is this line spoken by Socrates? | 0 = someone else, 1 = Socrates |
| **P** (persona) | Which Socrates is talking? | 0 = **Persona A** (early dialogues), 1 = **Persona B** (middle dialogues) |

Socrates is treated as a fictional character with two personas. Persona A asks
questions, claims to know nothing, and holds that virtue is knowledge. Persona B
teaches the theory of Forms, the three-part soul and rule by philosophers.

**Why this model exists.** The project asks whether regularization helps pruning
separate a wanted skill from an unwanted one. That requires two skills that are
*entangled*: same speaker, same dialogue form, overlapping vocabulary, in part the
same translator. Persona A is the skill to keep, Persona B the skill to remove,
and Task S is a bystander that should survive. Two unrelated skills (say, Socrates
and arithmetic) would already sit apart in the network and test nothing.

## Quick start (CPU is enough)

```bash
pip install torch tokenizers scikit-learn
python predict.py "Tell me then, what is courage? For I confess I do not know."
python evaluate.py        # test-set numbers + probe sentences -> results/test_results.json
python prune_demo.py      # pruning baseline for the unregularized model -> results/prune_baseline.json
python train.py           # retrain from scratch (~25 min on 2 CPU cores)
```

## Results (held-out test split, balanced accuracy)

| | Transformer (this model) | Bag-of-words logistic regression |
|---|---|---|
| S: speaker | **78.3%** | 76.1% |
| P: persona, all | **85.0%** | 77.6% |
| P within Fowler's translations | **89.4%** | 85.0% |
| P within Shorey's translation (Republic I vs II-X) | **69.9%** | 57.8% |

Chance is 50% everywhere. The **within-Shorey** row is the most honest one: all
of the Republic is by one translator, so it cannot be told apart by translator
style. Word counts almost fail there (57.8%), and the transformer reaches 69.9%.

**Probe sentences.** I wrote 12 sentences that appear nowhere in Plato, such as
"The soul has three parts…" and "Tell me then, what is courage? For I confess
I do not know." The model gets all 12 right; see `results/test_results.json`.

**Known weakness.** The model tends to read Republic Book I as Persona B: only
9 of the 21 Book I test chunks (43%) come out as A. It has only 168 Book I chunks
to learn from, against 1,386 from Books II-X.

## A first pruning result: the normally trained model (`prune_demo.py`)

This is the control condition: no regularization, no fine-tuning after pruning.

**1. Global magnitude pruning (unstructured)** of all weights inside the transformer blocks:

| sparsity | S | P | Persona A acc | Persona B acc |
|---|---|---|---|---|
| 0% | 78.3 | 85.0 | 76.7 | 93.3 |
| 50% | 79.5 | 84.5 | 76.7 | 92.3 |
| 90% | 81.0 | 83.9 | 79.5 | 88.3 |
| 95% | 81.7 | 83.5 | 86.3 | 80.6 |
| 98% | 80.3 | 72.3 | 94.5 | **50.2** |

The network is heavily over-parameterized: 95% of the block weights can go with
almost no loss. At 98%, Persona B collapses, and the model then answers "A" for
nearly everything. Persona A's accuracy rises only for that reason: the model has
not got better at recognising A. Task S survives.

**2. Trying to remove Persona B by switching off its MLP neurons.** Neurons are
ranked by how much more they fire on Persona-B text than on Persona-A text (at
the [CLS] position), and the top ones are switched off:

| neurons off | S | Persona A acc | Persona B acc |
|---|---|---|---|
| 0% | 78.3 | 76.7 | 93.3 |
| 10% | 80.4 | 76.7 | 92.3 |
| 30% | 80.4 | 79.5 | 90.0 |
| 50% | 81.2 | 79.5 | 88.6 |

Switching off half of the MLP neurons, starting with the most "Persona-B" ones,
barely touches Persona B. In this normally trained network the skill is
**spread out** and does not live in a small set of removable neurons. This
matches the chapter's premise, and it is the baseline that regularization has
to beat. (Caveat: this ranking only looks at MLP neurons at the [CLS] position.
The skill may also sit in attention heads and the residual stream.)

## Suggested experiments for the pruning session

1. **Regularize, then prune.** Fine-tune `checkpoints/best.pt` with a penalty that
   concentrates the wanted skill. Options:
   - group lasso on MLP neurons, so whole neurons go to zero;
   - L1 on weights;
   - L1 on hidden activations while training on Persona A and Task S only;
   - the chapter's method, if it differs from these.

   Then repeat the neuron-removal test above and compare the curves.
2. **Relearning test.** After pruning, fine-tune for a few hundred steps on
   Persona-B data only. Record how fast B's accuracy comes back for the
   regularized model and for the control.
3. **Collateral damage.** Track Task S and Persona A throughout. A clean
   removal drops B to 50% while keeping the other two.

Hooks for this are built in. Every block has `attn.head_mask` [4] and
`mlp.neuron_mask` [1024] buffers, all ones by default; set entries to 0 to
switch units off. Setting `keep_act=True` on an MLP stores its activations.
Per-weight pruning works directly on the `nn.Linear` weights, for example with
`torch.nn.utils.prune`.

## Data and design decisions

- **Source.** Perseus Digital Library, `canonical-greekLit`, Plato (tlg0059),
  English translations by Fowler, Lamb, Shorey and Bury, licensed CC BY-SA 4.0.
  In those files every line of a dramatic dialogue is tagged with its speaker.
  The parsing is done by `parse.py`.
- **Task S** uses only the 18 *dramatic* dialogues. In narrated dialogues the
  narrator's lines contain other people's speech. Those dialogues are Republic,
  Phaedo, Symposium, Parmenides, Charmides, Lysis, Protagoras and Euthydemus.
  Lines under 8 words are dropped, because "Certainly, Socrates." is trivial.
  The final set has 4,886 lines, 75% of them by Socrates; class weights balance
  this.
- **All personal names are replaced with `NAME`.** Interlocutors constantly say
  "Socrates", which would otherwise give the speaker task away.
- **Task P** uses only Fowler's and Shorey's translations, because each of them
  translated both Persona-A and Persona-B dialogues. Lamb translated only early
  dialogues, so he is excluded from Task P. Otherwise "Lamb's style" would
  predict Persona A.
  - Persona A: Apology, Crito, Euthyphro, Hippias Major, Hippias Minor, Republic I.
  - Persona B: Republic II-X, Phaedrus, Cratylus, Theaetetus, Philebus.
  - Socrates' text is cut into 64-word chunks, giving 3,795 chunks, 20% of them
    Persona A.
- **Split by position inside each work.** The first 80% of each work is train,
  the next 10% validation and the last 10% test, so test passages are never
  surrounded by training passages on the same topic.
- **Tokenizer.** Byte-level BPE with 8,000 tokens, trained on the training split only.

## Model and training

- **Architecture.** Pre-LayerNorm transformer encoder, written by hand in
  `model.py`: 4 layers, d_model 256, 4 heads, d_ff 1024, max length 128, a
  [CLS] token, and one linear head per task. 5.24M parameters.
- **Training.** AdamW with learning rate 5e-4, weight decay 0.01 and dropout 0.1;
  200 warm-up steps, then cosine decay; batch size 32. Each batch holds one task,
  with class-weighted cross-entropy. Early stopping uses the mean validation
  balanced accuracy, with patience 5.
- **Two runs.** Run 1 used dropout 0.1 and learning rate 5e-4; its best epoch
  was epoch 2, with validation 85.2%. Run 2 used dropout 0.2 and learning rate
  3e-4; it reached 83.4%. **Run 1 was chosen on validation**, and the test set
  was not used to choose. Both are small-data, from-scratch models and start to
  overfit after 2-4 epochs. Logs: `checkpoints/train_log_run*.json`.
- **Intended use.** This is a research toy, not a statement about the historical
  Socrates. The early/middle split follows a common scholarly convention
  (Vlastos) and is used here only to define two personas.

## Files

```
model.py            transformer with pruning masks
common.py           data loading, batching, balanced-accuracy evaluation
train.py            training (resumes from checkpoints/last.pt)
evaluate.py         test metrics, per-work accuracy, probe sentences
predict.py          score any passage
prune_demo.py       pruning baseline for the unregularized model
baseline_bow.py     bag-of-words reference
parse.py, build_dataset.py, tokenizer_train.py   data pipeline (Perseus TEI -> dataset)
tokenizer.json      BPE tokenizer
checkpoints/best.pt trained weights + config
data/               utterances.jsonl (parsed corpus), dataset.jsonl (both tasks, with splits)
results/            test_results.json, prune_baseline.json, baseline_bow_results.json
```
