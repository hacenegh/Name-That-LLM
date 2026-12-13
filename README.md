# Name That LLM – Identifying the model behind a text
My solution for the Kaggle Featured Code Competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm): given a short passage, identify which of **18 frontier language models** wrote it, among models from OpenAI, Google, Anthropic, Qwen, ZAI and Moonshot AI.
**Public leaderboard: 0.340 balanced accuracy.** Random guessing would score 0.056 (1 in 18), so the model attributes passages about 6 times better than chance, from writing style alone.
## The challenge
- **18 candidate models**, many of them close siblings: five OpenAI GPT versions, four Gemini models and five Claude models, plus Qwen, two GLM models and Kimi.
- **Train:** 2,699 passages answering 150 prompts, with one passage per model for each prompt.
- **Test:** about 4,000 hidden passages answering **prompts that never appear in train**. The notebook is re-run by Kaggle on the hidden set.
- Passages are 40 to 250 words long and cover philosophy, physics, mathematics, biology, computer science and creative prose.
- **Metric:** balanced accuracy, the average recall over the 18 models, so every model counts equally.
- **Constraints:** code competition, internet off, 9-hour limit, predictions written to `submission.parquet`.
## Approach
### 1. Learn style, not topic
Because test prompts are new, a model that learns topics would fail on the test set. Cross-validation is grouped by prompt (`StratifiedGroupKFold` on `prompt_id`), so every validation prompt is unseen, exactly like the real test.
### 2. Stylometric features
- **Character n-grams** (1 to 5 characters, case kept): dash and quote styles, punctuation habits, capitalisation, frequent word pieces.
- **Word n-grams** (1 to 3 words, with punctuation kept as tokens): favourite phrases and function words.
### 3. Two classifiers, blended
Each feature set has its own class-balanced logistic regression. Their predictions are blended in log-probability space, with the weight chosen by cross-validation.
### 4. One passage per model per prompt
Every prompt was answered once by each model, so two passages answering the same prompt cannot come from the same model. The test file has no prompt ids, so the notebook rebuilds the groups from content:
1. TF-IDF on content words, cosine distance, agglomerative clustering (average linkage), with the distance threshold tuned in cross-validation.
2. Within each group, the **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`) picks the model-to-passage assignment with the highest total log-probability, so that each model is used at most once.
This step is validated on the out-of-fold predictions, including a scenario where 30% of the passages are removed, since the test set does not contain every model for every prompt. It is only applied if it improves the cross-validation score.
### 5. Robust submission
The final models are trained on all 2,699 passages. If the post-processing fails, the plain predictions are used, and the submission is checked (unique ids, no missing values, only valid model names) before being written.
## Results
| Evaluation | Balanced accuracy |
|---|---|
| Public leaderboard | **0.340** |
| Random guessing (1 in 18) | 0.056 |
## What I learned
- **Validation must mimic the test.** With unseen prompts in the test set, a random split would let the model use topic words and give over-optimistic scores. Grouping by prompt gives an honest estimate.
- **Every model leaves fingerprints**, but short passages and very similar sibling models (several versions from the same lab) make exact attribution hard. A third of the passages are attributed to the exact right model among 18.
- **The structure of a dataset is information.** Knowing that each model answered each prompt once turns independent predictions into an assignment problem.
## Next steps
- Fine-tune a transformer (for example DeBERTa-v3) on the passages, attached to the notebook as an offline model, and blend it with the n-gram models.
- Predict the lab first, then the model within the lab (hierarchical classification).
- Add more stylometric features (sentence length distribution, function-word profiles) and calibrate the probabilities before the assignment step.
## How to run
The notebook runs on a Kaggle CPU session with the competition data attached and internet off, in about 15 to 30 minutes, and writes `submission.parquet`. It only uses pandas, NumPy, scikit-learn, SciPy and Matplotlib.
The notebook will be published here after the competition ends on January 13, 2027, in line with Kaggle's rules on sharing code during a competition.
## Tools
Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Kaggle Notebooks
