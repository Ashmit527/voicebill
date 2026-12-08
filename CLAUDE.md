# Project: Reliable voice billing for pharmacies with a learned safety layer

> Portfolio/resume project AND a vehicle for the user to LEARN the full ML engineering workflow.
> Work in phases, teach as we go (see "Learning mode"). Stop at the end of each phase for review.

## Problem
A pharmacist dictates a whole bill aloud in one natural sentence (several medicines with strengths and quantities, often in code-mixed Hindi-English). Speech recognition (ASR) makes errors on drug names, strengths and numbers (e.g. 250 mg vs 500 mg), and in a pharmacy a wrong medicine on a bill is serious. The microphone is always on, so it also hears casual talk, phone calls and advice to customers, which must not become bill entries. Customers also bring handwritten medicine lists. Confirming every item is too slow to be usable.

## Goals (all of these are part of the project)
1. ASR adaptation: reduce medicine-name errors via catalogue-aware prompting, re-ranking ASR alternatives against the drug catalogue, and parameter-efficient fine-tuning.
2. Learned safety layer: a small LLM policy, trained with SFT then RL, that decides IGNORE / COMMIT / LOOKUP / ASK and asks only when the risk justifies the interruption.
3. Agent orchestration with LangGraph and LangChain: the full inference pipeline as a LangGraph state graph, with LangChain tools.
4. Customer memory: past bills stored in a vector database, used by the agent through a retriever tool, measuring whether it reduces questions.
5. Handwritten-list reader: pretrained OCR or vision-language models read a handwritten medicine list, and the items go through the same safety-layer policy so unclear words get confirmed.
6. Efficient serving: serve the policy model with PagedAttention and KV-cache reuse, and benchmark memory, throughput and latency against a naive baseline.
7. Integration with the user's billing app through an API.
8. Portfolio polish: interactive demo, clean README with results, reproducible scripts.

## Decision formulation
- Input: one recording per dictation (or one handwritten list image), converted once to text with alternatives and confidences. The policy splits it into candidate items, each keeping the confidence of its own words.
- First decision: IGNORE the whole input (not an order) or accept it as an order.
- Then, for each item in turn: COMMIT it, LOOKUP the catalogue (or customer memory), or ASK a clarifying question. Finally FINALIZE.
- The policy only ever sees text (transcripts, confidences, catalogue matches, retrieved history, bill so far, conversation history).
- Reward, computed by code at the end of a session from the true bill:
  `R = R_correct * 1[bill exactly correct] - sum(w_e over errors) - lam_q*N_questions - lam_l*N_lookups - lam_f*N_false_triggers - lam_m*N_missed_orders`
  Severity weights w_e are per error type: wrong drug > wrong strength > wrong quantity (plus item-splitting errors). Lambdas are costs of acting. All live in config. lam_q will be swept to produce an accuracy-vs-questions curve.

## LangGraph / LangChain design
- The inference agent is a LangGraph StateGraph: nodes such as transcribe (or OCR) -> detect_order -> split_items -> decide_per_item (policy model) -> tools (catalogue lookup, customer-memory retriever, ask_user) -> finalize_bill. State holds the bill, pending items, history and confidences. ASK uses LangGraph's human-in-the-loop interrupt so the demo can pause for an answer.
- Catalogue lookup, customer-memory retrieval and OCR are LangChain tools; the vector database is used through a LangChain retriever.
- The trained policy model is plugged into the graph as the decision node, served by the efficient serving backend.
- RL training needs fast rollouts, so the training simulator may run the same node logic as plain Python rather than through LangGraph. Explain this trade-off to the user and keep the node logic shared so training and inference behave the same.

## Data (fully synthetic + public, no recording, no real shop data)
- Drug catalogue: a public Indian medicine dataset. More public datasets may be added as needed.
- Speech: text-to-speech. Scripts generate thousands of multi-item dictations (sampled from the catalogue) plus non-order speech (chatter, phone calls, and advice that names a medicine as hard negatives), with varied voices, speeds and, if possible, more than one TTS engine.
- Noise: public noise datasets (for example MUSAN, DEMAND, ESC-50, or freely licensed ambience), added at controlled SNR levels plus room reverberation. Check each licence.
- Handwriting: public handwriting datasets and/or synthetic handwritten lists rendered with handwriting fonts and augmentation. Check licences.
- Customer memory: synthetic customers with purchase histories.
- Optionally, public real Hindi speech (e.g. Common Voice Hindi, IndicVoices) to check ASR on real voices, if licences allow.
- Bank, built ONCE offline: run ASR (and OCR) on all generated inputs and store per item: true item, transcript, alternatives, confidence, correct or not, voice, TTS engine, noise source, SNR. Store as Parquet/CSV.

## Testing without real data
Hold out test-only voices, a test-only TTS engine if possible, test-only noise sources and harder SNR levels, and test-only handwriting styles. The README must state clearly that results are on synthetic data and that the synthetic-to-real gap is a known limitation.

## Simulator
A Gymnasium-style environment (reset/step). reset() picks a true bill and customer, draws matching inputs from the bank, and mixes in non-order inputs. step(action) executes the action: LOOKUP returns catalogue or memory results, ASK gets an answer from the true bill (optionally drawn through the bank so answers can be misheard), COMMIT updates the bill, IGNORE skips, FINALIZE scores the session. No ASR, TTS or OCR runs during RL. Splits by session, voice, engine, noise source and handwriting style.

## Training plan
- SFT of the policy LLM on trajectories from a rule-based teacher, mainly to teach the action format.
- RL: GRPO as the main method (same seeded session replayed G times, group-normalized advantages, KL to the SFT model), compared with DPO, PPO and SFT-only.
- Fallbacks: offline DPO on logged rollouts if online RL is unstable; a separate order detector before the policy if joint IGNORE learning fails.

## Baselines and evaluation
- Baselines: always-commit, always-ask, always-act, tuned confidence threshold, separate order detector + threshold, prompted LLM with no training (inside the same LangGraph), SFT only. Same tuning effort for baselines.
- ASR/OCR: WER/CER, medicine-name error rate, calibration (ECE, reliability diagram), after each adaptation step.
- Policy: item-splitting accuracy, item F1, exact-bill accuracy, harmful-error rate (wrong drug or strength on the bill), questions and lookups per bill, false-trigger rate, missed-order rate, effect of customer memory on questions.
- Serving: latency, throughput, peak memory, with and without PagedAttention/KV-cache reuse.
- Main figure: exact-bill accuracy vs questions per bill, several seeds, confidence intervals. Negative results reported honestly.

## App integration and deliverables
- A FastAPI service wrapping the LangGraph agent, which the user's billing app calls. Ask the user about their app's stack before designing the API.
- An interactive demo (Gradio or Streamlit): record/upload a dictation or a handwritten list image, see transcript, decisions, questions, and the final bill.
- Docker setup, reproducible scripts and configs, and a README with architecture diagram, results figures and limitations.

## About the user
Has done Andrew Ng's ML Specialization, CS229, CS230, CME 295 and 100 Days of Deep Learning. Knows LLM architecture and the theory of SFT, PPO, DPO, GRPO and TRPO, but this is their first time implementing them. Has not used LangChain or LangGraph and wants to learn them here. Interest is RL and NLP; little computer vision experience, so explain OCR/vision parts more carefully.

## Learning mode (important)
The user wants to learn the whole workflow, not just receive code.
- Before each new concept or tool (LangGraph state graphs, tools and retrievers, vector databases, LoRA, SFT, GRPO, DPO, PPO, PagedAttention, FastAPI, Docker, experiment tracking, testing), give a short explanation of what it is, why we need it here, and how it fits the pipeline.
- Build in small steps. After each step, explain the key lines of code and what to look for in the output.
- Regularly leave small, well-scoped parts for the user to implement themselves (a function, a test, a config), with hints, then review their code like a mentor.
- At the end of each phase, give 3 to 5 quick questions to check understanding, and suggest one optional exercise.
- Maintain `docs/learning-log.md`: per phase, the concepts covered, key decisions and why, mistakes hit and how fixed, and links to official docs to read.
- Teach the engineering workflow too: git branching and commits, virtual environments, config management, experiment tracking (recommend a tool), logging, unit tests, reproducibility, profiling, Docker, and how to write a strong README.
- If the user asks "why", go deeper; if they say "just do it", move faster.

## Working rules
- Work phase by phase. At the end of each phase, stop, summarize, run the learning check, and wait for the user.
- Models are NOT decided yet (ASR, TTS, OCR, LLM, embedding model, vector database, serving engine). When a phase needs one, shortlist open options, compare them on accuracy, licence and compute needs, recommend one, and wait for the user's decision. Keep choices in config.
- Start small: a tiny end-to-end run before scaling anything up.
- Ask before installing heavy dependencies or downloading large models or datasets, and check licences.
- Reproducibility: fixed seeds, saved splits, configs logged with every run.
- Tests for the reward function, simulator, bank builder, LangGraph nodes and the API.
- Keep data/ and model weights out of git; provide scripts to download or regenerate them.
- Commit after each working step with clear messages.

## Phases
0. Setup: environment, repo structure, config system, experiment tracking, README, learning log.
1. Catalogue + text generator for multi-item dictations, non-order speech and synthetic customers. Shortlist TTS, ASR, noise datasets.
2. Bank builder (TTS -> noise -> ASR -> per-item results) on a small sample; measure off-the-shelf ASR errors.
3. LangGraph agent skeleton with LangChain tools (catalogue lookup, ask_user) using a prompted LLM as the decision node; first end-to-end demo.
4. Simulator + reward function + rule-based baselines.
5. ASR adaptation (prompting, re-ranking, fine-tuning).
6. SFT of the policy with the rule-based teacher.
7. RL (GRPO, DPO, PPO), lam_q sweep, fallbacks; plug the trained policy into the LangGraph agent.
8. Customer memory: vector database + retriever tool, synthetic histories, evaluate effect on questions.
9. Handwritten-list reader: synthetic/public handwriting data, pretrained OCR/VLM, integrated as a graph input path; evaluate.
10. Efficient serving with PagedAttention and KV-cache reuse; benchmarks.
11. FastAPI service, Docker, integration with the user's billing app.
12. Full evaluation on held-out synthetic conditions, ablations, error analysis, demo polish, final README.

## Current status
Phase 0 in progress. See `docs/learning-log.md` for history.
