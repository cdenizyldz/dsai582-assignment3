# DSAI 582 - Assignment 3: Reinforcement Learning for a Tool-Using Agent

Can Deniz Yıldız - 2026705036

A Qwen/Qwen2.5-0.5B-Instruct agent answers questions about a fictional university by calling
`search(query)` and `read_record(id)` on a local database. Its LoRA parameters are trained with
REINFORCE and a moving-average reward baseline. Everything runs in one Python program.

Repository: https://github.com/cdenizyldz/dsai582-assignment3

## Results (20 test questions, greedy decoding, same settings before and after)

| | Run 1 (prompt v1) before | Run 1 after | Run 2 (prompt v2) before | Run 2 after |
| --- | --- | --- | --- | --- |
| Answer accuracy | 5% (1/20) | 0% (0/20) | 55% (11/20) | 95% (19/20) |
| Average tool calls per question | 3.85 | 0.00 | 1.80 | 2.80 |
| Invalid tool requests (% of requests) | 53.2% | 0.0% (no requests) | 13.9% | 7.1% |
| Average reward | -0.143 | 0.000 | 0.460 | 0.810 |

Run 1 and run 2 use the same program, database, questions, reward and hyperparameters. Only the
prompt differs: v1 has one worked example inside the system prompt, v2 has two worked examples as
real chat turns. The report explains both outcomes.

## How to run

```bash
pip install torch transformers peft matplotlib
python a3_rl_agent.py --selftest      # environment tests, no model needed
python a3_rl_agent.py --smoke         # 2 updates on 3 questions, about 2 minutes on a GPU
python a3_rl_agent.py --prompt v1     # run 1 (about 15 minutes on a Tesla T4)
python a3_rl_agent.py --prompt v2     # run 2 (about 55 minutes on a Tesla T4)
```

On Google Colab: open one of the notebooks in `notebooks/`, choose a GPU runtime, and run all cells.
Each notebook writes the program to disk and runs it.

## Tool-request format

Each assistant turn is one line; only the first line is read.

```text
CALL search("keywords")
CALL read_record("ID")
ANSWER: <short answer>
```

A request is invalid if it matches none of these forms, if the search has no usable keyword, or if
the record ID does not exist. Invalid requests count toward the limit of four tool calls and cost
0.05 like any other call. Reward: +1 for a correct answer, 0 otherwise, minus 0.05 per tool call.

## Files

| Path | Content |
| --- | --- |
| `DSAI582_Assignment3_Report.pdf` | The report |
| `a3_rl_agent.py` | The whole program: database (seed = student ID), tools, questions, evaluation, REINFORCE, reporting |
| `notebooks/` | The two Colab notebooks that produced run 1 and run 2 |
| `runs/run1_prompt_v1/`, `runs/run2_prompt_v2/` | Outputs of each run, listed below |

Inside each run folder:

| File | Content |
| --- | --- |
| `a3_rl_agent.py` | The program exactly as it ran for that run |
| `config.json` | Hyperparameters, library versions, training time |
| `database.json`, `questions.json` | The 25 records; the 30 training and 20 test questions with reference answers |
| `eval_before.json`, `eval_after.json` | Metrics and full transcripts on the test questions |
| `eval_train_before.json`, `eval_train_after.json` | The same on the training questions (run 2 only) |
| `train_log.jsonl`, `train_log.csv` | One row per optimizer update |
| `training_curve.png` | Reward, sampled accuracy and tool use over the 100 updates |
| `final_adapter/` | The LoRA adapter after 100 updates |
| `results.md` | Summary table and example interactions written by the program |

The top-level `a3_rl_agent.py` is the exact file that produced run 2. Run 1 was produced by the
earlier version kept in `runs/run1_prompt_v1/`; `--prompt v1` in the top-level file uses the same
prompt, tools, parser, reward and questions, and additionally evaluates the training questions.

## Environment

Tesla T4 on Google Colab, torch 2.14.1+cu130, transformers 5.24.0, peft 0.22.0. GPU arithmetic is
not bit-reproducible, so a rerun can differ slightly in individual episodes.
