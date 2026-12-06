---
license: apache-2.0
tags: [white-circle-halo-competition, sql, evaluation]
---

# gemmasql-26b-eval

120 GemmaSQL evaluation tasks from seeds 2000, 2001, and 2002 (40 per seed), with schemas, questions, reference SQL, and expected query outputs. Fresh uncontaminated tasks can be generated for any seed >= 3000 via `python -m competition.ft_sql.eval_suite --seeds <seed>`. Eval and fresh domains share no tables or columns with training, and 4 of 9 query types are strictly held out from training. White Circle Halo Competition, track `ft-gemma`.
