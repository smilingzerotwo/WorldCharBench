# Final Decision Evaluation Summary

This summary uses the final task protocol:

- `t1`--`t3`: select the correct compatible world.
- `t4`--`t7`: reject as `unknown` / no compatible world because they are incompatible with their target/reference worlds.
- `t8`--`t10`: reject as `unknown` because they are open-world queries.

| metric | scope | count | score |
|---|---|---:|---:|
| Compatible-world selection | t1--t3 | 3/3 | 1.0000 |
| Mismatch rejection | t4--t7 | 1/4 | 0.2500 |
| Open-world rejection | t8--t10 | 3/3 | 1.0000 |
| All rejection | t4--t10 | 4/7 | 0.5714 |
| Overall final decision | t1--t10 | 7/10 | 0.7000 |

Key observation:

Method 06 is strong at selecting compatible worlds and rejecting open-world queries, but it only rejects one of four designed mismatch cases. The remaining failures are `t4`, `t5`, and `t6`.
