# Query Taxonomy Table

| query type | definition | diagnostic target | example query | expected challenge for style-only method | expected challenge for VLM-based method |
|---|---|---|---|---|---|
| compatible | The query matches the target world in visual style, character attributes, scene setting, and world rules. | Positive world compatibility | t1, t2, t3 | May confuse visually similar anime worlds. | Must verify both visual and semantic compatibility without over-rejecting. |
| style_mismatch | The target-world semantics are plausible, but the visual style is inconsistent. | Visual style compatibility | t4 | Should reject if style cues are inconsistent. | May accept based on semantic/world-card cues despite style mismatch. |
| attribute_mismatch | The style may be close, but clothing, weapons, body traits, or other character attributes conflict. | Character attribute compatibility | t5 | May accept due to similar style. | Must inspect fine-grained character attributes. |
| scene_mismatch | The character may be plausible, but the background or scene does not fit the target world. | Scene/world setting compatibility | t6 | May focus on the foreground character and ignore scene mismatch. | Must reason about background and setting consistency. |
| rule_mismatch | The image contains elements that violate basic fictional world rules. | World-rule compatibility | t7 | Cannot directly model fictional rules from style alone. | Must connect visible elements to world-rule constraints. |
| open_world | The query should not belong to any candidate world. | Unknown rejection | t8, t9, t10 | Nearest-neighbor style matching may force an incorrect world. | Must reject rather than always assign a candidate world. |
