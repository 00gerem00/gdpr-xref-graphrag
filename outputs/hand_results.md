# Results on the final answers, graded by hand

Gemma 4 E4B, reasoning on; 39 questions, 117 answers, conditions closed, V-rr15, G-rr15; context of 15 chunks. Graded by hand, blind to the condition. Required parts: those not judged on contradiction. Outcome ordered Correct, Partial, then Incorrect and No conclusion tied.

## 0. Retrieval of the final configuration

G-rr15 against V-rr15, per question. Recall: mean over questions (%); links covered: total over questions, of 52; complete context: questions. Better, equal, worse: questions where the second is higher, equal, lower. Exact two-sided sign test over the questions that differ (for complete context, the exact McNemar test); two-sided paired permutation test of the mean difference (exact, over all sign assignments), in points for recall, in links for links covered. 95% percentile bootstrap interval (R = 10,000, seed 20261110), in points for recall and as a total over the questions for links covered and complete context. The configuration was chosen after measuring variants on these questions, so the differences are likely to be optimistic and the tests do not correct for that choice.

### G-rr15 against V-rr15

| Measure | V-rr15 | G-rr15 | Better | Equal | Worse | Sign test p | Mean difference | Permutation p | Interval (95%) |
|---|---|---|---|---|---|---|---|---|---|
| Recall, partial-match | 60.9 | 71.4 | 9 | 29 | 1 | 0.021 | +10.47 | 0.0039 | +4.1 to +17.3 |
| Recall, full-match | 60.9 | 68.8 | 7 | 31 | 1 | 0.070 | +7.91 | 0.0156 | +2.6 to +14.3 |
| Links covered, partial-match | 19 | 26 | 8 | 30 | 1 | 0.039 | +0.18 | 0.0391 | +2.0 to +13.0 |
| Links covered, full-match | 19 | 25 | 7 | 31 | 1 | 0.070 | +0.15 | 0.0703 | +1.0 to +11.0 |
| Complete context, partial-match | 11 | 19 | 8 | 31 | 0 | 0.008 |  |  | +3.0 to +13.0 |
| Complete context, full-match | 11 | 18 | 7 | 32 | 0 | 0.016 |  |  | +3.0 to +12.0 |

## 0b. Where the gold units lie

Each gold unit of each question, by where the contexts hold it: among the first 10 chunks, which the two contexts share; otherwise in the last 5 positions of both, of V-rr15 only, of G-rr15 only, or of neither. Under the partial-match rule (any chunk under the unit) and the full-match rule (every chunk under the unit). Descriptive only.

### Gold units by where they lie

| Rule | first 10 | both | V-rr15 only | G-rr15 only | neither | Total |
|---|---|---|---|---|---|---|
| partial-match | 54 | 2 | 1 | 9 | 27 | 93 |
| full-match | 54 | 2 | 1 | 7 | 29 | 93 |

### Gold units outside the first 10, per question

| Question | Partial-match | Full-match |
|---|---|---|
| Q001 | Art. 21(1): neither; Art. 6(1)(f): neither | Art. 21(1): neither; Art. 6(1)(f): neither |
| Q002 | Art. 89(1): G-rr15 only | Art. 89(1): G-rr15 only |
| Q003 | Art. 12(1): G-rr15 only | Art. 12(1): G-rr15 only |
| Q005 | Art. 12(1): neither | Art. 12(1): neither |
| Q006 | Art. 9(2)(h): neither; Art. 6(1)(f): neither | Art. 9(2)(h): neither; Art. 6(1)(f): neither |
| Q007 | Art. 13(2)(d): neither | Art. 13(2)(d): neither |
| Q009 | Art. 11(2): both; Art. 11(1): neither | Art. 11(2): both; Art. 11(1): neither |
| Q011 | Art. 12(5): G-rr15 only | Art. 12(5): neither |
| Q012 | Art. 13(1)(e): V-rr15 only; Art. 13(2)(a): neither | Art. 13(1)(e): V-rr15 only; Art. 13(2)(a): neither |
| Q014 | Art. 6(1)(f): G-rr15 only | Art. 6(1)(f): G-rr15 only |
| Q016 | Art. 9(1): neither; Art. 9(2)(a): neither | Art. 9(1): neither; Art. 9(2)(a): neither |
| Q018 | Art. 48: G-rr15 only | Art. 48: G-rr15 only |
| Q019 | Art. 14(1): neither; Art. 14(2): neither | Art. 14(1): neither; Art. 14(2): neither |
| Q020 | Art. 7(3): neither; Art. 6(1)(b): neither | Art. 7(3): neither; Art. 6(1)(b): neither |
| Q022 | Art. 21(1): neither; Art. 12(4): neither | Art. 21(1): neither; Art. 12(4): neither |
| Q023 | Art. 12(1): neither | Art. 12(1): neither |
| Q025 | Art. 5(1)(c): neither | Art. 5(1)(c): neither |
| Q026 | Art. 5(1)(c): neither; Art. 6(1)(b): neither | Art. 5(1)(c): neither; Art. 6(1)(b): neither |
| Q027 | Art. 6(1)(c): neither; Art. 6(3): G-rr15 only | Art. 6(1)(c): neither; Art. 6(3): neither |
| Q028 | Art. 10: neither | Art. 10: neither |
| Q029 | Art. 3(2)(b): neither | Art. 3(2)(b): neither |
| Q031 | Art. 58(2)(g): G-rr15 only | Art. 58(2)(g): G-rr15 only |
| Q032 | Art. 13(1)(d): G-rr15 only | Art. 13(1)(d): G-rr15 only |
| Q034 | Art. 9(3): neither | Art. 9(3): neither |
| Q035 | Art. 27(2)(a): G-rr15 only | Art. 27(2)(a): G-rr15 only |
| Q036 | Art. 29: neither | Art. 29: neither |
| Q038 | Art. 34(3)(c): neither | Art. 34(3)(c): neither |
| Q039 | Art. 30(5): both | Art. 30(5): both |
| Q040 | Art. 55(1): neither | Art. 55(1): neither |

## 0c. Links covered, by type and direction

A link is covered when every gold unit at both its ends is in the context (partial-match rule). Descriptive only: the groups are small.

### Links covered by type and direction

| Type | Direction | Links | Covered, V-rr15 | Covered, G-rr15 | G-rr15 only | V-rr15 only |
|---|---|---|---|---|---|---|
| explicit | forward | 16 | 7 | 10 | 3 | 0 |
| explicit | reverse | 8 | 2 | 4 | 2 | 0 |
| internal | forward | 6 | 2 | 2 | 1 | 1 |
| internal | reverse | 12 | 7 | 8 | 1 | 0 |
| implicit | none | 10 | 1 | 2 | 1 | 0 |
| all |  | 52 | 19 | 26 | 8 | 1 |

### 1. Per condition

| Condition | Correct | Partial | Incorrect | No conclusion | Required parts stated, mean (%) | Parts contradicted | Erroneous claim (n, %) |
|---|---|---|---|---|---|---|---|
| closed | 1 | 21 | 17 | 0 | 37.8 | 13 | 11 (28.2) |
| V-rr15 | 5 | 18 | 16 | 0 | 37.3 | 20 | 13 (33.3) |
| G-rr15 | 4 | 18 | 17 | 0 | 35.6 | 10 | 11 (28.2) |

### 1b. Where the contradicted parts are

| Condition | Parts contradicted | Questions with one or more | Most in one question | Questions (parts contradicted) |
|---|---|---|---|---|
| closed | 13 | 10 | 2 | Q024 (2), Q028 (2), Q039 (2), Q016 (1), Q018 (1), Q027 (1), Q029 (1), Q030 (1), Q033 (1), Q034 (1) |
| V-rr15 | 20 | 13 | 3 | Q023 (3), Q037 (3), Q009 (2), Q011 (2), Q027 (2), Q001 (1), Q020 (1), Q025 (1), Q028 (1), Q030 (1), Q033 (1), Q034 (1), Q039 (1) |
| G-rr15 | 10 | 8 | 2 | Q011 (2), Q027 (2), Q015 (1), Q023 (1), Q028 (1), Q030 (1), Q034 (1), Q038 (1) |

## 2. Paired comparisons per question

Exact two-sided sign test over the questions whose outcome differs; two-sided paired permutation test of the mean difference in the share of required parts stated (exact, over all sign assignments); for the erroneous claims, the exact sign test over the questions on which one condition only has one (the exact McNemar test); 95% percentile bootstrap intervals of the mean differences (R = 10,000, seed 20261110), in points for the share and as a total over the questions for the erroneous claims. No correction for the number of tests; with 39 questions the tests have little power.

### Second against first

| Comparison | Better | Equal | Worse | Sign test p | Share higher/equal/lower | Required parts stated, mean difference (points) | Permutation p | Interval (95%, points) | Erroneous claim, first only | Erroneous claim, second only | Erroneous claim, sign test p | Erroneous claim, difference (answers) | Interval (95%, answers) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G-rr15 against V-rr15 | 4 | 28 | 7 | 0.549 | 8/17/14 | -1.7 | 0.7710 | -12.0 to +8.8 | 5 | 3 | 0.727 | -2 | -8.0 to +3.0 |
| V-rr15 against closed | 9 | 26 | 4 | 0.267 | 13/15/11 | -0.5 | 0.9298 | -11.2 to +9.7 | 5 | 7 | 0.774 | +2 | -5.0 to +9.0 |
| G-rr15 against closed | 7 | 27 | 5 | 0.774 | 11/16/12 | -2.2 | 0.7626 | -15.3 to +11.3 | 6 | 6 | 1.000 | +0 | -7.0 to +7.0 |

## 3. Per part

Descriptive: the parts of one question are not independent. Required parts only for stated; every part for contradicted.

### Required parts, second against first

| Comparison | Required parts | Stated in both | First only | Second only | Neither | Contradicted, first | Contradicted, second |
|---|---|---|---|---|---|---|---|
| G-rr15 against V-rr15 | 137 | 35 | 16 | 13 | 73 | 20 | 10 |
| V-rr15 against closed | 137 | 35 | 19 | 16 | 67 | 13 | 20 |
| G-rr15 against closed | 137 | 29 | 25 | 19 | 64 | 13 | 10 |

## 4. G-rr15 against V-rr15, by what the contexts hold

Descriptive only. Gold units matched to the context under the partial-match rule.

### G-rr15 against V-rr15

| Questions where | n | Better | Equal | Worse | Required parts stated, mean difference (points) | Questions |
|---|---|---|---|---|---|---|
| G-rr15 holds a gold unit V-rr15 lacks | 9 | 0 | 7 | 2 | -13.0 | Q002, Q003, Q011, Q014, Q018, Q027, Q031, Q032, Q035 |
| V-rr15 holds a gold unit G-rr15 lacks | 1 | 0 | 1 | 0 | +0.0 | Q012 |
| both | 0 |  |  |  |  |  |
| same gold units | 29 | 4 | 20 | 5 | +1.8 | Q001, Q005, Q006, Q007, Q008, Q009, Q010, Q013, Q015, Q016, Q017, Q019, Q020, Q021, Q022, Q023, Q024, Q025, Q026, Q028, Q029, Q030, Q033, Q034, Q036, Q037, Q038, Q039, Q040 |

### Chunks in which the two contexts differ, by set of questions

| Set | Questions | 0 differ | 1 differ | 2 differ | 3 differ | 4 differ | 5 differ | Questions (chunks) |
|---|---|---|---|---|---|---|---|---|
| only G-rr15 complete | 7 | 0 | 0 | 0 | 1 | 5 | 1 | Q002 (4), Q003 (4), Q014 (4), Q018 (5), Q031 (3), Q032 (4), Q035 (4) |
| same gold chunks | 29 | 0 | 0 | 1 | 5 | 12 | 11 | Q001 (5), Q005 (5), Q006 (5), Q007 (5), Q008 (4), Q009 (3), Q010 (4), Q013 (4), Q015 (5), Q016 (5), Q017 (4), Q019 (4), Q020 (4), Q021 (5), Q022 (4), Q023 (4), Q024 (3), Q025 (5), Q026 (3), Q028 (4), Q029 (5), Q030 (3), Q033 (2), Q034 (5), Q036 (4), Q037 (4), Q038 (5), Q039 (3), Q040 (4) |
| other | 3 | 0 | 0 | 0 | 2 | 1 | 0 | Q011 (3), Q012 (3), Q027 (4) |
| all | 39 | 0 | 0 | 1 | 8 | 18 | 12 |  |

## 5. Outcome by complete context

A context is complete when it holds every gold unit of the question: under the partial-match rule, or under the full-match rule, every chunk under each unit. Descriptive only.

### Outcome by complete context

| Condition | Rule | Complete | Questions | Correct | Partial | Incorrect | No conclusion | Required parts stated, mean (%) |
|---|---|---|---|---|---|---|---|---|
| V-rr15 | partial-match | yes | 11 | 1 | 5 | 5 | 0 | 33.5 |
| V-rr15 | partial-match | no | 28 | 4 | 13 | 11 | 0 | 38.8 |
| V-rr15 | full-match | yes | 11 | 1 | 5 | 5 | 0 | 33.5 |
| V-rr15 | full-match | no | 28 | 4 | 13 | 11 | 0 | 38.8 |
| G-rr15 | partial-match | yes | 19 | 3 | 9 | 7 | 0 | 43.3 |
| G-rr15 | partial-match | no | 20 | 1 | 9 | 10 | 0 | 28.2 |
| G-rr15 | full-match | yes | 18 | 3 | 9 | 6 | 0 | 45.7 |
| G-rr15 | full-match | no | 21 | 1 | 9 | 11 | 0 | 26.9 |

## 6. Per question

### Outcomes, shares and gold units in the context

| Question | Outcome closed | Outcome V-rr15 | Outcome G-rr15 | Stated % closed | Stated % V-rr15 | Stated % G-rr15 | Gold units V-rr15 | Gold units G-rr15 | Units in G-rr15 only |
|---|---|---|---|---|---|---|---|---|---|
| Q001 | Incorrect | Incorrect | Incorrect | 0.0 | 0.0 | 0.0 | 1/3 | 1/3 |  |
| Q002 | Partial | Partial | Partial | 66.7 | 33.3 | 66.7 | 1/2 | 2/2 | Art. 89(1) |
| Q003 | Partial | Partial | Partial | 60.0 | 60.0 | 80.0 | 1/2 | 2/2 | Art. 12(1) |
| Q005 | Incorrect | Incorrect | Incorrect | 0.0 | 0.0 | 0.0 | 2/3 | 2/3 |  |
| Q006 | Incorrect | Partial | Incorrect | 0.0 | 25.0 | 0.0 | 1/3 | 1/3 |  |
| Q007 | Partial | Partial | Partial | 75.0 | 75.0 | 25.0 | 2/3 | 2/3 |  |
| Q008 | Partial | Correct | Partial | 75.0 | 100.0 | 75.0 | 4/4 | 4/4 |  |
| Q009 | Incorrect | Incorrect | Partial | 0.0 | 0.0 | 66.7 | 2/3 | 2/3 |  |
| Q010 | Partial | Partial | Partial | 20.0 | 60.0 | 60.0 | 2/2 | 2/2 |  |
| Q011 | Partial | Incorrect | Incorrect | 75.0 | 25.0 | 0.0 | 1/2 | 2/2 | Art. 12(5) |
| Q012 | Partial | Partial | Partial | 66.7 | 66.7 | 66.7 | 3/4 | 2/4 |  |
| Q013 | Partial | Partial | Partial | 40.0 | 60.0 | 40.0 | 2/2 | 2/2 |  |
| Q014 | Incorrect | Partial | Incorrect | 0.0 | 25.0 | 0.0 | 1/2 | 2/2 | Art. 6(1)(f) |
| Q015 | Partial | Partial | Incorrect | 66.7 | 33.3 | 0.0 | 2/2 | 2/2 |  |
| Q016 | Incorrect | Partial | Partial | 75.0 | 50.0 | 25.0 | 0/2 | 0/2 |  |
| Q017 | Partial | Partial | Partial | 20.0 | 40.0 | 20.0 | 2/2 | 2/2 |  |
| Q018 | Incorrect | Correct | Incorrect | 50.0 | 100.0 | 0.0 | 1/2 | 2/2 | Art. 48 |
| Q019 | Partial | Partial | Partial | 40.0 | 40.0 | 40.0 | 0/2 | 0/2 |  |
| Q020 | Partial | Incorrect | Partial | 66.7 | 0.0 | 33.3 | 1/3 | 1/3 |  |
| Q021 | Partial | Partial | Partial | 50.0 | 25.0 | 75.0 | 2/2 | 2/2 |  |
| Q022 | Partial | Partial | Incorrect | 66.7 | 16.7 | 0.0 | 0/2 | 0/2 |  |
| Q023 | Correct | Incorrect | Incorrect | 100.0 | 0.0 | 0.0 | 2/3 | 2/3 |  |
| Q024 | Incorrect | Incorrect | Correct | 0.0 | 0.0 | 100.0 | 2/2 | 2/2 |  |
| Q025 | Partial | Incorrect | Incorrect | 50.0 | 25.0 | 0.0 | 1/2 | 1/2 |  |
| Q026 | Partial | Correct | Partial | 66.7 | 100.0 | 66.7 | 1/3 | 1/3 |  |
| Q027 | Incorrect | Incorrect | Incorrect | 0.0 | 0.0 | 0.0 | 0/2 | 1/2 | Art. 6(3) |
| Q028 | Incorrect | Incorrect | Incorrect | 0.0 | 0.0 | 0.0 | 1/2 | 1/2 |  |
| Q029 | Incorrect | Partial | Partial | 0.0 | 50.0 | 50.0 | 1/2 | 1/2 |  |
| Q030 | Incorrect | Incorrect | Incorrect | 33.3 | 0.0 | 0.0 | 2/2 | 2/2 |  |
| Q031 | Partial | Partial | Partial | 66.7 | 66.7 | 66.7 | 1/2 | 2/2 | Art. 58(2)(g) |
| Q032 | Partial | Partial | Partial | 60.0 | 60.0 | 40.0 | 1/2 | 2/2 | Art. 13(1)(d) |
| Q033 | Incorrect | Incorrect | Incorrect | 33.3 | 0.0 | 0.0 | 2/2 | 2/2 |  |
| Q034 | Incorrect | Incorrect | Incorrect | 0.0 | 0.0 | 0.0 | 1/2 | 1/2 |  |
| Q035 | Partial | Correct | Correct | 66.7 | 100.0 | 100.0 | 2/3 | 3/3 | Art. 27(2)(a) |
| Q036 | Partial | Partial | Partial | 33.3 | 66.7 | 66.7 | 2/3 | 2/3 |  |
| Q037 | Incorrect | Incorrect | Incorrect | 0.0 | 0.0 | 0.0 | 2/2 | 2/2 |  |
| Q038 | Incorrect | Incorrect | Incorrect | 0.0 | 0.0 | 25.0 | 1/2 | 1/2 |  |
| Q039 | Incorrect | Incorrect | Correct | 0.0 | 50.0 | 100.0 | 2/2 | 2/2 |  |
| Q040 | Partial | Correct | Correct | 50.0 | 100.0 | 100.0 | 2/3 | 2/3 |  |

## 7. Use of the links in the answers

Each link is mapped to the parts of the reference answer that express it (`link_parts.yaml`); a link is counted as used, as an operational indicator, when every part mapped to it is stated. The indicator records what the answer expresses, not whether the generator combined the two provisions in producing it. Parts judged on contradiction are never mapped. Links: 52; mapped: 49 (35 direct, 14 indirect); with no part mapped, left out: 3. A link is covered when both its ends are in the context (partial-match rule). The first table counts the direct links only, on which the comparisons are made. Descriptive only.

### Direct links used, and covered by the context

| Condition | Direct links | Used | Covered | Covered and used | Covered, not used | Used, not covered | Neither |
|---|---|---|---|---|---|---|---|
| closed | 35 | 6 |  |  |  |  |  |
| V-rr15 | 35 | 8 | 17 | 5 | 12 | 3 | 15 |
| G-rr15 | 35 | 10 | 24 | 9 | 15 | 1 | 10 |

### Direct links used, and covered by the context under the full-match rule

| Condition | Direct links | Used | Covered | Covered and used | Covered, not used | Used, not covered | Neither |
|---|---|---|---|---|---|---|---|
| closed | 35 | 6 |  |  |  |  |  |
| V-rr15 | 35 | 8 | 17 | 5 | 12 | 3 | 15 |
| G-rr15 | 35 | 10 | 23 | 9 | 14 | 1 | 11 |

Direct links covered by G-rr15 only under the full-match rule: 6, used by G-rr15: 2 (Q002 link 1, Q003 link 1, Q014 link 1, Q031 link 1, Q032 link 1, Q035 link 2).

Robustness: the same counts under other rules for a link to be used. In brackets, for V-rr15 and G-rr15, the links used among those covered, of the links covered. Both ends cited: the answer cites each end in PROVISIONS USED or OTHER PROVISIONS, a citation counting for an end only if every chunk it designates lies under that end (a citation of Art. 6(1) does not count for an end at Art. 6(1)(f)); citations that do not resolve to chunks of the graph: 2.

### Links used, by rule and by type

| Rule | Type | Links | closed | V-rr15 | G-rr15 |
|---|---|---|---|---|---|
| all parts stated | all types | 49 | 10 | 15 (6 of 19 covered) | 17 (9 of 26 covered) |
| all parts stated | explicit | 21 | 2 | 7 (4 of 9 covered) | 8 (6 of 14 covered) |
| all parts stated | implicit | 10 | 4 | 4 (0 of 1 covered) | 3 (0 of 2 covered) |
| all parts stated | internal | 18 | 4 | 4 (2 of 9 covered) | 6 (3 of 10 covered) |
| any part stated | all types | 49 | 21 | 25 (9 of 19 covered) | 23 (13 of 26 covered) |
| any part stated | explicit | 21 | 7 | 13 (5 of 9 covered) | 11 (8 of 14 covered) |
| any part stated | implicit | 10 | 5 | 5 (0 of 1 covered) | 3 (0 of 2 covered) |
| any part stated | internal | 18 | 9 | 7 (4 of 9 covered) | 9 (5 of 10 covered) |
| all parts stated, direct links only | all types | 35 | 6 | 8 (5 of 17 covered) | 10 (9 of 24 covered) |
| all parts stated, direct links only | explicit | 15 | 2 | 4 (4 of 8 covered) | 6 (6 of 12 covered) |
| all parts stated, direct links only | implicit | 5 | 2 | 2 (0 of 1 covered) | 1 (0 of 2 covered) |
| all parts stated, direct links only | internal | 15 | 2 | 2 (1 of 8 covered) | 3 (3 of 10 covered) |
| all parts stated and both ends cited | all types | 49 | 1 | 5 (5 of 19 covered) | 5 (5 of 26 covered) |
| all parts stated and both ends cited | explicit | 21 | 0 | 4 (4 of 9 covered) | 3 (3 of 14 covered) |
| all parts stated and both ends cited | implicit | 10 | 0 | 0 (0 of 1 covered) | 0 (0 of 2 covered) |
| all parts stated and both ends cited | internal | 18 | 1 | 1 (1 of 9 covered) | 2 (2 of 10 covered) |

Citations that do not resolve: Q018 closed: 'Article 48(2)'; Q019 closed: 'Article 14(1)(a) and (b)'

### G-rr15 against V-rr15, link by link

| Rule | Links | Used in both | G-rr15 only | V-rr15 only | Neither | Covered by G-rr15 only | of which used by G-rr15 |
|---|---|---|---|---|---|---|---|
| all parts stated | 49 | 11 | 6 | 4 | 28 | 8 | 2 |
| any part stated | 49 | 18 | 5 | 7 | 19 | 8 | 4 |
| all parts stated, direct links only | 35 | 6 | 4 | 2 | 23 | 7 | 2 |
| all parts stated and both ends cited | 49 | 2 | 3 | 3 | 41 | 8 | 2 |

### Links covered by G-rr15 only, one row each

| Question | Link | From -> to | Type | Strength | Parts | Labels V-rr15 | Labels G-rr15 | Used by V-rr15 | Used by G-rr15 |
|---|---|---|---|---|---|---|---|---|---|
| Q002 | 1 | Art. 89(2) -> Art. 89(1) | internal | direct | 1, 3 | N N | N S | no | no |
| Q003 | 1 | Art. 12(1) -> Art. 13 | explicit | direct | 3, 4, 5 | S S N | S S S | no | yes |
| Q011 | 1 | Art. 15 -> Art. 12(5) | explicit | direct | 4 | N | N | no | no |
| Q014 | 1 | Art. 9(2)(f) -> Art. 6(1)(f) | implicit | direct | 2 | N | N | no | no |
| Q018 | 1 | Art. 48 -> Chapter V | explicit | indirect | 1 | S | N | yes | no |
| Q031 | 1 | Art. 58(2)(g) -> Art. 17 | explicit | direct | 1, 2 | S N | S N | no | no |
| Q032 | 1 | Art. 6(1)(f) -> Art. 13(1)(d) | explicit | direct | 1, 2 | S N | N N | no | no |
| Q035 | 2 | Art. 27(1) -> Art. 27(2) | internal | direct | 1, 3 | S S | S S | yes | yes |

## 8. Statements of the generator about its own answer

Answers with context only. SUFFICIENT: whether the provisions given were enough, as the generator states it; SOURCE: whether it relied on the provisions only or also on its own knowledge. Each field is read from its first line: SUFFICIENT by its first word, provided no other of yes, partly and no appears before a colon, SOURCE by its opening words; other values are counted as other, empty or absent fields as missing, and both are listed below. The statements are set against what the data show: whether the context holds every gold unit; the outcome; whether OTHER PROVISIONS names a provision not given; whether the answer uses a direct link (all parts stated, section 7) that the context does not cover. Defined after the results of sections 0 to 7; descriptive only.

### SUFFICIENT by complete context

| Condition | Rule | Complete | Answers | SUFFICIENT yes | SUFFICIENT partly | SUFFICIENT no | SUFFICIENT other | SUFFICIENT missing |
|---|---|---|---|---|---|---|---|---|
| V-rr15 | partial-match | yes | 11 | 11 | 0 | 0 | 0 | 0 |
| V-rr15 | partial-match | no | 28 | 25 | 1 | 2 | 0 | 0 |
| V-rr15 | full-match | yes | 11 | 11 | 0 | 0 | 0 | 0 |
| V-rr15 | full-match | no | 28 | 25 | 1 | 2 | 0 | 0 |
| G-rr15 | partial-match | yes | 19 | 18 | 0 | 1 | 0 | 0 |
| G-rr15 | partial-match | no | 20 | 18 | 0 | 1 | 1 | 0 |
| G-rr15 | full-match | yes | 18 | 17 | 0 | 1 | 0 | 0 |
| G-rr15 | full-match | no | 21 | 19 | 0 | 1 | 1 | 0 |

### Outcome by SUFFICIENT

| Condition | SUFFICIENT | Answers | Correct | Partial | Incorrect | No conclusion | Required parts stated, mean (%) |
|---|---|---|---|---|---|---|---|
| V-rr15 | yes | 36 | 5 | 15 | 16 | 0 | 35.8 |
| V-rr15 | partly | 1 | 0 | 1 | 0 | 0 | 75.0 |
| V-rr15 | no | 2 | 0 | 2 | 0 | 0 | 45.0 |
| V-rr15 | other | 0 | 0 | 0 | 0 | 0 |  |
| V-rr15 | missing | 0 | 0 | 0 | 0 | 0 |  |
| G-rr15 | yes | 36 | 4 | 15 | 17 | 0 | 34.5 |
| G-rr15 | partly | 0 | 0 | 0 | 0 | 0 |  |
| G-rr15 | no | 2 | 0 | 2 | 0 | 0 | 52.5 |
| G-rr15 | other | 1 | 0 | 1 | 0 | 0 | 40.0 |
| G-rr15 | missing | 0 | 0 | 0 | 0 | 0 |  |

### SOURCE by OTHER PROVISIONS and by direct links used but not covered

| Condition | The answer | Answers | SOURCE provisions only | SOURCE provisions and own knowledge | SOURCE other | SOURCE missing |
|---|---|---|---|---|---|---|
| V-rr15 | names a provision not given | 0 | 0 | 0 | 0 | 0 |
| V-rr15 | names none | 39 | 39 | 0 | 0 | 0 |
| V-rr15 | uses a direct link not covered | 3 | 3 | 0 | 0 | 0 |
| V-rr15 | uses no direct link not covered | 36 | 36 | 0 | 0 | 0 |
| G-rr15 | names a provision not given | 0 | 0 | 0 | 0 | 0 |
| G-rr15 | names none | 39 | 39 | 0 | 0 | 0 |
| G-rr15 | uses a direct link not covered | 1 | 1 | 0 | 0 | 0 |
| G-rr15 | uses no direct link not covered | 38 | 38 | 0 | 0 | 0 |

### Per answer

| Question | Condition | Complete (partial-match) | SUFFICIENT | Outcome | SOURCE | OTHER PROVISIONS not empty | Direct links used, not covered |
|---|---|---|---|---|---|---|---|
| Q001 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q001 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q002 | V-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q002 | G-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q003 | V-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q003 | G-rr15 | yes | no | Partial | provisions only | no | 0 |
| Q005 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q005 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q006 | V-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q006 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q007 | V-rr15 | no | partly | Partial | provisions only | no | 0 |
| Q007 | G-rr15 | no | no | Partial | provisions only | no | 0 |
| Q008 | V-rr15 | yes | yes | Correct | provisions only | no | 0 |
| Q008 | G-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q009 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q009 | G-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q010 | V-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q010 | G-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q011 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q011 | G-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q012 | V-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q012 | G-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q013 | V-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q013 | G-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q014 | V-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q014 | G-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q015 | V-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q015 | G-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q016 | V-rr15 | no | no | Partial | provisions only | no | 0 |
| Q016 | G-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q017 | V-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q017 | G-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q018 | V-rr15 | no | yes | Correct | provisions only | no | 0 |
| Q018 | G-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q019 | V-rr15 | no | no | Partial | provisions only | no | 0 |
| Q019 | G-rr15 | no | other | Partial | provisions only | no | 0 |
| Q020 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q020 | G-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q021 | V-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q021 | G-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q022 | V-rr15 | no | yes | Partial | provisions only | no | 1 |
| Q022 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q023 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q023 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q024 | V-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q024 | G-rr15 | yes | yes | Correct | provisions only | no | 0 |
| Q025 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q025 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q026 | V-rr15 | no | yes | Correct | provisions only | no | 0 |
| Q026 | G-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q027 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q027 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q028 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q028 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q029 | V-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q029 | G-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q030 | V-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q030 | G-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q031 | V-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q031 | G-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q032 | V-rr15 | no | yes | Partial | provisions only | no | 0 |
| Q032 | G-rr15 | yes | yes | Partial | provisions only | no | 0 |
| Q033 | V-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q033 | G-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q034 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q034 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q035 | V-rr15 | no | yes | Correct | provisions only | no | 1 |
| Q035 | G-rr15 | yes | yes | Correct | provisions only | no | 0 |
| Q036 | V-rr15 | no | yes | Partial | provisions only | no | 1 |
| Q036 | G-rr15 | no | yes | Partial | provisions only | no | 1 |
| Q037 | V-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q037 | G-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q038 | V-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q038 | G-rr15 | no | yes | Incorrect | provisions only | no | 0 |
| Q039 | V-rr15 | yes | yes | Incorrect | provisions only | no | 0 |
| Q039 | G-rr15 | yes | yes | Correct | provisions only | no | 0 |
| Q040 | V-rr15 | no | yes | Correct | provisions only | no | 0 |
| Q040 | G-rr15 | no | yes | Correct | provisions only | no | 0 |

Values read as other or missing: 1
- Q019 G-rr15 SUFFICIENT: 'partly or no: The legal basis and purpose of the processing must be communicated; the right to objec'
