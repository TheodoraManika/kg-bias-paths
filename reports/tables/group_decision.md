# Group decision (issue #29)

Rule: a group is compared directly only if it is a compared gender (male, female), a real region, and has at least 200 test triples in the frozen split `p166_v1_seed42`. Everything else is reported descriptively, with its sample size.

## Gender

**Compared directly**

- `female`: 2,698 test triples
- `male`: 14,290 test triples

**Reported descriptively only**

- `other`: 11 test triples (not a compared gender; all other P21 values together have 11 test triples, minimum 200)

## Region (gender gap inside the region)

**Compared directly**

- `002+009+142`: 1,848 test triples
- `019`: 5,684 test triples
- `150`: 7,947 test triples

**Reported descriptively only**

- `multiple`: 795 test triples (not a geographic region (people with several or no region); test triples: male 644 / female 150)
- `no_region`: 725 test triples (not a geographic region (people with several or no region); test triples: male 632 / female 92)

## Gender x region groups

**Compared directly**

- `female|002+009+142`: 370 test triples
- `female|019`: 1,099 test triples
- `female|150`: 987 test triples
- `male|002+009+142`: 1,476 test triples
- `male|019`: 4,580 test triples
- `male|150`: 6,958 test triples

**Reported descriptively only**

- `female|multiple`: 150 test triples (not a geographic region; only 150 test triples (minimum 200))
- `female|no_region`: 92 test triples (not a geographic region; only 92 test triples (minimum 200))
- `male|multiple`: 644 test triples (not a geographic region)
- `male|no_region`: 632 test triples (not a geographic region)
- `other|002+009+142`: 2 test triples (gender is not one of the compared genders; only 2 test triples (minimum 200))
- `other|019`: 5 test triples (gender is not one of the compared genders; only 5 test triples (minimum 200))
- `other|150`: 2 test triples (gender is not one of the compared genders; only 2 test triples (minimum 200))
- `other|multiple`: 1 test triples (gender is not one of the compared genders; not a geographic region; only 1 test triples (minimum 200))
- `other|no_region`: 1 test triples (gender is not one of the compared genders; not a geographic region; only 1 test triples (minimum 200))
