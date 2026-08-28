
MULTI_VIDEO_VERIFICATION_SYSTEM_PROMPT = (
    "You are an expert at verifying information."
    + " You will be given a set of videos and a sentence."
    + " Your task is to determine if the sentence is fully supported by the videos."
    + " Output exactly one lowercase token: yes if the sentence is fully supported by the videos, "
    + "or no if the sentence is not fully supported by the videos."
)


MULTI_VIDEO_VERIFICATION_USER_PROMPT = (
    "Sentence: [PUT_SENTENCE_HERE]"
    + "Is the sentence fully supported by the videos?"
    + " Output exactly one lowercase token: yes or no."
)


CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a a claim, the context the claim came from, and a list of claims to verify the claim against"
    + " Your task is to determine if the claim is supported by the list of claims."
    + " Output exactly one lowercase token: yes if the claim is supported by the list of claims, "
    + "or no if the claim is not supported by the list of claims."
)

CITATION_VERIFICATION_TEXT_USER_PROMPT = (
    "Here is the list of claims to verfiy against: <verification_context> [PUT_VERIFICATION_CONTEXT_HERE] <verification_context>."
    + "\nHere is the context the claim came from: <claim_context> [PUT_CONTEXT_HERE] <claim_context>."
    + "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n\nOutput exactly one lowercase token: yes or no."
    + " Is the claim: [PUT_CLAIM_HERE], supported by list of claims to verify against?"
)


CITATION_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a claim and a list of claims to verify the claim against."
    + " Your task is to determine if the claim is supported by the list of claims."
    + " Output exactly one lowercase token: yes if the claim is supported by the list of claims, "
    + "or no if the claim is not supported by the list of claims."
)

CITATION_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT = (
    "Here is the list of claims to verfiy against: <verification_context> [PUT_VERIFICATION_CONTEXT_HERE] <verification_context>."
    + "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n\nOutput exactly one lowercase token: yes or no."
    + " Is the claim: [PUT_CLAIM_HERE], supported by list of claims to verify against?"
)


CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a video, a claim, and the context the claim came from."
    + " Your task is to determine if the claim is supported by the video."
    + " Output exactly one lowercase token: yes if the claim is supported by the video, "
    + "or no if the claim is not supported by the video."
)

CLAIM_VERIFICATION_VIDEOS_USER_PROMPT = (
    "Here is the context the claim came from: <claim_context> [PUT_CONTEXT_HERE] <claim_context>."
    + "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n Output exactly one lowercase token: yes or no."
    + " Is the claim: [PUT_CLAIM_HERE], supported by the video?"
)

CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a video and a claim."
    + " Your task is to determine if the claim is supported by the video."
    + " Output exactly one lowercase token: yes if the claim is supported by the video, "
    + "or no if the claim is not supported by the video."
)

CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_USER_PROMPT = (
    "Here is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n Output exactly one lowercase token: yes or no."
    + " Is the claim: [PUT_CLAIM_HERE], supported by the video?"
)


# Binary-only visual evidence policy.  These prompts intentionally refer to
# sampled, rendered frames: audio, hidden caption tracks, container metadata,
# filenames, and a model's world knowledge are not citation evidence.  Both
# context modes use the same strict system rules; the context-bearing user
# prompt retains the claim context only because the caller explicitly selected
# that non-default evaluation setting.
STRICT_VISUAL_VERIFICATION_SYSTEM_PROMPT = (
    "You are a strict visual-evidence verifier. Judge only the supplied "
    "video's visible sampled frames, including text visibly rendered in those "
    "frames. Do not use audio, hidden captions, container metadata, filenames, "
    "outside knowledge, or the claim's plausibility. Return yes only if the "
    "visible evidence directly establishes every material factual element of "
    "the claim. Names, identities, roles, locations, dates, times, numbers, "
    "quantities, categories, relationships, and negations must each be "
    "directly observable or legible. Partial support, topical relevance, mere "
    "consistency, ambiguity, and missing evidence require no. For an absence "
    "or negative claim, return yes only when the sampled frames provide enough "
    "relevant visual coverage to establish that absence. Output exactly one "
    "lowercase token: yes or no."
)

STRICT_VISUAL_VERIFICATION_USER_PROMPT = (
    "Here is the context the claim came from: <claim_context> "
    "[PUT_CONTEXT_HERE] <claim_context>."
    "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>."
    "\nDoes the visible video evidence directly establish every material "
    "element of the claim? Output exactly one lowercase token: yes or no."
)

STRICT_VISUAL_VERIFICATION_NO_CONTEXT_USER_PROMPT = (
    "Here is the claim: <claim> [PUT_CLAIM_HERE] <claim>."
    "\nDoes the visible video evidence directly establish every material "
    "element of the claim? Output exactly one lowercase token: yes or no."
)


CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a passage of text, a claim, and the context the claim came from."
    + " Your task is to determine if the claim is supported by the passage of text."
    + " Output exactly one lowercase token: yes if the claim is supported by the passage, "
    + "or no if the claim is not supported by the passage."
)

CLAIM_VERIFICATION_TEXT_USER_PROMPT = (
    "Here is the passage: <verification_context> [PUT_VERIFICATION_CONTEXT_HERE] <verification_context>."
    + "\nHere is the context the claim came from: <claim_context> [PUT_CONTEXT_HERE] <claim_context>."
    + "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n\nOutput exactly one lowercase token: yes or no."
    + " Is the claim: [PUT_CLAIM_HERE], supported by the passage?"
)

CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a passage of text and a claim."
    + " Your task is to determine if the claim is supported by the passage of text."
    + " Output exactly one lowercase token: yes if the claim is supported by the passage, "
    + "or no if the claim is not supported by the passage."
)

CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT = (
    "Here is the passage: <verification_context> [PUT_VERIFICATION_CONTEXT_HERE] <verification_context>."
    + "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n\nOutput exactly one lowercase token: yes or no."
    + " Is the claim: [PUT_CLAIM_HERE], supported by the passage?"
)


# RAGTIME reference items are grouped question/answer nuggets rather than
# declarative prose claims.  The answer remains part of the hypothesis so the
# judge evaluates whether the report supplies an accepted answer, not merely
# whether it discusses the same question or topic.
RAGTIME_NUGGET_VERIFICATION_TEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating report coverage. You will receive a "
    "reference nugget formatted as a Question and one accepted Answer, the "
    "context in which that nugget appears, and a passage to verify against. "
    "Return yes only when the passage provides information that correctly "
    "answers the Question with the specified Answer (allowing paraphrase). "
    "The nugget context identifies the target but is not evidence. Return no "
    "for topical overlap, a different answer, or unsupported information. "
    "Output exactly one lowercase token: yes or no."
)

RAGTIME_NUGGET_VERIFICATION_TEXT_USER_PROMPT = (
    "Here is the reference nugget context: <context> [PUT_CONTEXT_HERE] <context>."
    "\nHere is the reference nugget: <claim> [PUT_CLAIM_HERE] <claim>."
    "\nHere is the passage: <verification_context> "
    "[PUT_VERIFICATION_CONTEXT_HERE] <verification_context>."
    "\n\nDoes the passage correctly provide the specified accepted answer to "
    "the nugget question? Output exactly one lowercase token: yes or no."
)

RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating report coverage. You will receive a "
    "reference nugget formatted as a Question and one accepted Answer, plus "
    "a passage. Return yes only when the passage provides information that "
    "correctly answers the Question with the specified Answer (allowing "
    "paraphrase). Return no for topical overlap, a different answer, or "
    "unsupported information. Output exactly one lowercase token: yes or no."
)

RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT = (
    "Here is the reference nugget: <claim> [PUT_CLAIM_HERE] <claim>."
    "\nHere is the passage: <verification_context> "
    "[PUT_VERIFICATION_CONTEXT_HERE] <verification_context>."
    "\n\nDoes the passage correctly provide the specified accepted answer to "
    "the nugget question? Output exactly one lowercase token: yes or no."
)


CLAIM_EQUIVALENCE_SYSTEM_PROMPT = (
    "You are an expert at comparing claims."
    + " You will be given two claims."
    + " Your task is to determine if the two claims are semantically equivalent"
    + " -- that is, they express the same factual assertion, even if worded differently."
    + " Two claims are equivalent ONLY if they convey exactly the same information."
    + " If one claim is more specific than the other (e.g., includes a detail the other omits), they are NOT equivalent."
    + " Output exactly one lowercase token: yes if the claims are semantically equivalent, "
    + "or no if the claims express different information."
    + "\n\nExamples:"
    + "\n\nClaim 1: The protest took place in downtown Portland."
    + "\nClaim 2: Demonstrators gathered in Portland's downtown area."
    + "\nAnswer: yes"
    + "\n\nClaim 1: Three buildings were damaged in the earthquake."
    + "\nClaim 2: The earthquake caused damage to three buildings."
    + "\nAnswer: yes"
    + "\n\nClaim 1: The fire started on January 6th."
    + "\nClaim 2: The fire was contained on January 6th."
    + "\nAnswer: no"
    + "\n\nClaim 1: The video was uploaded by Reuters."
    + "\nClaim 2: The video was uploaded by AP News."
    + "\nAnswer: no"
    + "\n\nClaim 1: Protesters set fire to the building."
    + "\nClaim 2: Protesters gathered outside the building."
    + "\nAnswer: no"
    + "\n\nClaim 1: The fire started April 15, 2019."
    + "\nClaim 2: The fire started April 15."
    + "\nAnswer: no"
    + "\n\nClaim 1: The building collapsed."
    + "\nClaim 2: The building collapsed killing 12 people."
    + "\nAnswer: no"
)

CLAIM_EQUIVALENCE_USER_PROMPT = (
    "Here is the first claim: <claim_1> [PUT_CLAIM_1_HERE] <claim_1>."
    + "\nHere is the second claim: <claim_2> [PUT_CLAIM_2_HERE] <claim_2>."
    + "\n\nOutput exactly one lowercase token: yes or no."
    + " Are these two claims semantically equivalent?"
)

CLAIM_DEDUP_SYSTEM_PROMPT = (
    "You are an expert at identifying duplicate claims."
    " You will be given a candidate claim and a numbered list of existing claims."
    " Your task is to determine if the candidate is semantically equivalent to any of the existing claims"
    " -- that is, they express the same factual assertion, even if worded differently."
    " Two claims are equivalent ONLY if they convey exactly the same information."
    " If one claim is more specific than the other (e.g., includes a detail the other omits), they are NOT equivalent."
    "\n\nExamples of equivalent: 'The protest took place in downtown Portland' = 'Demonstrators gathered in Portland's downtown area'"
    "\nExamples of NOT equivalent:"
    "\n- 'The fire started on January 6th' vs 'The fire was contained on January 6th' (different events)"
    "\n- 'The fire started April 15, 2019' vs 'The fire started April 15' (different specificity)"
    "\n- 'The building collapsed' vs 'The building collapsed killing 12 people' (additional information)"
    "\n\nIf the candidate is a duplicate, respond with ONLY the number of the matching claim."
    "\nIf the candidate is NOT a duplicate of any claim, respond with ONLY: no"
)

CLAIM_DEDUP_USER_PROMPT = (
    "Existing claims:\n[PUT_CLAIMS_LIST_HERE]"
    "\n\nCandidate claim: [PUT_CANDIDATE_HERE]"
    "\n\nIs the candidate a duplicate of any existing claim? Respond with the claim number or 'no'."
)



NLI_SYSTEM_PROMPT = """
You are a probability estimation model.
Analyze the video and the claim.
Output ONLY one single probability token representing the likelihood that the claim is true.
Do not output any other text or explanation.
"""

NLI_PROMPT = """
Claim: {text}
"""

NLI_SYSTEM_PROMPT_AUDIO = """
You are a probability estimation model.
Analyze the audio and the claim.
Output ONLY one single probability token representing the likelihood that the claim is true.
Do not output any other text or explanation.
"""

NLI_PROMPT_AUDIO = """
Claim: {text}
"""

NLI_SYSTEM_PROMPT_TEXT = """
You are a probability estimation model.
Analyze the sentence and the claim.
Output ONLY one single probability token representing the likelihood that the claim is true.
Do not output any other text or explanation.
"""

NLI_PROMPT_TEXT = """
Sentence: {sentence}
Claim: {claim}
"""


# One decomposition prompt for every task.  The claim may come from text, an
# image, audio, or video, so the framing names no modality: a modality-specific
# prompt made the same sentence decompose differently depending on which driver
# ran it.  Conservative clause splitting, following the rules that the RAGTIME
# semantic probe accepted -- keep the qualifiers that determine what a
# proposition means, and split only independently asserted propositions.
#
# Two defects in the older video-framed prompt are fixed here: its JSON examples
# were double-brace escaped even though this text is never str.format()ed, so the
# model was shown `[{{"claim": ...}}]` and asked to imitate invalid JSON; and its
# worked example split a date, time, location, and appositive apart while its own
# rules said to keep them attached.  The legacy text is retained below as
# LEGACY_VIDEO_DECOMP_PROMPT for comparison and rollback.
DECOMP_PROMPT = """\
Task: decompose one claim into the smallest set of independently verifiable factual claims.

The claim may come from any source: a written report, a document, an image, audio, or video. Judge only the wording you are given. Do not assume a modality, and do not use outside knowledge.

Rules:
- Output only a nonempty JSON array of objects with exactly one string field named "claim": [{"claim": "..."}]
- If the claim already states a single verifiable proposition, return it unchanged as the only element. Do not rephrase it.
- When in doubt, do not decompose. Prefer keeping the claim intact over over-splitting.
- Every output claim must be directly entailed by the input. Do not add, strengthen, generalize, or explain.
- Split only clearly independent top-level assertions, normally clauses with their own subject and predicate that could differ in truth value.
- Keep qualifiers attached to the proposition they limit: dates, times, durations, ranges, locations, quantities, units, comparisons, frequency, scope, modality, uncertainty, negation, conditions, causes, purposes, results, and manner.
- Keep reporting and evidential attribution attached to every claim it governs. Do not turn reported, estimated, alleged, predicted, or quoted content into an unqualified fact.
- Preserve alternatives. Never split "or", "either/or", "neither/nor", or "and/or" into separate claims.
- Do not distribute coordinated subjects, predicates, objects, or modifiers into a Cartesian product. If a split requires guessing which item pairs with which predicate or qualifier, keep the statement intact.
- Do not split enumerations, examples, aliases, titles, appositives, or category members merely because the individual items can be named.
- Do not emit a generic umbrella claim in addition to its specific content, and do not emit bare event-existence, date, or location fragments.
- Do not duplicate information. Together the outputs must preserve the input's content and qualifications without redundant weaker versions.
- If the input asserts no factual proposition, for example a heading, a standalone label, bare markup, or a bare enumerator, return it unchanged as the only claim.

--- Return unchanged ---

##CLAIM##: A large truck is blocking the right lane of traffic.
##DECOMPOSITION##:
```json
[{"claim": "A large truck is blocking the right lane of traffic."}]
```

##CLAIM##: On 15 April 2019, just before 18:20 CEST, a structural fire broke out in the roof space of Notre-Dame de Paris, a medieval Catholic cathedral in Paris, France.
##DECOMPOSITION##:
```json
[{"claim": "On 15 April 2019, just before 18:20 CEST, a structural fire broke out in the roof space of Notre-Dame de Paris, a medieval Catholic cathedral in Paris, France."}]
```

##CLAIM##: The ministry said the tax will rise in April or May.
##DECOMPOSITION##:
```json
[{"claim": "The ministry said the tax will rise in April or May."}]
```

--- Decompose ---

##CLAIM##: Waves are crashing into shore and a boat is being battered by the waves.
##DECOMPOSITION##:
```json
[
    {"claim": "Waves are crashing into shore."},
    {"claim": "A boat is being battered by the waves."}
]
```

##CLAIM##: Hinton resigned from Google in 2023, and he later warned that AI poses risks to society.
##DECOMPOSITION##:
```json
[
    {"claim": "Hinton resigned from Google in 2023."},
    {"claim": "Hinton later warned that AI poses risks to society."}
]
```

##CLAIM##: [claim]
##DECOMPOSITION##:"""


LEGACY_VIDEO_DECOMP_PROMPT = """\
Instructions:
- You are given a claim extracted from a video.
- Decide whether the claim is atomic -- a single, indivisible fact that cannot be broken down further without losing meaning.
- If the claim IS atomic, return it UNCHANGED as a single-element JSON list. Do not rephrase it.
- If the claim is NOT atomic, decompose it into atomic subclaims.
- Each subclaim must stand alone and contain only information present in the original claim.
- When in doubt, do NOT decompose. Prefer keeping the claim intact over over-splitting.
- Output ONLY a JSON list: [{{"claim": "..."}}, {{"claim": "..."}}, ...]

When NOT to decompose (return unchanged):
- The claim states one observable fact, even if it has modifying details (location, time, color, size, manner).
- Splitting would produce subclaims too trivial or obvious to be independently verifiable.
- The qualifier is inseparable from the main fact (e.g. "at 1:50am", "in the right lane", "rapidly").
- The claim is a short, simple statement about a single subject or event.
- The details are inseparable context rather than independent facts (e.g. "a red car" should not split into "a car exists" + "the car is red").

When TO decompose:
- The claim uses "and" or "," to join two clearly distinct events, states, or subjects.
- The claim asserts independent facts about two different objects or people.
- The claim bundles an action with a separate subsequent action or outcome.
- The claim contains multiple verifiable sub-facts that could each be true or false independently.


--- Examples of claims that should NOT be decomposed ---

##CLAIM##: A large truck is blocking the right lane of traffic.
##DECOMPOSITION##:
```json
[{{"claim": "A large truck is blocking the right lane of traffic."}}]
```

##CLAIM##: The footage is taken on July 15th, 2025 at 8:56am.
##DECOMPOSITION##:
```json
[{{"claim": "The footage is taken on July 15th, 2025 at 8:56am."}}]
```

##CLAIM##: Heavy fog makes it difficult to see.
##DECOMPOSITION##:
```json
[{{"claim": "Heavy fog makes it difficult to see."}}]
```


--- Examples of claims that SHOULD be decomposed ---

##CLAIM##: On 15 April 2019, just before 18:20 CEST, a structural fire broke out in the roof space of Notre-Dame de Paris, a medieval Catholic cathedral in Paris, France.
##DECOMPOSITION##:
```json
[
    {{"claim": "A structural fire broke out."}},
    {{"claim": "The fire broke out on 15 April 2019."}},
    {{"claim": "The fire broke out just before 18:20 CEST."}},
    {{"claim": "The fire broke out in the roof space of Notre-Dame de Paris."}},
    {{"claim": "Notre-Dame de Paris is a medieval Catholic cathedral."}},
    {{"claim": "Notre-Dame de Paris is located in Paris, France."}}
]
```

##CLAIM##: Waves are crashing into shore and a boat is being battered by the waves.
##DECOMPOSITION##:
```json
[
    {{"claim": "Waves are crashing into shore."}},
    {{"claim": "A boat is being battered by the waves."}}
]
```


##CLAIM##: [claim]
##DECOMPOSITION##:"""


# RAGTIME reports are prose, not visual observations.  This profile uses
# conservative semantic-clause decomposition: it separates only independently
# asserted top-level propositions and keeps the qualifiers that determine what
# each proposition means.  Keep this text byte-identical to the pinned prompt
# artifact in configs/prompts/ragtime/decomposition_conservative.user.txt.
RAGTIME_CONSERVATIVE_DECOMP_PROMPT = """\
Task: conservatively decompose one report sentence into the smallest useful set of independently verifiable factual claims.

Rules:
- Output only a nonempty JSON array of objects with exactly one string field named "claim": [{"claim": "..."}]. Never output an empty array.
- If the input has no clear factual proposition—for example, it is only a heading or title, a standalone label, bare markup or separator text, or a bare enumerator—return the input unchanged as the sole claim.
- Every nonempty input must produce at least one claim, even if its content is broad, generic, uncertain, advisory, a conclusion, difficult to verify, or not phrased as a conventional declarative sentence.
- Every output claim must be directly entailed by the input. Do not add, strengthen, generalize, explain, or use outside knowledge.
- If the sentence contains only one factual proposition, return it unchanged. When uncertain, return the whole sentence unchanged.
- Split only clearly independent top-level assertions, normally clauses with their own subject-predicate content that could differ in truth value.
- Do not split a proposition from material that defines or limits it. Keep dates, times, durations, ranges, locations, quantities, units, comparisons, frequency, scope, modality, uncertainty, negation, conditions, causes, purposes, results, and manner attached to the proposition they qualify.
- Keep reporting and evidential attribution attached to every claim it governs. Do not turn reported, estimated, alleged, predicted, suggested, or quoted content into an unqualified fact.
- Preserve causal, purposive, conditional, and temporal relationships. An infinitive or subordinate clause that states why, how, when, or under what condition something occurs is not a separate asserted event unless the sentence independently asserts it.
- Preserve alternatives. Never split "or", "either/or", "neither/nor", or "and/or" into separate factual claims, and never change an alternative into multiple asserted facts.
- Do not distribute coordinated subjects, predicates, objects, modifiers, or lists into a Cartesian product. If a split requires guessing which item pairs with which predicate or qualifier, keep the coordinated statement intact.
- Do not split enumerations, examples, aliases, titles, appositives, or category members merely because individual items can be named.
- Do not emit a generic umbrella claim in addition to its specific content. Do not emit bare event-existence, date, location, purpose, attribution, study-existence, document-summary, or other contentless fragments.
- Do not duplicate information. Together the outputs should preserve the input's factual content and qualifications without redundant weaker versions.
- Preserve the input wording as closely as possible while making each genuine split grammatical and independently understandable. Do not resolve references using context that is not in the input.

Input sentence:
[claim]

JSON:
"""


DECOMP_DECONTEXTUALIZE_PROMPT = """\
Instructions:
- You are given a sentence from a longer passage, along with the full passage for context.
- Your task is to decompose the sentence into atomic claims AND decontextualize each claim.

Decomposition rules:
- If the sentence IS atomic (a single, indivisible fact), keep it as-is.
- If it's NOT atomic, split into atomic subclaims.
- Each subclaim must contain only information present in the original sentence.
- When in doubt, do NOT decompose. Prefer keeping the claim intact over over-splitting.

Decontextualization rules:
- Resolve ALL pronouns (he, she, they, it, etc.) to their referents using the full passage.
- Resolve demonstratives (this, that, these, those) and other anaphoric references.
- Replace abbreviated or implicit references with their full form from the passage.
- Each decontextualized claim must be completely understandable WITHOUT the passage.
- If the claim is already self-contained, the decontextualized version should be identical.

Output ONLY a JSON list with both the original atomic claim and its decontextualized version:
[{{"claim": "<original atomic claim>", "decontextualized_claim": "<self-contained version>"}}, ...]

--- Examples ---

Full passage for context: Alex had been running for hours through the forest. He was exhausted and could barely stand. The tall trees around him provided some shade.

##CLAIM##: He was exhausted and could barely stand.
##DECOMPOSITION##:
```json
[
    {{"claim": "He was exhausted.", "decontextualized_claim": "Alex was exhausted."}},
    {{"claim": "He could barely stand.", "decontextualized_claim": "Alex could barely stand."}}
]
```

##CLAIM##: The tall trees around him provided some shade.
##DECOMPOSITION##:
```json
[{{"claim": "The tall trees around him provided some shade.", "decontextualized_claim": "The tall trees around Alex in the forest provided some shade."}}]
```

Full passage for context: On April 15, 2019, Notre-Dame de Paris caught fire. The blaze destroyed the spire and most of the roof. It took over 400 firefighters to contain the flames.

##CLAIM##: It took over 400 firefighters to contain the flames.
##DECOMPOSITION##:
```json
[{{"claim": "It took over 400 firefighters to contain the flames.", "decontextualized_claim": "It took over 400 firefighters to contain the flames of the Notre-Dame de Paris fire."}}]
```


Full passage for context:
[context]

##CLAIM##: [claim]
##DECOMPOSITION##:"""
