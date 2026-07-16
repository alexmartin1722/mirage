
MULTI_VIDEO_VERIFICATION_SYSTEM_PROMPT = (
    "You are an expert at verifying information."
    + " You will be given a set of videos and a sentence."
    + " Your task is to determine if the sentence is fully supported by the videos."
    + " You will output <response>yes<response> if the sentence is fully supported by the videos, "
    + "or <response>no<response> if the sentence is not fully supported by the videos."
)


MULTI_VIDEO_VERIFICATION_USER_PROMPT = (
    "Sentence: [PUT_SENTENCE_HERE]"
    + "Is the sentence fully supported by the videos?"
    + " Only respond with <response>yes<response> or <response>no<response>."
)


CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a a claim, the context the claim came from, and a list of claims to verify the claim against"
    + " Your task is to determine if the claim is supported by the list of claims."
    + " You will output <response>yes<response> if the claim is supported by the list of claims, "
    + "or <response>no<response> if the claim is not supported by the list of claims."
)

CITATION_VERIFICATION_TEXT_USER_PROMPT = (
    "Here is the list of claims to verfiy against: <verification_context> [PUT_VERIFICATION_CONTEXT_HERE] <verification_context>."
    + "\nHere is the context the claim came from: <claim_context> [PUT_CONTEXT_HERE] <claim_context>."
    + "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n\nOnly respond with <response>yes<response> or <response>no<response>."
    + " Is the claim: [PUT_CLAIM_HERE], supported by list of claims to verify against?"
)


CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a video, a claim, and the context the claim came from."
    + " Your task is to determine if the claim is supported by the video."
    + " You will output <response>yes<response> if the claim is supported by the video, "
    + "or <response>no<response> if the claim is not supported by the video."
)

CLAIM_VERIFICATION_VIDEOS_USER_PROMPT = (
    "Here is the context the claim came from: <claim_context> [PUT_CONTEXT_HERE] <claim_context>."
    + "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n Only respond with <response>yes<response> or <response>no<response>."
    + " Is the claim: [PUT_CLAIM_HERE], supported by the video?"
)

CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a video and a claim."
    + " Your task is to determine if the claim is supported by the video."
    + " You will output <response>yes<response> if the claim is supported by the video, "
    + "or <response>no<response> if the claim is not supported by the video."
)

CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_USER_PROMPT = (
    "Here is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n Only respond with <response>yes<response> or <response>no<response>."
    + " Is the claim: [PUT_CLAIM_HERE], supported by the video?"
)


CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a passage of text, a claim, and the context the claim came from."
    + " Your task is to determine if the claim is supported by the passage of text."
    + " You will output <response>yes<response> if the claim is supported by the passage, "
    + "or <response>no<response> if the claim is not supported by the passage."
)

CLAIM_VERIFICATION_TEXT_USER_PROMPT = (
    "Here is the passage: <verification_context> [PUT_VERIFICATION_CONTEXT_HERE] <verification_context>."
    + "\nHere is the context the claim came from: <claim_context> [PUT_CONTEXT_HERE] <claim_context>."
    + "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n\nOnly respond with <response>yes<response> or <response>no<response>."
    + " Is the claim: [PUT_CLAIM_HERE], supported by the passage?"
)

CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT = (
    "You are an expert in evaluating and verifying claims."
    + " You will be given a passage of text and a claim."
    + " Your task is to determine if the claim is supported by the passage of text."
    + " You will output <response>yes<response> if the claim is supported by the passage, "
    + "or <response>no<response> if the claim is not supported by the passage."
)

CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT = (
    "Here is the passage: <verification_context> [PUT_VERIFICATION_CONTEXT_HERE] <verification_context>."
    + "\nHere is the claim: <claim> [PUT_CLAIM_HERE] <claim>"
    + "\n\nOnly respond with <response>yes<response> or <response>no<response>."
    + " Is the claim: [PUT_CLAIM_HERE], supported by the passage?"
)


CLAIM_EQUIVALENCE_SYSTEM_PROMPT = (
    "You are an expert at comparing claims."
    + " You will be given two claims."
    + " Your task is to determine if the two claims are semantically equivalent"
    + " -- that is, they express the same factual assertion, even if worded differently."
    + " Two claims are equivalent ONLY if they convey exactly the same information."
    + " If one claim is more specific than the other (e.g., includes a detail the other omits), they are NOT equivalent."
    + " You will output <response>yes<response> if the claims are semantically equivalent, "
    + "or <response>no<response> if the claims express different information."
    + "\n\nExamples:"
    + "\n\nClaim 1: The protest took place in downtown Portland."
    + "\nClaim 2: Demonstrators gathered in Portland's downtown area."
    + "\nAnswer: <response>yes<response>"
    + "\n\nClaim 1: Three buildings were damaged in the earthquake."
    + "\nClaim 2: The earthquake caused damage to three buildings."
    + "\nAnswer: <response>yes<response>"
    + "\n\nClaim 1: The fire started on January 6th."
    + "\nClaim 2: The fire was contained on January 6th."
    + "\nAnswer: <response>no<response>"
    + "\n\nClaim 1: The video was uploaded by Reuters."
    + "\nClaim 2: The video was uploaded by AP News."
    + "\nAnswer: <response>no<response>"
    + "\n\nClaim 1: Protesters set fire to the building."
    + "\nClaim 2: Protesters gathered outside the building."
    + "\nAnswer: <response>no<response>"
    + "\n\nClaim 1: The fire started April 15, 2019."
    + "\nClaim 2: The fire started April 15."
    + "\nAnswer: <response>no<response>"
    + "\n\nClaim 1: The building collapsed."
    + "\nClaim 2: The building collapsed killing 12 people."
    + "\nAnswer: <response>no<response>"
)

CLAIM_EQUIVALENCE_USER_PROMPT = (
    "Here is the first claim: <claim_1> [PUT_CLAIM_1_HERE] <claim_1>."
    + "\nHere is the second claim: <claim_2> [PUT_CLAIM_2_HERE] <claim_2>."
    + "\n\nOnly respond with <response>yes<response> or <response>no<response>."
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


DECOMP_PROMPT = """\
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
