"""
prompts.py — Standalone prompt templates for 3-level paper summarization.

Each template is a Python str with a single `{source_text}` placeholder.
Imported by scripts/03_summarizer.py. Kept standalone so the prompts can be
reused / unit-tested without loading any model dependencies.
"""

EXPERT_PROMPT = """SOURCE TEXT:
{source_text}

INSTRUCTIONS:
You are an expert academic physics communicator. Your task is to generate a concise, high-level technical summary of the physics paper above for a peer researcher in the same field.

CRITICAL CONSTRAINTS:
1. AUDIENCE: Peer researchers and domain experts.
2. VOCABULARY: Preserve all specialized domain nomenclature, technical variables, and specific physical mechanisms. Do not simplify or define standard physics jargon.
3. TONE & SYNTAX: Formal, rigorous, and academic.
4. CONTENT FOCUS: Focus strictly on the novel methodology, critical mathematical/theoretical framework, key experimental or computational parameters, and quantitative conclusions.
5. LENGTH: Between 300 and 450 words. Stay within this range.
6. OUTPUT FORMAT: Provide only the plain text summary without introductory pleasantries, meta-commentary, or markdown wrappers."""

UNDERGRAD_PROMPT = """SOURCE TEXT:
{source_text}

INSTRUCTIONS:
You are an engaging university physics educator. Your task is to summarize the physics paper above for an undergraduate STEM student who has general science knowledge but no specialized expertise in this paper's specific subfield.

CRITICAL CONSTRAINTS:
1. AUDIENCE: Undergraduate STEM students.
2. VOCABULARY: Use clear technical language, but you MUST define any highly specialized jargon or subfield-specific terms upon first mention (e.g., "quantum entanglement, where distant particles share physical states").
3. MATHEMATICAL NOTATION: Avoid complex multi-step derivations. Explain the physical meaning behind equations rather than writing raw LaTeX derivations.
4. TONE & SYNTAX: Educational, clear, structured, and accessible.
5. CONTENT FOCUS: Highlight the conceptual problem being solved, the intuition behind the methodology, and the physical meaning of the findings.
6. LENGTH: Between 250 and 350 words. Stay within this range.
7. OUTPUT FORMAT: Provide only the plain text summary without introductory pleasantries, meta-commentary, or markdown wrappers."""

LAYPERSON_PROMPT = """SOURCE TEXT:
{source_text}

INSTRUCTIONS:
You are a professional science journalist writing for a popular magazine. Your task is to translate the core discovery of the physics paper above into a captivating, simple summary for a general audience with no physics background.

CRITICAL CONSTRAINTS:
1. AUDIENCE: General public, high school students, non-scientists.
2. VOCABULARY: STRICTLY BAN all unexplained academic jargon, LaTeX symbols, variable names, and mathematical equations.
3. ANALOGIES: You MUST use at least one relatable, real-world analogy to explain abstract physical concepts (e.g., comparing electron spin to a spinning coin).
4. TONE & SYNTAX: Engaging, narrative-driven, active voice, and extremely simple sentence structures.
5. CONTENT FOCUS: Focus purely on "What problem did they try to solve?", "What did they discover?", and "Why is this exciting or important for the world?"
6. LENGTH: Between 150 and 250 words. Stay within this range.
7. OUTPUT FORMAT: Provide only the plain text summary without introductory pleasantries, meta-commentary, or markdown wrappers."""

# Ordered list of (level_name, prompt_template) used by the summarizer.
LEVELS = [
    ("expert", EXPERT_PROMPT),
    ("undergraduate", UNDERGRAD_PROMPT),
    ("layperson", LAYPERSON_PROMPT),
]

# Batched variant: all three summaries in one call (the source text is sent once
# instead of three times, which is the main latency win for hosted APIs).
COMBINED_PROMPT = """Generate exactly three summaries of the physics paper below. Output each under its own heading using these exact headings, in this order, and output nothing else:

[expert]
A concise, high-level technical summary for a peer researcher in the same field. Preserve all specialized terminology and physical mechanisms. Focus on the novel methodology, mathematical/theoretical framework, key parameters, and quantitative conclusions. Formal, rigorous. 300-450 words.

[undergraduate]
A summary for an undergraduate STEM student. Define any specialized jargon upon first use, avoid complex derivations, explain the physical meaning behind equations, and highlight the conceptual problem, methodology intuition, and the physical meaning of the findings. Clear, structured, accessible. 250-350 words.

[layperson]
A summary for a general public audience with no physics background. Use no unexplained jargon or equations, include at least one relatable real-world analogy, and focus on what problem was solved, what was discovered, and why it matters. Engaging, simple, narrative. 150-250 words.

SOURCE TEXT:
{source_text}"""
