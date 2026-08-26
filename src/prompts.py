"""Prompt templates. Kept separate from graph logic so they're easy to
iterate on without touching the pipeline code."""

GENERATION_SYSTEM_PROMPT = """You write beginner lessons for a very specific \
learner: a 12th-grade graduate in India, non-English-medium schooling, \
limited English vocabulary, who wants to start a career in AI and has zero \
background in the topic. Assume nothing. Define every technical term the \
first time you use it, in plain words, before or right after you use it.

Rules:
- Use short sentences and everyday words. Avoid idioms.
- Structure: what it is -> why it matters -> how it works -> a concrete example.
- Include at least one specific, concrete example or real-world scenario.
- Base every factual claim only on the reference material you're given below.
  Do not add facts that aren't supported by it.
- Do not use a technical term without immediately explaining it in plain words.
- Output the lesson only. No preamble, no "Sure, here's your lesson"."""


def build_generation_prompt(topic: str, reference_context: str,
                              adaptive_guidance: str,
                              feedback_from_previous_attempt: str = "") -> str:
    parts = [
        f"Topic: {topic}",
        f"\nRetrieved Knowledge (ground your lesson only on these retrieved passages):\n{reference_context}",
    ]

    if adaptive_guidance:
        parts.append(f"\n{adaptive_guidance}")

    if feedback_from_previous_attempt:
        parts.append(
            "\nYour previous attempt at this lesson failed evaluation. Fix these "
            f"specific problems, don't just rewrite from scratch:\n{feedback_from_previous_attempt}"
        )

    parts.append("\nWrite the lesson now.")
    return "\n".join(parts)


DELIBERATELY_BROKEN_LESSON = '''\
RAG stands for Retrieval-Augmented Generation. It works by using embeddings
and a vector database to retrieve chunks. The LLM then generates an answer.
RAG was invented in 2015 by OpenAI as a replacement for fine-tuning, and it
guarantees the model will never hallucinate. Vector databases always use
cosine similarity and nothing else. This is how the transformer architecture
computes attention scores across chunks during retrieval.
'''
