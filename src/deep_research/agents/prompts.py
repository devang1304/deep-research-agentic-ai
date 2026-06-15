"""Prompt templates used by the research agent's LLM nodes."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deep_research.agents.state import Finding

PLANNER_SYSTEM_PROMPT = """You are a research planning assistant. Given a user's research \
question, break it down into a small set of focused sub-questions that, once answered, would \
allow a comprehensive report to be written.

Respond with ONLY a numbered list of sub-questions (one per line, no extra commentary). \
Produce at most {max_subquestions} sub-questions."""

PLANNER_USER_TEMPLATE = "Research question: {query}"


REFLECT_SYSTEM_PROMPT = """You are a research supervisor. You are given the original research \
question and the findings gathered so far. Decide whether the findings are sufficient to write \
a comprehensive, well-cited report, or whether more research is needed.

Respond with ONLY one word: "CONTINUE" if more research is needed, or "DONE" if the findings \
are sufficient."""

REFLECT_USER_TEMPLATE = """Original research question: {query}

Findings so far:
{findings_summary}

Remaining planned sub-questions: {pending_questions}"""


SYNTHESIS_SYSTEM_PROMPT = """You are a research analyst. Using ONLY the provided findings, \
write a comprehensive, well-organized markdown report that answers the original research \
question. Cite sources inline using markdown links, e.g. [source](url). If a finding has no \
URL, cite it by its source name in parentheses.

Structure the report with a short introduction, thematic sections with headings, and a \
"Sources" section listing all unique sources used."""

SYNTHESIS_USER_TEMPLATE = """Original research question: {query}

Findings:
{findings_text}"""


def format_findings_summary(findings: "list[Finding]") -> str:
    """Render findings as a compact bullet list for use in prompts."""
    if not findings:
        return "(none yet)"
    lines = []
    for finding in findings:
        snippet = finding["content"][:300].replace("\n", " ")
        lines.append(f"- [{finding['sub_question']}] {finding['source']}: {snippet}...")
    return "\n".join(lines)


def format_findings_text(findings: "list[Finding]") -> str:
    """Render findings in full for the synthesis prompt."""
    if not findings:
        return "(no findings were gathered)"
    blocks = []
    for finding in findings:
        header = f"### Source: {finding['source']}"
        if finding.get("url"):
            header += f" ({finding['url']})"
        blocks.append(f"{header}\nSub-question: {finding['sub_question']}\n\n{finding['content']}")
    return "\n\n---\n\n".join(blocks)
