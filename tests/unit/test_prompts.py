from deep_research.agents.prompts import format_findings_summary, format_findings_text
from deep_research.agents.state import Finding


def test_format_findings_summary_empty():
    assert format_findings_summary([]) == "(none yet)"


def test_format_findings_summary_includes_source_and_question():
    findings = [
        Finding(
            sub_question="What is X?",
            source="example.com",
            url="http://example.com",
            content="X is a thing." * 30,
        )
    ]
    summary = format_findings_summary(findings)
    assert "What is X?" in summary
    assert "example.com" in summary


def test_format_findings_text_empty():
    assert format_findings_text([]) == "(no findings were gathered)"


def test_format_findings_text_includes_url_and_content():
    findings = [
        Finding(
            sub_question="What is X?",
            source="Example",
            url="http://example.com",
            content="X is a thing.",
        )
    ]
    text = format_findings_text(findings)
    assert "Example" in text
    assert "http://example.com" in text
    assert "X is a thing." in text
