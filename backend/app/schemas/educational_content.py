"""
Educational Content Schemas & Block Definitions.
Supports structured mathematical, scientific, and curriculum content blocks.
"""

from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field
import re

ContentBlockType = Literal[
    "heading",
    "paragraph",
    "bullet_list",
    "numbered_steps",
    "equation",
    "chemical_equation",
    "formula",
    "table",
    "example",
    "definition",
    "code",
    "knowledge_check",
]

class ContentBlock(BaseModel):
    """A single structured educational content block."""
    type: ContentBlockType = Field(description="Block type discriminator")
    content: Optional[str] = Field(default=None, description="Primary text content or markdown")
    level: Optional[int] = Field(default=None, description="Heading level (1, 2, or 3)")
    items: Optional[List[str]] = Field(default=None, description="Items for lists or step breakdown")
    latex: Optional[str] = Field(default=None, description="LaTeX equation or formula string")
    label: Optional[str] = Field(default=None, description="Equation or figure label (e.g. 'Eq. 1')")
    explanation: Optional[str] = Field(default=None, description="Detailed explanation of equation or process")
    variables: Optional[Dict[str, str]] = Field(default=None, description="Variable dictionary with units")
    reactants: Optional[str] = Field(default=None, description="Chemical reactants string")
    products: Optional[str] = Field(default=None, description="Chemical products string")
    title: Optional[str] = Field(default=None, description="Title for worked example or definition")
    problem: Optional[str] = Field(default=None, description="Worked example problem statement")
    steps: Optional[List[str]] = Field(default=None, description="Step-by-step mathematical calculation")
    solution: Optional[str] = Field(default=None, description="Final answer with units")
    term: Optional[str] = Field(default=None, description="Technical term being defined")
    definition: Optional[str] = Field(default=None, description="Exact definition of term")
    headers: Optional[List[str]] = Field(default=None, description="Table header columns")
    rows: Optional[List[List[str]]] = Field(default=None, description="Table body rows")
    code: Optional[str] = Field(default=None, description="Code or pseudocode snippet")
    language: Optional[str] = Field(default=None, description="Programming language name")
    question: Optional[str] = Field(default=None, description="Quick knowledge check question")
    hint: Optional[str] = Field(default=None, description="Knowledge check hint")
    answer: Optional[str] = Field(default=None, description="Knowledge check answer")

class StructuredEducationalContent(BaseModel):
    """Complete structured educational response."""
    title: Optional[str] = Field(default=None, description="Topic or lesson title")
    learning_objective: Optional[str] = Field(default=None, description="Target learning objective")
    blocks: List[ContentBlock] = Field(default_factory=list, description="Ordered educational blocks")
    speech_text: Optional[str] = Field(default=None, description="Pronounceable natural-language text for TTS")

    def to_markdown(self) -> str:
        """Convert structured content blocks into clean, readable Markdown with LaTeX."""
        md_parts: List[str] = []
        if self.title:
            md_parts.append(f"## {self.title}\n")
        if self.learning_objective:
            md_parts.append(f"> 🎯 **లక్ష్యం (Learning Objective):** {self.learning_objective}\n")

        for b in self.blocks:
            if b.type == "heading":
                prefix = "#" * (b.level or 3)
                md_parts.append(f"{prefix} {b.content or ''}\n")
            elif b.type == "paragraph":
                if b.content:
                    md_parts.append(f"{b.content}\n")
            elif b.type == "bullet_list":
                for item in b.items or []:
                    md_parts.append(f"- {item}")
                md_parts.append("")
            elif b.type == "numbered_steps":
                for i, item in enumerate(b.items or [], 1):
                    md_parts.append(f"{i}. {item}")
                md_parts.append("")
            elif b.type == "equation":
                label_str = f"  *({b.label})*" if b.label else ""
                md_parts.append(f"$${b.latex or ''}$${label_str}")
                if b.explanation:
                    md_parts.append(f"*{b.explanation}*\n")
                else:
                    md_parts.append("")
            elif b.type == "chemical_equation":
                md_parts.append(f"$$\\ce{{{b.latex or ''}}}$$")
                if b.explanation:
                    md_parts.append(f"*{b.explanation}*\n")
                else:
                    md_parts.append("")
            elif b.type == "formula":
                md_parts.append(f"$${b.latex or ''}$$")
                if b.variables:
                    md_parts.append("**గుర్తుల వివరణ (Notation Breakdown):**")
                    for var, desc in b.variables.items():
                        md_parts.append(f"- ${var}$: {desc}")
                md_parts.append("")
            elif b.type == "example":
                md_parts.append(f"### 📝 ఉదాహరణ (Worked Example): {b.title or ''}")
                if b.problem:
                    md_parts.append(f"**సమస్య (Problem):** {b.problem}\n")
                if b.steps:
                    md_parts.append("**సాధన దశలు (Step-by-Step Solution):**")
                    for s in b.steps:
                        md_parts.append(f"- {s}")
                if b.solution:
                    md_parts.append(f"\n**తుది సమాధానం (Final Answer):** **{b.solution}**\n")
            elif b.type == "definition":
                md_parts.append(f"> 📖 **నిర్వచనం (Definition) - {b.term or ''}:** {b.definition or b.content or ''}\n")
            elif b.type == "table":
                if b.headers:
                    md_parts.append("| " + " | ".join(b.headers) + " |")
                    md_parts.append("| " + " | ".join(["---"] * len(b.headers)) + " |")
                    for row in b.rows or []:
                        md_parts.append("| " + " | ".join(row) + " |")
                    md_parts.append("")
            elif b.type == "knowledge_check":
                md_parts.append(f"### ❓ పరిశీలన ప్రశ్న (Knowledge Check)")
                md_parts.append(f"{b.question or ''}")
                if b.hint:
                    md_parts.append(f"*సూచన (Hint):* {b.hint}")
                if b.answer:
                    md_parts.append(f"*సమాధానం (Answer):* {b.answer}\n")
                else:
                    md_parts.append("")
            elif b.type == "code":
                lang = b.language or ""
                md_parts.append(f"```{lang}\n{b.code or b.content or ''}\n```\n")

        return "\n".join(md_parts).strip()


def parse_markdown_to_blocks(text: str) -> List[ContentBlock]:
    """
    Parse a Markdown string containing LaTeX equations ($$ and $) into structured ContentBlocks.
    Provides backward compatibility for raw text or markdown responses.
    """
    if not text or not text.strip():
        return []

    blocks: List[ContentBlock] = []
    lines = text.strip().split("\n")
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].strip()

        if not line:
            i += 1
            continue

        # Headings
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            heading_text = line.lstrip("#").strip()
            blocks.append(ContentBlock(type="heading", level=min(level, 3), content=heading_text))
            i += 1
            continue

        # Display Equation: $$ ... $$
        if line.startswith("$$"):
            if line.endswith("$$") and len(line) > 4:
                latex_content = line[2:-2].strip()
                blocks.append(ContentBlock(type="equation", latex=latex_content))
                i += 1
                continue
            else:
                # Multi-line display equation
                latex_lines = [line[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    latex_lines.append(lines[i])
                    i += 1
                if i < n:
                    latex_lines.append(lines[i].strip()[:-2])
                    i += 1
                latex_content = "\n".join(latex_lines).strip()
                blocks.append(ContentBlock(type="equation", latex=latex_content))
                continue

        # Blockquote / Definition
        if line.startswith(">"):
            quote_text = line.lstrip("> ").strip()
            if "నిర్వచనం" in quote_text or "definition" in quote_text.lower():
                blocks.append(ContentBlock(type="definition", definition=quote_text))
            else:
                blocks.append(ContentBlock(type="paragraph", content=quote_text))
            i += 1
            continue

        # Bullet List
        if line.startswith(("- ", "* ", "• ")):
            items = []
            while i < n and lines[i].strip().startswith(("- ", "* ", "• ")):
                items.append(lines[i].strip()[2:].strip())
                i += 1
            blocks.append(ContentBlock(type="bullet_list", items=items))
            continue

        # Numbered Steps
        if re.match(r"^\d+[\.\)]\s+", line):
            step_items = []
            while i < n and re.match(r"^\d+[\.\)]\s+", lines[i].strip()):
                step_text = re.sub(r"^\d+[\.\)]\s+", "", lines[i].strip())
                step_items.append(step_text)
                i += 1
            blocks.append(ContentBlock(type="numbered_steps", items=step_items))
            continue

        # Table (| ... |)
        if line.startswith("|") and line.endswith("|"):
            table_lines = []
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            if len(table_lines) >= 2:
                headers = [c.strip() for c in table_lines[0].strip("|").split("|")]
                # skip separator row if exists
                start_row = 2 if len(table_lines) > 1 and "---" in table_lines[1] else 1
                rows = []
                for r in table_lines[start_row:]:
                    rows.append([c.strip() for c in r.strip("|").split("|")])
                blocks.append(ContentBlock(type="table", headers=headers, rows=rows))
                continue

        # Regular Paragraph (may contain inline $...$ math)
        para_lines = [line]
        i += 1
        while i < n and lines[i].strip() and not lines[i].strip().startswith(("#", "$$", ">", "- ", "* ", "|")) and not re.match(r"^\d+[\.\)]\s+", lines[i].strip()):
            para_lines.append(lines[i].strip())
            i += 1
        para_text = " ".join(para_lines).strip()
        blocks.append(ContentBlock(type="paragraph", content=para_text))

    return blocks
