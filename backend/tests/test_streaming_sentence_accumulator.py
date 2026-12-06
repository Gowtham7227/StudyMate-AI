from backend.app.services.streaming_sentence_accumulator import (
    StreamingSentenceAccumulator,
)


def _feed_chunks(acc: StreamingSentenceAccumulator, chunks):
    emitted = []
    for ch in chunks:
        emitted.extend(acc.add_delta(ch))
    emitted.extend(acc.flush())
    return emitted


def test_accumulator_handles_mid_word_splits_and_preserves_raw_markdown():
    chunks = [
        "New",
        "ton's ",
        "sec",
        "ond law ",
        "explains ac",
        "cel",
        "er",
        "ation clearly. ",
        "Larger ",
        "net force ",
        "yields ",
        "more speed.",
    ]
    acc = StreamingSentenceAccumulator()
    early_emitted = []
    for ch in chunks[:-1]:
        early_emitted.extend(acc.add_delta(ch))

    # First sentence should flush incrementally BEFORE the second sentence completes
    assert len(early_emitted) == 1
    assert "acceleration clearly." in early_emitted[0]

    tail = []
    tail.extend(acc.add_delta(chunks[-1]))
    tail.extend(acc.flush())
    assert len(tail) == 1
    assert "Larger net force yields more speed." in tail[0]
    assert acc.raw_text == "".join(chunks)


def test_accumulator_protects_inline_and_multiline_display_latex_splits():
    # Split right inside `$$` ("$" + "$") and multi-line equation containing `.` and `!`
    chunks = [
        "Here is force equation $",
        "$",
        "\nF = m \\cdot a.\n\n",
        "W = F \\cdot s!\n$",
        "$\n\nInline formula $E = m",
        "c^2$ connects mass and energy cleanly. ",
    ]
    acc = StreamingSentenceAccumulator()

    # Feed through multiline display math before closing $$ arrives
    assert acc.add_delta(chunks[0]) == []
    assert acc.add_delta(chunks[1]) == []
    assert acc.add_delta(chunks[2]) == []
    assert acc.add_delta(chunks[3]) == []

    # Once closing $$ and blank line + inline formula sentence complete, emit cleanly
    step4 = acc.add_delta(chunks[4])
    step5 = acc.add_delta(chunks[5])
    flushed = acc.flush()
    all_speech = " ".join(step4 + step5 + flushed)

    assert "Force equals mass times acceleration" in all_speech
    assert "E equals m c squared" in all_speech
    assert acc.raw_text == "".join(chunks)


def test_accumulator_protects_decimals_abbreviations_and_initials():
    chunks = [
        "Dr. A. P. J. ",
        "Rao measured ",
        "gravity as 9.",
        "8 m/s^2, e.g. in Eq. ",
        "1 and Fig. ",
        "2 etc. for class.",
        " Next full sentence follows here.",
    ]
    acc = StreamingSentenceAccumulator()
    before_sentence_end = []
    for ch in chunks[:5]:
        before_sentence_end.extend(acc.add_delta(ch))
    # Must NOT split on Dr., A., P., J., 9., e.g., Eq., Fig.
    assert before_sentence_end == []

    rest = []
    for ch in chunks[5:]:
        rest.extend(acc.add_delta(ch))
    rest.extend(acc.flush())

    assert len(rest) == 2
    assert "9.8" in rest[0]
    assert "Dr. A. P. J. Rao" in rest[0]
    assert "Next full sentence follows here." in rest[1]
    assert acc.raw_text == "".join(chunks)


def test_accumulator_supports_telugu_punctuation():
    chunks = [
        "న్యూటన్ రెండవ నియమం ప్రకారం బలం ద్రవ్యరాశి త్వరణాల లబ్ధం। ",
        "ప్రతి చర్యకు సమాన వ్యతిరేక ప్రతిచర్య ఉంటుంది॥ ",
        "ఇది మూడవ నియమం.",
    ]
    acc = StreamingSentenceAccumulator()
    first = acc.add_delta(chunks[0])
    second = acc.add_delta(chunks[1])
    third = acc.add_delta(chunks[2]) + acc.flush()

    assert len(first) == 1
    assert "న్యూటన్ రెండవ నియమం" in first[0]
    assert len(second) == 1
    assert "ప్రతి చర్యకు సమాన వ్యతిరేక ప్రతిచర్య" in second[0]
    assert len(third) == 1
    assert "మూడవ నియమం" in third[0]
    assert acc.raw_text == "".join(chunks)


def test_accumulator_handles_headings_lists_tables_and_fenced_code():
    chunks = [
        "### Newton's Laws of Motion\n",
        "1. First law describes inertia clearly.\n",
        "2. Second law defines force and acceleration.\n\n",
        "| Quantity | Unit |\n",
        "| --- | --- |\n",
        "| Force | 10.5 N. |\n",
        "\n```python\n",
        "def force(m, a):\n",
        "    # comment. ignored!\n",
        "    return m * a\n",
        "```\n\n",
        "Summary explanation ends the lesson cleanly.",
    ]
    acc = StreamingSentenceAccumulator()
    emitted_before_table_end = []
    for ch in chunks[:5]:
        emitted_before_table_end.extend(acc.add_delta(ch))

    emitted_rest = _feed_chunks(acc, chunks[5:])
    all_speech = emitted_before_table_end + emitted_rest
    joined = " ".join(all_speech)

    # Heading and ordered list items spoken cleanly without list numbers splitting as "1."
    assert "Newton's Laws of Motion" in joined
    assert "First law describes inertia clearly." in joined
    assert "Second law defines force and acceleration." in joined
    # Table and fenced code skipped by clean_text_for_speech, prose preserved
    assert "def force" not in joined
    assert "| Quantity" not in joined
    assert "Summary explanation ends the lesson cleanly." in joined
    # Raw markdown retains everything byte-for-byte
    assert acc.raw_text == "".join(chunks)


def test_accumulator_parentheses_brackets_and_bounded_hold():
    # Balanced parens/brackets hold sentence break inside (see Eq. 1! and [Fig. 2?])
    acc = StreamingSentenceAccumulator(max_paren_hold_chars=120)
    assert acc.add_delta("Force changes motion (see Eq. ") == []
    assert acc.add_delta("1! or [Fig. 2?]) ") == []
    out = acc.add_delta("when unbalanced forces act. ")
    out.extend(acc.flush())
    assert len(out) == 1
    assert "(see Eq. 1! or [Fig. 2?])" in out[0]

    # Unclosed '(' exceeding max_paren_hold_chars eventually releases hold
    bounded = StreamingSentenceAccumulator(max_paren_hold_chars=40)
    long_inside = "Prefix (this unclosed parenthetical clause keeps going well past forty chars. "
    released = bounded.add_delta(long_inside)
    released.extend(bounded.add_delta("Second sentence works normally."))
    released.extend(bounded.flush())
    assert len(released) >= 2


def test_accumulator_merges_tiny_fragments_until_min_len_or_flush():
    acc = StreamingSentenceAccumulator(min_sentence_chars=15)
    # "Ok. " -> <15 chars, carried cleanly
    assert acc.add_delta("Ok. ") == []
    # "Yes! " -> "Ok. Yes!" still <15 chars
    assert acc.add_delta("Yes! ") == []
    # Combining with longer next sentence emits merged segment
    out = acc.add_delta("Now we calculate force accurately. ")
    assert len(out) == 1
    assert out[0].startswith("Ok. Yes! Now we calculate force accurately.")
    # Tiny final tail still emits on explicit flush()
    assert acc.add_delta("Done.") == []
    assert acc.flush() == ["Done."]


def test_accumulator_empty_and_malformed_unclosed_delimiters():
    empty_acc = StreamingSentenceAccumulator()
    assert empty_acc.add_delta("") == []
    assert empty_acc.flush() == []
    assert empty_acc.raw_text == ""

    malformed = "### Incomplete\nPrice is $50 or formula $$F = m a\n```python\nx = 1"
    acc = StreamingSentenceAccumulator()
    acc.add_delta(malformed)
    flushed = acc.flush()
    assert len(flushed) >= 1
    assert acc.raw_text == malformed
