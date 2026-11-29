from notes_assistant.markdown import (
    chunk_body,
    extract_links,
    parse_note,
    resolve_wikilinks,
    split_front_matter,
)


def test_front_matter_and_title():
    note = parse_note("x/My Note.md", "---\ntitle: Custom\ntags: [A, b]\n---\n# Custom\n\nBody.\n")
    assert note.title == "Custom"
    assert note.tags == ["a", "b"]
    assert note.chunks[0].text == "Body."


def test_title_falls_back_to_file_name_and_bad_yaml_is_ignored():
    note = parse_note("Folder/Plain Name.md", "---\n: : bad: [\n---\nHello\n")
    assert note.title == "Plain Name"
    assert note.front_matter == {}


def test_inline_tags_skip_headings_code_and_numbers():
    text = "# Heading\nUse #idea and #project/alpha but not issue #12.\n```\n#notatag\n```\n"
    note = parse_note("a.md", text)
    assert note.tags == ["idea", "project/alpha"]


def test_wikilinks_resolved_and_extracted():
    text = "See [[Folder/Target|the target]], [[Other#Part]] and ![[Image.png]]."
    assert resolve_wikilinks(text) == "See the target, Other Part and Image.png."
    assert extract_links(text) == ["Folder/Target", "Other", "Image.png"]


def test_chunks_follow_heading_path_and_line_numbers():
    body = "# Trip\nIntro\n## Day 1\nWalk\n### Evening\nDinner\n## Day 2\nTram\n"
    chunks = chunk_body("Trip", body, line_offset=3, limit=1000)
    assert [(c.heading, c.anchor, c.text) for c in chunks] == [
        ("", "", "Intro"),
        ("Day 1", "Day 1", "Walk"),
        ("Day 1 > Evening", "Evening", "Dinner"),
        ("Day 2", "Day 2", "Tram"),
    ]
    assert chunks[1].start_line == 6  # "## Day 1" is line 3 of the body + 3 front-matter lines


def test_headings_inside_code_fences_are_not_split():
    body = "## Code\n```python\n# not a heading\nx = 1\n```\nafter\n"
    chunks = chunk_body("T", body, 0, 1000)
    assert len(chunks) == 1 and "# not a heading" in chunks[0].text


def test_long_sections_are_split_on_paragraphs():
    para = "word " * 60
    body = "## Big\n" + "\n\n".join([para] * 6)
    chunks = chunk_body("T", body, 0, limit=400)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 400 for c in chunks)
    assert all(c.heading == "Big" for c in chunks)


def test_note_date_from_front_matter_or_filename():
    assert parse_note("Daily/2026-11-20.md", "x").note_date == "2026-11-20"
    assert parse_note("n.md", "---\ndate: 2026-01-02\n---\nx").note_date == "2026-01-02"
    assert parse_note("n.md", "x").note_date is None


def test_split_front_matter_counts_lines():
    fm, body, consumed = split_front_matter("---\na: 1\nb: 2\n---\nbody\n")
    assert fm == {"a": 1, "b": 2} and body == "body\n" and consumed == 4
