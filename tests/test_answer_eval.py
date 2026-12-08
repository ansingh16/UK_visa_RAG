from uk_visa_rag.answer_eval import cites_any, declines, parse_grade, section_keys


def test_declines():
    assert declines("I cannot answer this from the Immigration Rules.")
    assert declines("The provided context does not contain information about fees.")
    assert declines("The fee is not specified in the rules provided.")
    assert not declines("The applicant needs £41,700 per year (Appendix Skilled Worker).")
    long_ok = "The salary must be at least £41,700. " * 10 + "The context does not specify X."
    assert not declines(long_ok)  # a passing caveat after a real answer is not a refusal


def test_section_keys_and_citation():
    assert section_keys("Immigration Rules Appendix Skilled Worker") == ["appendix skilled worker"]
    assert section_keys("Immigration Rules Appendix FM: family members") == ["appendix fm"]
    assert section_keys("Immigration Rules: Part Suitability") == ["part suitability"]
    t = ["Immigration Rules Appendix Skilled Worker"]
    assert cites_any("See Appendix Skilled-Worker, SW 4.2.", t)
    assert not cites_any("See Appendix Student.", t)


def test_parse_grade():
    g = parse_grade('{"correct": "Yes", "faithful": "no", "declined": "no", "reason": "r"}')
    assert g == {"correct": "yes", "faithful": "no", "declined": "no", "reason": "r"}
    assert parse_grade("not json")["correct"] is None
    assert parse_grade('{"correct": "maybe"}')["correct"] is None
