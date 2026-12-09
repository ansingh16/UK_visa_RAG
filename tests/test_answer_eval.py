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
    g = parse_grade('{"correct": "Yes", "faithful": "no"}')
    assert g == {"correct": "yes", "faithful": "no"}
    assert parse_grade("not json")["correct"] is None
    assert parse_grade('{"correct": "maybe"}')["correct"] is None


def test_grounding_check():
    from uk_visa_rag.answer_eval import claims, grounded, ungrounded

    ctx = "SW 4.2. The salary must be at least £41,700 per year for 5 years.\nSUI 11.5. 30 days"
    assert claims("£41,700 and SW 4.2 and 30 days") == ["£41,700", "SW 4.2", "30 days"]
    assert grounded("You need £41,700 (SW 4.2.) for 5 years.", ctx)
    assert ungrounded("You need £38,700 under SW 4.3.", ctx) == ["£38,700", "SW 4.3"]
    assert grounded("I cannot answer this from the Immigration Rules.", ctx)
    # numbers the user gave in the question are not claims from the context
    assert grounded("You have lived together for 18 months.", ctx, "We lived together 18 months")
    assert not grounded("You can be away 180 days.", ctx)
