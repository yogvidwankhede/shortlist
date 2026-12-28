from shortlist.agent import DRAFT, PARSE, SCREEN, Job, Outreach, Screening
from shortlist.llm import unfence


def test_code_fences_around_a_reply_are_removed():
    assert unfence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert unfence('{"a": "```"}') == '{"a": "```"}'


def test_every_agent_prompt_spells_out_its_reply_fields():
    """Some local models ignore the response schema, so the prompt has to carry the field names."""
    for prompt, shape in ((PARSE, Job), (SCREEN, Screening), (DRAFT, Outreach)):
        for name in shape.model_fields:
            assert f'"{name}"' in prompt
    assert all(f'"{n}"' in SCREEN for n in ("skill", "met", "quote"))


def test_a_bare_list_of_requirements_is_read():
    """qwen3.5 often returns the list without its wrapper object."""
    reply = '[{"skill": "sql", "met": true, "quote": "wrote sql"}]'
    assert Screening.model_validate_json(reply).requirements[0].skill == "sql"
