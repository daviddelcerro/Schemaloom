"""Tests for the invented names a model reuses across the values of a batch."""

from __future__ import annotations

import pytest

from schemaloom.curation.names import NameTally, proper_names, recurring_names


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hi Priya, thanks for the update.", {"Priya"}),
        ("Let me know. Thanks!\n\nBest regards,\nMarcus", set()),
        ("Please ask Marcus about Project Atlas.", {"Marcus", "Project", "Atlas"}),
        ("We meet on Friday, 3 May, in March.", set()),
        ("Done.\n- Review the plan\n* Send it", set()),
        ('She said "Okay, Priya will do it".', {"Priya"}),
        ("See you, AB and Bo.", set()),
        ("", set()),
        ("Team Update: Sprint Review and Next Steps", set()),
        ("Subject line\n\nThe plan: ask Priya.", {"Priya"}),
    ],
)
def test_only_capitalised_words_inside_a_sentence_are_names(text: str, expected: set[str]) -> None:
    assert proper_names(text) == expected


def test_a_name_shared_by_enough_values_is_reported_most_shared_first() -> None:
    values = [
        "Ask Priya about Atlas.",
        "Please loop in Priya and Marcus.",
        "I spoke with Priya about Atlas yesterday.",
        "Nothing to report here.",
    ]

    names = recurring_names(values)

    assert [(n.name, n.values) for n in names] == [("Priya", 3), ("Atlas", 2)]


def test_the_minimum_sets_how_many_values_make_a_recurrence() -> None:
    values = ["Ask Priya now.", "Ask Priya again.", "Ask Marcus now."]

    assert [n.name for n in recurring_names(values, minimum=3)] == []
    assert [n.name for n in recurring_names(values, minimum=2)] == ["Priya"]


def test_words_the_rows_already_carry_are_not_invented_names() -> None:
    values = ["Tell Priya soon.", "Copy Priya please.", "Ask Marcus now.", "Ask Marcus again."]

    names = recurring_names(values, structural_values=["Priya Raman", 7])

    assert [n.name for n in names] == ["Marcus"]


def test_a_name_in_one_value_is_not_a_recurrence() -> None:
    names = recurring_names(["Ask Priya now.", "Ask Marcus now.", "Ask Chen now."])

    assert names == ()


def test_the_report_is_capped() -> None:
    values = ["Ask Anna, Bruno, Carla, Diego, Elena and Fabio now."] * 3

    names = recurring_names(values)

    assert len(names) == 5


def test_a_tally_lists_names_in_use_and_forgets_discarded_values() -> None:
    tally = NameTally()
    tally.add("Ask Priya about Atlas.")
    discarded = tally.add("Priya knows Atlas well, ask Priya.")
    tally.add("Ask Marcus.")

    assert tally.in_use() == ["Atlas", "Priya"]

    tally.remove(discarded)

    assert tally.in_use() == []


def test_a_tally_never_lists_what_the_current_row_is_built_from() -> None:
    tally = NameTally()
    tally.add("Ask Priya about Atlas.")
    tally.add("Priya owns Atlas.")

    assert tally.in_use(known={"priya"}) == ["Atlas"]


def test_a_tally_does_not_count_the_words_a_row_was_given() -> None:
    tally = NameTally()
    for _ in range(2):
        counted = tally.add("Dear Priya, ask Marcus.", known={"priya"})

    assert counted == {"Marcus"}
    assert tally.in_use() == ["Marcus"]


_GERMAN = [
    "Sehr geehrte Frau Weber, leider ist die Rechnung für den Kunden noch offen und der Vertrag fehlt.",
    "Hallo, bitte prüfen Sie die Rechnung, denn der Kunde wartet auf den Vertrag und die Lieferung.",
    "Guten Tag, wir haben die Rechnung erhalten, aber der Vertrag und die Lieferung sind falsch.",
]


def test_german_nouns_are_not_names() -> None:
    # Every noun has a capital there, so names cannot be told from other nouns.
    assert recurring_names(_GERMAN) == ()


@pytest.mark.parametrize(
    "text",
    [
        "Yesterday I asked Priya to die on that hill with Marcus, in jest.",
        "Ayer hablé con Priya sobre el informe de las ventas y el plan de Marcus.",
        "Hier, j'ai parlé avec Priya du rapport et du plan de Marcus.",
        "Ontem falei com Priya sobre o relatório das vendas e o plano de Marcus.",
        "Gisteren sprak ik met Priya over het verslag en het plan van Marcus.",
        "I går talte jeg med Priya om rapporten, og der var en plan fra Marcus.",
    ],
)
def test_other_languages_are_still_read(text: str) -> None:
    assert proper_names(text) == {"Priya", "Marcus"}
