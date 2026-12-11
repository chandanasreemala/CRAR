from prepare_splits import choose_exact_groups, query_groups


def wqa_row(identifier, question, entity):
    return {
        "_id": identifier,
        "question": question,
        "answer": "answer",
        "entity_ids": entity,
        "evidences_id": [],
    }


def test_shared_dataset_relation_and_near_duplicate_form_whole_groups():
    rows = [
        wqa_row("a", "Who directed the Example Film?", "Q1_Q2"),
        wqa_row("b", "What person directed Example Film?", "Q1_Q3"),
        wqa_row("c", "Who directed the Other Film?", "Q9_Q8"),
        wqa_row("d", "Who directed Other Film?", "Q7_Q6"),
    ]

    groups = [set(group) for group in query_groups("wqa", rows, 0.80)]

    assert {0, 1} in groups  # shared entity Q1
    assert {2, 3} in groups  # content-token Jaccard similarity is 1.0


def test_exact_allocator_never_breaks_a_group():
    selected, remaining = choose_exact_groups([[0, 1], [2], [3, 4]], 3)

    assert sum(map(len, selected)) == 3
    assert sorted(group for group in selected + remaining) == [[0, 1], [2], [3, 4]]
