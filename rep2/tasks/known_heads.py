
INDUCTION = [(5, 1), (5, 5), (6, 9), (7, 2), (7, 10)]  # ARENA: "5.1, 5.5, 6.9, 7.2, 7.10 are all strongly induction-y"; IOI names 5.5, 6.9
FUZZY_INDUCTION = [(5, 8), (5, 9)]                     # IOI: attend to S1+1, but weakly (5.8) or also to earlier tokens (5.9)
PREVIOUS_TOKEN = [(2, 2), (4, 11)]                     # IOI: the two highest previous-token scores; feed the induction heads' keys
DUPLICATE_TOKEN = [(0, 1), (3, 0)]                     # IOI (+ fuzzy 0.10): attend to the earlier copy of the same token

IOI_ROLES = {
    "s_inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "name_mover": [(9, 9), (9, 6), (10, 0)],
    "negative_name_mover": [(10, 7), (11, 10)],
    "backup_name_mover": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
}


def roles() -> dict:
    """{head: role} for every head above, e.g. {(5, 5): "induction"}, grouped by role in the order above"""
    groups = {"induction": INDUCTION, "fuzzy induction": FUZZY_INDUCTION, "previous token": PREVIOUS_TOKEN,
              "duplicate token": DUPLICATE_TOKEN, **{role.replace("_", " "): heads for role, heads in IOI_ROLES.items()}}
    return {h: role for role, heads in groups.items() for h in heads}
